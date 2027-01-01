// SPDX-License-Identifier: Apache-2.0
// Front of the hybrid EP x TP8 Ergo experts. NG groups of 8 ranks; group g holds experts [g*EL, (g+1)*EL),
// TP8-sharded inside the group. Every group has M rows per call (M % 8 == 0).
//   send: rank s routes rows [s*C, (s+1)*C) of its group (C = M/8) and forwards 1/8 of every row.
//         Ids and MXFP8 rows go to all ranks by multicast, route weights to the token owner (t % 8).
//   recv: CTA 0 builds the tile metadata of this group's experts and the routes of owned tokens;
//         the other CTAs move the received rows into the expert inputs.
// Every transfer validates itself, so no release fence is needed: ids, weights and scales carry the
// epoch, and payload words idle at 0xFFFFFFFF, which pack_fp8 never produces.
// Top-8 and quantization arithmetic are those of fast_front.cuh (bit-identical to gate_dispatch.cuh).
#pragma once

#include <tvm/ffi/container/tensor.h>

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/activation.cuh>
#include <sgl_kernel/math.cuh>
#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/vec.cuh>
#include <sgl_kernel/warp.cuh>

#include <sgl_kernel/distributed/ptx.cuh>
#include <sgl_kernel/quantization/fp8.cuh>

#include <cstdint>

namespace sglang::ergo_wtx {
using namespace device;

constexpr int kE = 256, kK = 8, kH = 8192, kTP = 8;
constexpr int kMaxW = 32;
constexpr int kCap = 256;     // rows per group
constexpr int kMaxTot = 512;  // rows over all groups
constexpr int kMaxTiles = 1024;
constexpr int kNumTiles = 0;
constexpr int kTileExpert = 4;
constexpr int kTileLimit = kTileExpert + kMaxTiles;
constexpr int kCounters = kTileLimit + kMaxTiles;
constexpr int kPerm2Tok = kCounters + kMaxTiles;
constexpr int kPermRows = 16384;
constexpr int kMetaSize = kPerm2Tok + kPermRows + 4;
constexpr int64_t kRowBytes = 4 * kH;  // FP32 route row
constexpr int kParts = 9;

// Exchange buffer on every rank, n = NG * cap rows:
//   iq  [2][n][8192]     payload inbox
//   isf [2][n][64] u64   4 scale bytes + epoch
//   id  [2][n][2] u64    4 x 9-bit ids + 28-bit epoch
//   wt  [2][cap][8] u64  route weight + epoch
struct Ctx {
  uint8_t* peer[kMaxW];
  int64_t slot[kMaxW];  // this rank's sender block in each owner's route mailbox
  uint8_t* mc;
  uint8_t* q;   // [NG*cap][8192] expert inputs
  uint8_t* sf;  // [NG*cap][256]
  int rank, ng, cap, pad;
};

struct P {
  const Ctx* cx;
  const bf16_t* x;
  const float* scores;  // [C, 256] or null
  const float* bias;
  const int32_t* nvalid;
  const int32_t* in_ids;  // [M, 8] given routes
  const float* in_wts;
  int32_t* ids;
  float* wts;
  int32_t* meta;
  int64_t* dest;
  uint32_t* state;
  int M, nroute, nsend, maxtiles, shift;
  float scale;
};

SGL_DEVICE void pdl_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
SGL_DEVICE void pdl_go() { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }

struct Lay {
  int64_t n;
  SGL_DEVICE int64_t iq(int par, int t) const { return (par * n + t) * kH; }
  SGL_DEVICE int64_t isf(int par, int t) const { return 2 * n * kH + (par * n + t) * 512; }
  SGL_DEVICE int64_t id(int par, int t) const { return 2 * n * (kH + 512) + (par * n + t) * 16; }
  SGL_DEVICE int64_t wt(int par, int cap, int t) const { return 2 * n * (kH + 512 + 16) + (int64_t(par) * cap + t) * 64; }
};

SGL_DEVICE void mc16(void* a, uint4 v) {
  asm volatile("multimem.st.relaxed.sys.global.v4.f32 [%0], {%1,%2,%3,%4};" ::"l"(a), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}
SGL_DEVICE bool empty4(uint4 v) { return max(max(v.x, v.y), max(v.z, v.w)) == 0xffffffffu; }
SGL_DEVICE uint64_t tagged(uint32_t v, uint32_t ep) { return uint64_t(v) | uint64_t(ep) << 32; }
SGL_DEVICE uint32_t await(const uint64_t* a, uint64_t w, uint32_t ep) {
  uint32_t spins = 0;
  while (uint32_t(w >> 32) != ep) {
    w = ptx::load_relaxed_sys(a);
    if (++spins > (1u << 27)) __trap();
  }
  return uint32_t(w);
}

// ---- top-8 selection
SGL_DEVICE uint32_t order_key(float s, float b) {
  const float rank = s + b;
  const uint32_t bits = __float_as_uint((rank == rank) ? rank + 0.0f : -1e30f);
  return bits ^ (static_cast<uint32_t>(static_cast<int32_t>(bits) >> 31) | 0x80000000u);
}

SGL_DEVICE float route_weight(float weight, float scale) {
  const float sum = warp::reduce_sum<1, 8>(weight);
  const float norm = sum > 0.0f ? sum : 1.0f;
  float w;
  asm("div.full.f32 %0, %1, %2;" : "=f"(w) : "f"(weight), "f"(norm));
  return __fmul_rn(w * scale, 1.0f);
}

#define TPX_CAS(a, b)        \
  do {                       \
    const uint32_t h_ = max(a, b); \
    b = min(a, b);           \
    a = h_;                  \
  } while (0)
SGL_DEVICE void sort8(uint32_t (&k)[8]) {
  TPX_CAS(k[0], k[1]); TPX_CAS(k[2], k[3]); TPX_CAS(k[4], k[5]); TPX_CAS(k[6], k[7]);
  TPX_CAS(k[0], k[2]); TPX_CAS(k[1], k[3]); TPX_CAS(k[4], k[6]); TPX_CAS(k[5], k[7]);
  TPX_CAS(k[1], k[2]); TPX_CAS(k[5], k[6]);
  TPX_CAS(k[0], k[4]); TPX_CAS(k[1], k[5]); TPX_CAS(k[2], k[6]); TPX_CAS(k[3], k[7]);
  TPX_CAS(k[2], k[4]); TPX_CAS(k[3], k[5]);
  TPX_CAS(k[1], k[2]); TPX_CAS(k[3], k[4]); TPX_CAS(k[5], k[6]);
}
#undef TPX_CAS

// Full-width selection: descending key, then ascending expert.
SGL_DEVICE int select_exact(const uint32_t (&key)[8], int lane) {
  uint32_t k[8];
#pragma unroll
  for (int j = 0; j < 8; ++j) k[j] = key[j];
  sort8(k);
  uint32_t live = 0xff;
  int mine = 0;
#pragma unroll 1
  for (int r = 0; r < 8; ++r) {
    const uint32_t best = __reduce_max_sync(0xffffffffu, k[0]);
    uint32_t m = 0;
#pragma unroll
    for (int j = 0; j < 8; ++j) m |= (key[j] == best) ? (1u << j) : 0u;
    m &= live;
    const uint32_t cand = (k[0] == best && m) ? (256u - (lane * 8 + __ffs(m) - 1)) : 0u;
    const int e = 256 - static_cast<int>(__reduce_max_sync(0xffffffffu, cand));
    if (lane == r) mine = e;
    if ((e >> 3) == lane) {
      live &= ~(1u << (e & 7));
#pragma unroll
      for (int j = 0; j < 7; ++j) k[j] = k[j + 1];
      k[7] = 0;
    }
  }
  return mine;
}

// One reduction per pick on (top 24 key bits, inverted expert). If any other live candidate shares a
// winner's 24 bits the order is undecided and the full-width selection runs instead.
// Returns the expert of pick `lane` (lanes < 8); scores are left in sc[256].
SGL_DEVICE int select8(const float (&lg)[8], const float (&bs)[8], float* sc, int lane) {
  uint32_t key[8], c[8];
  float s[8];
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    s[j] = activation::sigmoid(lg[j]);
    key[j] = order_key(s[j], bs[j]);
    c[j] = (key[j] & 0xffffff00u) | (255u - (lane * 8 + j));
  }
  reinterpret_cast<float4*>(sc)[2 * lane] = make_float4(s[0], s[1], s[2], s[3]);
  reinterpret_cast<float4*>(sc)[2 * lane + 1] = make_float4(s[4], s[5], s[6], s[7]);
  __syncwarp();
  sort8(c);
  int mine = 0;
  bool clash = false;
#pragma unroll
  for (int r = 0; r < 8; ++r) {
    const uint32_t m = __reduce_max_sync(0xffffffffu, c[0]);
    const bool win = c[0] == m;
    clash |= ((win ? c[1] : c[0]) >> 8) == (m >> 8);
    if (lane == r) mine = 255 - static_cast<int>(m & 255u);
#pragma unroll
    for (int j = 0; j < 7; ++j) c[j] = win ? c[j + 1] : c[j];
    c[7] = win ? 0u : c[7];
  }
  if (__any_sync(0xffffffffu, clash)) mine = select_exact(key, lane);
  return mine;
}

SGL_DEVICE void unpack8(float4 x, float4 y, float (&o)[8]) {
  o[0] = x.x; o[1] = x.y; o[2] = x.z; o[3] = x.w; o[4] = y.x; o[5] = y.y; o[6] = y.z; o[7] = y.w;
}



// 28-bit tag of an epoch. Never 0, the content of a slot nobody has written yet.
SGL_DEVICE uint32_t tag28(uint32_t ep) { return (ep - 1u) % 0x0fffffffu + 1u; }
SGL_DEVICE uint64_t pack4(uint32_t a, uint32_t b, uint32_t c, uint32_t d, uint32_t tag) {
  return uint64_t(a) | uint64_t(b) << 9 | uint64_t(c) << 18 | uint64_t(d) << 27 | uint64_t(tag) << 36;
}

// ---- send
template <int NG>
__global__ void __launch_bounds__(256) send_k(const __grid_constant__ P p) {
  constexpr int NT = 256;
  const Ctx& cx = *p.cx;
  const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
  const int g = cx.rank / kTP, s = cx.rank % kTP, cap = cx.cap;
  const Lay L{int64_t(NG) * cap};

  if (static_cast<int>(blockIdx.x) < p.nroute) {
    __shared__ __align__(16) float sc[8][kE];
    float bs[8];
    if (p.scores) {
      const float4* b = reinterpret_cast<const float4*>(p.bias + lane * 8);
      unpack8(__ldg(b), __ldg(b + 1), bs);
    }
    pdl_wait();
    pdl_go();
    const uint32_t ep = *reinterpret_cast<volatile uint32_t*>(p.state) + 1;
    const int par = ep & 1;
    for (int i = blockIdx.x * NT + tid; i < p.maxtiles; i += p.nroute * NT) p.meta[kCounters + i] = 0;
    if (blockIdx.x == 0 && tid == 0) p.state[2] = ep;
    const int C = p.M / kTP;
    const int j = blockIdx.x * 8 + wid;
    if (j >= C) return;
    const int t = s * C + j;
    int e = -1;
    float w = 0.f;
    if (!p.nvalid || j < *p.nvalid) {
      if (p.scores) {
        float lg[8];
        const float4* s4 = reinterpret_cast<const float4*>(p.scores + j * kE) + 2 * lane;
        unpack8(__ldcg(s4), __ldcg(s4 + 1), lg);
        e = select8(lg, bs, sc[wid], lane);
        w = route_weight(lane < 8 ? sc[wid][e] : 0.0f, p.scale);
      } else if (lane < 8) {
        e = p.in_ids[t * 8 + lane];
        w = p.in_wts[t * 8 + lane];
      }
    }
    const uint32_t u = e < 0 ? 256u : static_cast<uint32_t>(e);
    uint32_t v[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) v[k] = __shfl_sync(0xffffffffu, u, k);
    if (lane < 8) {
      uint64_t* d = reinterpret_cast<uint64_t*>(cx.peer[g * kTP + t % kTP] + L.wt(par, cap, t));
      ptx::store_relaxed_sys(d + lane, tagged(__float_as_uint(w), ep));
    } else if (lane < 10) {
      const uint32_t tag = tag28(ep);
      const uint64_t word = lane == 8 ? pack4(v[0], v[1], v[2], v[3], tag) : pack4(v[4], v[5], v[6], v[7], tag);
      ptx::multimem_store_relaxed(reinterpret_cast<uint64_t*>(cx.mc + L.id(par, g * cap + t)) + (lane - 8), word);
    }
    return;
  }

  // Quantization. One warp handles 256 elements; rank s forwards chunks w % 8 == s of every row.
  pdl_wait();
  pdl_go();
  const uint32_t ep = *reinterpret_cast<volatile uint32_t*>(p.state) + 1;
  const int par = ep & 1;
  for (int c = (blockIdx.x - p.nroute) * 8 + wid; c < p.M * 4; c += p.nsend * 8) {
    const int t = c >> 2, ch = (c & 3) * 8 + s;
    const uint4 raw = __ldcg(reinterpret_cast<const uint4*>(p.x) + (t * 32 + ch) * 32 + lane);
    const uint32_t r[4] = {raw.x, raw.y, raw.z, raw.w};
    float v[8];
    float amax = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      v[2 * j] = __uint_as_float(r[j] << 16);
      v[2 * j + 1] = __uint_as_float(r[j] & 0xffff0000u);
      amax = fmaxf(amax, fmaxf(fabsf(v[2 * j]), fabsf(v[2 * j + 1])));
    }
    amax = fmaxf(warp::reduce_max<4>(amax), 1e-10f);
    const uint32_t ex = fp8::cast_to_ue8m0(amax / math::FP8_E4M3_MAX);
    const float inv = __uint_as_float((254u - ex) << 23);
    AlignedVector<fp8x2_e4m3_t, 4> o;
#pragma unroll
    for (int j = 0; j < 4; ++j) o[j] = fp8::pack_fp8(v[2 * j] * inv, v[2 * j + 1] * inv);
    const uint2 q2 = *reinterpret_cast<const uint2*>(o.data());
    uint32_t sw = ex << (8 * ((lane >> 2) & 3));
    sw |= __shfl_xor_sync(0xffffffffu, sw, 4);
    sw |= __shfl_xor_sync(0xffffffffu, sw, 8);
    const uint32_t sw1 = __shfl_sync(0xffffffffu, sw, 16);
    uint4 q4;
    q4.x = q2.x; q4.y = q2.y;
    q4.z = __shfl_down_sync(0xffffffffu, q2.x, 1);
    q4.w = __shfl_down_sync(0xffffffffu, q2.y, 1);
    const int T = g * cap + t;
    if (!(lane & 1)) mc16(cx.mc + L.iq(par, T) + ch * 256 + lane * 8, q4);
    if (lane == 0) {
      uint64_t* d = reinterpret_cast<uint64_t*>(cx.mc + L.isf(par, T) + ch * 16);
      ptx::multimem_store_relaxed(d, tagged(sw, ep));
      ptx::multimem_store_relaxed(d + 1, tagged(sw1, ep));
    }
  }
}

// ---- recv
template <int NG, int NT>
SGL_DEVICE void drain(const P& p) {
  const Ctx& cx = *p.cx;
  const int tid = threadIdx.x, cap = cx.cap;
  const Lay L{int64_t(NG) * cap};
  uint8_t* self = cx.peer[cx.rank];
  uint8_t* q = cx.q;
  uint32_t* sf = reinterpret_cast<uint32_t*>(cx.sf);
  pdl_wait();
  pdl_go();
  const uint32_t ep = *reinterpret_cast<volatile uint32_t*>(p.state + 2);
  const int par = ep & 1;
  const int rows = NG * p.M;
  constexpr int U = 4;
  const int stride = (gridDim.x - 1) * NT, first = (blockIdx.x - 1) * NT + tid;
  auto tok = [&](int r) { const int k = r / p.M; return k * cap + (r - k * p.M); };
  const uint4 sent = make_uint4(~0u, ~0u, ~0u, ~0u);
  // Scales first, so their loads overlap the payload loads.
  const int sc = first;
  uint64_t sw = 0;
  const uint64_t* sa = nullptr;
  int sd = 0;
  if (sc < rows * 64) {
    const int T = tok(sc >> 6);
    sd = T * 64 + (sc & 63);
    sa = reinterpret_cast<const uint64_t*>(self + L.isf(par, T)) + (sc & 63);
    sw = ptx::load_relaxed_sys(sa);
  }
  for (int base = first; base < rows * 512; base += stride * U) {
    uint4 v[U];
    int64_t src[U], dst[U];
#pragma unroll
    for (int u = 0; u < U; ++u) {
      const int c = base + u * stride;
      src[u] = -1; dst[u] = 0; v[u] = make_uint4(0, 0, 0, 0);
      if (c < rows * 512) {
        const int T = tok(c >> 9), o = (c & 511) * 16;
        src[u] = L.iq(par, T) + o; dst[u] = int64_t(T) * kH + o;
        ptx::ld_relaxed_16B(v[u], self + src[u], 0);
      }
    }
#pragma unroll
    for (int u = 0; u < U; ++u) {
      if (src[u] < 0) continue;
      uint32_t spins = 0;
      while (empty4(v[u])) {
        ptx::ld_relaxed_16B(v[u], self + src[u], 0);
        if (++spins > (1u << 27)) __trap();
      }
      *reinterpret_cast<uint4*>(q + dst[u]) = v[u];
      *reinterpret_cast<uint4*>(self + src[u]) = sent;
    }
  }
  if (sa) sf[sd] = await(sa, sw, ep);
  for (int c = first + stride; c < rows * 64; c += stride) {
    const int T = tok(c >> 6);
    const uint64_t* a = reinterpret_cast<const uint64_t*>(self + L.isf(par, T)) + (c & 63);
    sf[T * 64 + (c & 63)] = await(a, ptx::load_relaxed_sys(a), ep);
  }
}

template <int NG, int W, int NT>
__global__ void __launch_bounds__(NT) recv_k(const __grid_constant__ P p) {
  constexpr int EL = kE / NG;
  constexpr int IT = (W * 32 + NT - 1) / NT;
  if (blockIdx.x > 0) { drain<NG, NT>(p); return; }
  __shared__ uint32_t mask[W][EL];
  __shared__ int16_t ids[W * 256];
  __shared__ uint16_t pre[W][EL];
  __shared__ int32_t trow[W * 32];
  __shared__ int64_t tdst[W * 32];
  __shared__ int32_t wsum[8];
  const Ctx& cx = *p.cx;
  const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
  const int g = cx.rank / kTP, s = cx.rank % kTP, cap = cx.cap;
  const Lay L{int64_t(NG) * cap};
  uint8_t* self = cx.peer[cx.rank];
  const int tot = p.M * NG;
  for (int i = tid; i < W * EL; i += NT) (&mask[0][0])[i] = 0;
  if (tid < 8) wsum[tid] = 0;
  for (int i = tid; i < tot; i += NT) {
    const int gg = i / p.M, t = i - gg * p.M;
    trow[i] = gg * cap + t;
    tdst[i] = cx.slot[gg * kTP + t % kTP] + kRowBytes * ((t / kTP) * kParts);
  }
  __syncthreads();
  pdl_wait();
  pdl_go();
  const uint32_t ep = *reinterpret_cast<volatile uint32_t*>(p.state) + 1;
  const int par = ep & 1;
  const uint32_t tag = tag28(ep);
  const int owned = p.M;  // M/8 tokens x 8 routes

  uint64_t a[IT], b[IT];
  auto src = [&](int i) { return reinterpret_cast<uint64_t*>(self + L.id(par, trow[i])); };
#pragma unroll
  for (int k = 0; k < IT; ++k) {
    const int i = tid + k * NT;
    a[k] = b[k] = 0;
    if (i < tot) { a[k] = ptx::load_relaxed_sys(src(i)); b[k] = ptx::load_relaxed_sys(src(i) + 1); }
  }
  // The last threads fetch the weights of owned tokens.
  const int wi = NT - 1 - tid;
  const int wt_ = (wi >> 3) * kTP + s;
  const uint64_t* wa = reinterpret_cast<const uint64_t*>(self + L.wt(par, cap, wt_)) + (wi & 7);
  uint64_t wv = wi < owned ? ptx::load_relaxed_sys(wa) : 0;
#pragma unroll
  for (int k = 0; k < IT; ++k) {
    const int i = tid + k * NT;
    if (i >= tot) continue;
    uint32_t spins = 0;
    while ((a[k] >> 36) != tag || (b[k] >> 36) != tag) {
      a[k] = ptx::load_relaxed_sys(src(i));
      b[k] = ptx::load_relaxed_sys(src(i) + 1);
      if (++spins > (1u << 27)) __trap();
    }
    const int t = trow[i] - g * cap;
    const bool mine = t >= 0 && t < p.M && (t % kTP) == s;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int id = int(((j < 4 ? a[k] : b[k]) >> (9 * (j & 3))) & 511);
      if (mine) p.ids[t * 8 + j] = id < kE ? id : -1;
      const int e = id - g * EL;
      const bool in = e >= 0 && e < EL;
      ids[i * 8 + j] = in ? e : -1;
      if (in) atomicOr(&mask[i >> 5][e], 1u << (i & 31));
    }
  }
  if (wi < owned) p.wts[wt_ * 8 + (wi & 7)] = __uint_as_float(await(wa, wv, ep));
  __syncthreads();
  int cnt = 0, nt = 0, incl = 0;
  if (tid < EL) {
#pragma unroll
    for (int w = 0; w < W; ++w) cnt += __popc(mask[w][tid]);
    nt = (cnt + (1 << p.shift) - 1) >> p.shift;
    incl = nt;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      const int o = __shfl_up_sync(0xffffffffu, incl, d);
      if (lane >= d) incl += o;
    }
    if (lane == 31) wsum[wid] = incl;
  }
  __syncthreads();
  if (tid < EL) {
    const int v = lane < 8 ? wsum[lane] : 0;
    const int before = __reduce_add_sync(0xffffffffu, lane < wid ? v : 0);
    const int total = __reduce_add_sync(0xffffffffu, v);
    const int t0 = before + incl - nt;
    const int sh = p.shift;
    const int end = (t0 << sh) + cnt;
    int acc = t0 << sh;
#pragma unroll
    for (int w = 0; w < W; ++w) { pre[w][tid] = acc; acc += __popc(mask[w][tid]); }
    for (int j = 0; j < nt; ++j) {
      p.meta[kTileExpert + t0 + j] = tid;
      p.meta[kTileLimit + t0 + j] = min((t0 + j + 1) << sh, end);
    }
    if (tid == 0) {
      p.meta[kNumTiles] = total;
      if (total == 0) p.meta[kTileExpert] = 0;
    }
  }
  __syncthreads();
  // pre[w][e]: first permuted row of expert e's tokens in word w
  for (int r = tid; r < tot * 8; r += NT) {
    const int e = ids[r];
    if (e < 0) continue;
    const int i = r >> 3, w = i >> 5;
    const int row = pre[w][e] + __popc(mask[w][e] & ((1u << (i & 31)) - 1u));
    p.meta[kPerm2Tok + row] = trow[i];
    p.dest[row] = tdst[i] + kRowBytes * (r & 7);
  }
  if (tid == 0) *p.state = ep;
}

using View = tvm::ffi::TensorView;

template <int NG>
void launch(const P& p, DLDevice d) {
  host::LaunchKernel(p.nroute + p.nsend, 256, d).enable_pdl(true)(send_k<NG>, p);
  const int tot = p.M * NG;
  auto grid = [&](int nt) { return 1 + min(96, (tot * 512 + nt * 4 - 1) / (nt * 4)); };
  if (tot <= 64) host::LaunchKernel(grid(256), 256, d).enable_pdl(true)(recv_k<NG, 2, 256>, p);
  else if (tot <= 128) host::LaunchKernel(grid(256), 256, d).enable_pdl(true)(recv_k<NG, 4, 256>, p);
  else if (tot <= 256) host::LaunchKernel(grid(512), 512, d).enable_pdl(true)(recv_k<NG, 8, 512>, p);
  else host::LaunchKernel(grid(512), 512, d).enable_pdl(true)(recv_k<NG, 16, 512>, p);
}

struct WFront {
  static void run(const View cx, const View x, const tvm::ffi::Optional<View> scores, const View bias,
                  const tvm::ffi::Optional<View> nvalid, const tvm::ffi::Optional<View> in_ids,
                  const tvm::ffi::Optional<View> in_wts, const View ids, const View wts, const View meta,
                  const View dest, const View state, int64_t ng, int64_t nsend, int64_t shift, double scale) {
    using namespace host;
    auto dev = SymbolicDevice{};
    dev.set_options<kDLGPU>();
    auto m = SymbolicSize{"tokens"};
    TensorMatcher({m, 8192}).with_dtype<bf16_t>().with_device(dev).ensure_alignment(16).verify(x);
    P p{};
    p.M = static_cast<int>(m.unwrap());
    RuntimeCheck(p.M >= kTP && p.M % kTP == 0 && p.M <= kCap && p.M * ng <= kMaxTot, "wtx front: rows out of range");
    RuntimeCheck(meta.numel() >= kMetaSize && ids.numel() >= p.M * kK && dest.numel() >= kPermRows &&
                     cx.numel() * 8 >= int64_t(sizeof(Ctx)),
                 "wtx front: buffers too small");
    const int C = p.M / kTP;
    p.cx = static_cast<const Ctx*>(cx.data_ptr());
    p.x = static_cast<const bf16_t*>(x.data_ptr());
    if (scores.has_value()) {
      TensorMatcher({C, 256}).with_dtype<float>().with_device(dev).ensure_alignment(16).verify(scores.value());
      p.scores = static_cast<const float*>(scores.value().data_ptr());
    } else {
      RuntimeCheck(in_ids.has_value() && in_wts.has_value(), "wtx front: need scores or routes");
      p.in_ids = static_cast<const int32_t*>(in_ids.value().data_ptr());
      p.in_wts = static_cast<const float*>(in_wts.value().data_ptr());
    }
    p.bias = static_cast<const float*>(bias.data_ptr());
    if (nvalid.has_value()) p.nvalid = static_cast<const int32_t*>(nvalid.value().data_ptr());
    p.ids = static_cast<int32_t*>(ids.data_ptr());
    p.wts = static_cast<float*>(wts.data_ptr());
    p.meta = static_cast<int32_t*>(meta.data_ptr());
    p.dest = static_cast<int64_t*>(dest.data_ptr());
    p.state = static_cast<uint32_t*>(state.data_ptr());
    p.nroute = (C + 7) / 8;
    p.nsend = max(1, min(int(nsend), (p.M * 4 + 7) / 8));
    const int el = kE / int(ng), routes = p.M * int(ng) * kK, filled = min(el, routes);
    p.shift = int(shift);
    p.maxtiles = filled + ((routes - filled) >> p.shift);
    RuntimeCheck((p.maxtiles << p.shift) <= kPermRows && p.maxtiles <= kMaxTiles, "wtx front: too many tiles");
    p.scale = static_cast<float>(scale);
    DLDevice d = dev.unwrap();
    if (ng == 2) launch<2>(p, d);
    else if (ng == 4) launch<4>(p, d);
    else RuntimeCheck(false, "wtx front: 2 or 4 groups");
  }
};

}  // namespace sglang::ergo_wtx
