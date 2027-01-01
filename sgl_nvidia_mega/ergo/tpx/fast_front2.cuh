// SPDX-License-Identifier: Apache-2.0
// Routing front of the TP-sharded Ergo experts (same metadata layout as front.cuh).
//
// Second version, tuned beside the shared expert. PDL-chained kernels hand data over through self-validating
// words (sentinel 0xFFFFFFFF), so the consumer starts on each value as soon as it lands:
//   gemm  : bf16 x [M, 8192] @ bf16 gate [256, 8192]^T -> S fp32 K-split partials, plus MXFP8 input quant.
//   topk  : sums the partials in a fixed order and selects sigmoid top-8 (bit-identical to gate_dispatch.cuh).
//   meta  : builds the tile metadata the persistent expert kernel reads. With the fused router CTA 0 of topk
//           builds it, since a third launch waits behind the shared expert's down GEMM.
// Every consumer rearms the words it read. Each kernel waits on its predecessor before exiting, so the next
// call on the same workspace cannot overtake a rearm. Calls sharing a workspace must be ordered on one stream.
// All arithmetic is in a fixed order: every rank computes identical routes.
#pragma once

#include <tvm/ffi/container/tensor.h>

#include <sgl_kernel/once.h>
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/activation.cuh>
#include <sgl_kernel/math.cuh>
#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/vec.cuh>
#include <sgl_kernel/warp.cuh>

#include <sgl_kernel/quantization/fp8.cuh>

#include <cstdint>

namespace sglang::ergo_tpx_fast2 {
using namespace device;

constexpr int kE = 256, kK = 8, kH = 8192, kTile = 8;
constexpr int kMaxRows = 256;
constexpr int kMaxTiles = kE + (kMaxRows * kK - kE) / kTile;
// int32 metadata layout (front.cuh)
constexpr int kNumTiles = 0;
constexpr int kTileExpert = 4;
constexpr int kTileLimit = kTileExpert + 512;
constexpr int kCounters = kTileLimit + 512;
constexpr int kExp2Perm = kCounters + 512;
constexpr int kPerm2Tok = kExp2Perm + kMaxRows * kK;
constexpr int kMetaSize = kPerm2Tok + 512 * kTile + 4;
// 32-row tiles: at most 312 tiles, so the permuted rows extend past kMetaSize.
constexpr int kWideTile = 32, kWideRows = (kE + (kMaxRows * kK - kE) / kWideTile) * kWideTile;
// workspace: id packets [kMaxRows][4], then partials [16][kFusedRows][kE]; all words 0xFFFFFFFF when idle.
constexpr int kFusedRows = 64;
constexpr int kSplitStride = kFusedRows * kE;
constexpr int kWsPart = kMaxRows * 4;
constexpr int kWsTicket = kWsPart + 16 * kSplitStride;  // zero when idle
constexpr int kWsSize = kWsTicket + 4;
constexpr uint32_t kSent = 0xFFFFFFFFu;
constexpr uint32_t kMasked = 0xFFFFFFFEu;  // partials of a padded row

struct Params {
  const bf16_t* x;
  const bf16_t* gate;
  const float* scores;
  const float* bias;
  const int32_t* nvalid;
  fp8_e4m3_t* q;
  uint8_t* sf;
  int32_t* ids;
  float* wts;
  int32_t* meta;
  const int64_t* slots;
  int64_t* dest;
  uint32_t* packets;
  float* part;
  int M;
  int maxtiles;
  float scale;
  uint32_t* ticket;
  int trig;  // 0 early, 1 after routing, 2 never
  int shift;  // log2 of the tile rows
};

SGL_DEVICE void pdl_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
SGL_DEVICE void pdl_go() { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }
SGL_DEVICE uint32_t smaddr(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }

SGL_DEVICE uint4 ld_poll4(const void* a) {
  uint4 v;
  asm volatile("ld.relaxed.gpu.global.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(a) : "memory");
  return v;
}
SGL_DEVICE uint32_t ld_poll(const void* a) {
  uint32_t v;
  asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(a) : "memory");
  return v;
}
SGL_DEVICE void st_pub4(void* a, uint4 v) {
  asm volatile("st.relaxed.gpu.global.v4.u32 [%0], {%1,%2,%3,%4};" ::"l"(a), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
               : "memory");
}
SGL_DEVICE bool pending(uint4 v) { return (v.x == kSent) | (v.y == kSent) | (v.z == kSent) | (v.w == kSent); }
SGL_DEVICE uint32_t publishable(float f) {
  const uint32_t u = __float_as_uint(f);
  return u >= kMasked ? 0x7FFFFFFFu : u;  // all NaN
}

// ---- MXFP8 quantization, arithmetic of gate_dispatch.cuh. Four consecutive lanes hold one 32-group.
SGL_DEVICE void quant8(const Params& p, uint4 raw, int i) {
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
  const uint32_t exponent = fp8::cast_to_ue8m0(amax / math::FP8_E4M3_MAX);
  const float inv = __uint_as_float((254u - exponent) << 23);
  AlignedVector<fp8x2_e4m3_t, 4> output;
#pragma unroll
  for (int j = 0; j < 4; ++j) output[j] = fp8::pack_fp8(v[2 * j] * inv, v[2 * j + 1] * inv);
  output.store(p.q, i);
  if ((i & 3) == 0) p.sf[i >> 2] = static_cast<uint8_t>(exponent);
}

template <int NT>
SGL_DEVICE void quant_all(const Params& p, int b, int nb) {
  const int n = p.M * 1024, st = nb * NT;
  const uint4* x = reinterpret_cast<const uint4*>(p.x);
  for (int i = b * NT + threadIdx.x; i < n; i += 4 * st) {
    uint4 v[4];
#pragma unroll
    for (int j = 0; j < 4; ++j)
      if (i + j * st < n) v[j] = __ldcg(x + i + j * st);
#pragma unroll
    for (int j = 0; j < 4; ++j)
      if (i + j * st < n) quant8(p, v[j], i + j * st);
  }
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

// ---- router GEMM
SGL_DEVICE void mma16816(float (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
SGL_DEVICE uint4 ld_weight(const void* a) {
  uint4 v;
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(a));
  return v;
}

// EM 16-expert tiles and 1/S of K per CTA, NW warps over K, TG 8-token groups, TSP token splits over CTAs.
template <int EM, int S, int NW, int TG, int TSP>
struct GemmCfg {
  static constexpr int NE = 16 * EM, NG = kE / NE, CK = kH / S, WK = CK / NW, NC = WK / 32;
  static constexpr int ROWS = TG * 8, XS = CK + 8, NCTA = NG * S * TSP;
  static constexpr int XB = ROWS * XS * 2, SMEM = XB + NW * ROWS * NE * 4;
  static_assert(NC >= 1 && WK % 32 == 0 && S <= 16);
};

template <int EM, int S, int NW, int TG, int TSP>
__global__ void __launch_bounds__(NW * 32) gemm_kernel(const __grid_constant__ Params p) {
  using g = GemmCfg<EM, S, NW, TG, TSP>;
  extern __shared__ __align__(16) uint8_t dsm[];
  bf16_t* xs = reinterpret_cast<bf16_t*>(dsm);
  float* red = reinterpret_cast<float*>(dsm + g::XB);  // [NW][ROWS][NE]
  constexpr int NT = NW * 32;
  const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
  const int gq = lane >> 2, tq = lane & 3;
  const int split = blockIdx.x % S, grp = (blockIdx.x / S) % g::NG, tsp = blockIdx.x / (S * g::NG);
  // The gate never depends on the previous kernel. Each lane takes 8 consecutive K of a 32-wide chunk;
  // activations use the same permutation.
  if (p.trig & 16) pdl_wait();
  uint4 wa[EM][g::NC][2];
  const bf16_t* wb = p.gate + (size_t)(grp * g::NE + gq) * kH + split * g::CK + wid * g::WK + tq * 8;
#pragma unroll
  for (int m = 0; m < EM; ++m)
#pragma unroll
    for (int c = 0; c < g::NC; ++c) {
      wa[m][c][0] = ld_weight(wb + (size_t)(m * 16) * kH + c * 32);
      wa[m][c][1] = ld_weight(wb + (size_t)(m * 16 + 8) * kH + c * 32);
    }
  pdl_wait();
  pdl_go();
  for (int i = blockIdx.x * NT + tid; i < p.maxtiles; i += g::NCTA * NT) p.meta[kCounters + i] = 0;
  constexpr int VR = g::CK / 8;
  const int nvalid = p.nvalid ? *p.nvalid : p.M;
  const int per = TSP == 1 ? p.M : (((p.M + TSP - 1) / TSP + 7) & ~7);
  const int tb = tsp * per;
  const int rows = min(per, p.M - tb);
  if (rows <= 0) return;
#pragma unroll 4
  for (int i = tid; i < rows * VR; i += NT) {
    const int r = i / VR, c = i % VR;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(smaddr(xs + r * g::XS + c * 8)),
                 "l"(p.x + (size_t)(tb + r) * kH + split * g::CK + c * 8)
                 : "memory");
  }
  asm volatile("cp.async.commit_group; cp.async.wait_all;" ::: "memory");
  __syncthreads();
  float acc[TG][EM][4] = {};
#pragma unroll
  for (int c = 0; c < g::NC; ++c) {
#pragma unroll
    for (int t = 0; t < TG; ++t) {
      const uint4 b = *reinterpret_cast<const uint4*>(xs + (t * 8 + gq) * g::XS + wid * g::WK + tq * 8 + c * 32);
#pragma unroll
      for (int m = 0; m < EM; ++m) {
        const uint4 lo = wa[m][c][0], hi = wa[m][c][1];
        mma16816(acc[t][m], lo.x, hi.x, lo.y, hi.y, b.x, b.y);
        mma16816(acc[t][m], lo.z, hi.z, lo.w, hi.w, b.z, b.w);
      }
    }
  }
#pragma unroll
  for (int t = 0; t < TG; ++t)
#pragma unroll
    for (int m = 0; m < EM; ++m) {
      float* o = red + (wid * g::ROWS + t * 8 + tq * 2) * g::NE + m * 16 + gq;
      o[0] = acc[t][m][0];
      o[g::NE] = acc[t][m][1];
      o[8] = acc[t][m][2];
      o[g::NE + 8] = acc[t][m][3];
    }
  __syncthreads();
  constexpr int Q = g::NE / 4;
  for (int i = tid; i < rows * Q; i += NT) {
    float4 s = reinterpret_cast<float4*>(red)[i];
#pragma unroll
    for (int w = 1; w < NW; ++w) {
      const float4 o = reinterpret_cast<float4*>(red + w * g::ROWS * g::NE)[i];
      s.x += o.x; s.y += o.y; s.z += o.z; s.w += o.w;
    }
    float* dst = p.part + split * kSplitStride + (tb + i / Q) * kE + grp * g::NE + (i % Q) * 4;
    // Padded rows travel as a marker, so the consumer never reads `nvalid` ahead of its dependency wait.
    if (tb + i / Q >= nvalid) st_pub4(dst, make_uint4(kMasked, kMasked, kMasked, kMasked));
    else st_pub4(dst, make_uint4(publishable(s.x), publishable(s.y), publishable(s.z), publishable(s.w)));
  }
  for (int i = grp * NT + tid; i < rows * VR; i += g::NG * NT) {
    const int r = i / VR, c = i % VR;
    quant8(p, *reinterpret_cast<const uint4*>(xs + r * g::XS + c * 8), (tb + r) * 1024 + split * VR + c);
  }
}

// ---- metadata
template <int W>
struct MetaSmem {
  uint32_t mask[W][kE];
  int32_t ids[W * 256];
  int32_t off[kE];
  int32_t wsum[8];
};

template <int W, int NT>
SGL_DEVICE void clear_mask(MetaSmem<W>& sm) {
  for (int i = threadIdx.x; i < W * kE; i += NT) (&sm.mask[0][0])[i] = 0;
}

SGL_DEVICE void put_ids(const Params& p, int t, int lane, int e) {
  const uint32_t v = e < 0 ? 0x100u : static_cast<uint32_t>(e);
  const uint32_t pr = v | (__shfl_down_sync(0xffffffffu, v, 1) << 16);
  uint4 o;
  o.x = __shfl_sync(0xffffffffu, pr, 0);
  o.y = __shfl_sync(0xffffffffu, pr, 2);
  o.z = __shfl_sync(0xffffffffu, pr, 4);
  o.w = __shfl_sync(0xffffffffu, pr, 6);
  if (lane == 0) st_pub4(p.packets + 4 * t, o);
}

template <int W>
SGL_DEVICE void take(MetaSmem<W>& sm, int r, int e) {
  sm.ids[r] = e;
  if (e >= 0) atomicOr(&sm.mask[r >> 8][e], 1u << ((r >> 3) & 31));
}

template <int W, int NT>
SGL_DEVICE void get_ids(const Params& p, MetaSmem<W>& sm) {
  constexpr int IT = (W * 128 + NT - 1) / NT;
  uint32_t v[IT];
  const int n = p.M * 4;
#pragma unroll
  for (int i = 0; i < IT; ++i) {
    const int j = threadIdx.x + i * NT;
    v[i] = j < n ? ld_poll(p.packets + j) : 0u;
  }
#pragma unroll
  for (int i = 0; i < IT; ++i) {
    const int j = threadIdx.x + i * NT;
    if (j < n) {
      while (v[i] == kSent) v[i] = ld_poll(p.packets + j);
      p.packets[j] = kSent;
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int u = (v[i] >> (16 * h)) & 0xffff;
        take<W>(sm, 2 * j + h, u == 0x100 ? -1 : u);
      }
    }
  }
  __syncthreads();
}

template <int W, int NT>
struct Pre {
  static constexpr int N = (W * 256 + NT - 1) / NT;
  int64_t v[N];
  SGL_DEVICE void load(const Params& p) {
#pragma unroll
    for (int i = 0; i < N; ++i) {
      const int r = threadIdx.x + i * NT;
      v[i] = r < p.M * 8 ? p.slots[r] : 0;
    }
  }
};

template <int W, int NT>
SGL_DEVICE void build_meta(const Params& p, MetaSmem<W>& sm, const Pre<W, NT>& pre) {
  const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
  int cnt = 0, nt = 0, incl = 0;
  if (tid < kE) {
#pragma unroll
    for (int w = 0; w < W; ++w) cnt += __popc(sm.mask[w][tid]);
    nt = (cnt + (1 << p.shift) - 1) >> p.shift;
    incl = nt;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      const int o = __shfl_up_sync(0xffffffffu, incl, d);
      if (lane >= d) incl += o;
    }
    if (lane == 31) sm.wsum[wid] = incl;
  }
  __syncthreads();
  if (tid < kE) {
    const int v = lane < 8 ? sm.wsum[lane] : 0;
    const int before = __reduce_add_sync(0xffffffffu, lane < wid ? v : 0);
    const int total = __reduce_add_sync(0xffffffffu, v);
    const int t0 = before + incl - nt;
    const int sh = p.shift;
    const int end = (t0 << sh) + cnt;
    sm.off[tid] = t0 << sh;
    for (int j = 0; j < nt; ++j) {
      p.meta[kTileExpert + t0 + j] = tid;
      p.meta[kTileLimit + t0 + j] = min((t0 + j + 1) << sh, end);
    }
    // The expert kernel never reads padded rows; skip the long fill for wide tiles.
    if (sh == 3)
      for (int r = end; r < ((t0 + nt) << sh); ++r) p.meta[kPerm2Tok + r] = -1;
    if (tid == 0) {
      p.meta[kNumTiles] = total;
      if (total == 0) p.meta[kTileExpert] = 0;  // the expert kernel reads entry 0 even when empty
    }
  }
  __syncthreads();
#pragma unroll
  for (int it = 0; it < Pre<W, NT>::N; ++it) {
    const int r = tid + it * NT;
    if (r < p.M * 8) {
      const int e = sm.ids[r];
      const int t = r >> 3;
      int row = -1;
      if (e >= 0) {
        const int w = t >> 5;
        int rank = 0;
#pragma unroll
        for (int i = 0; i < W; ++i) {
          uint32_t m = sm.mask[i][e];
          if (i == w) m &= (1u << (t & 31)) - 1u;
          if (i <= w) rank += __popc(m);
        }
        row = sm.off[e] + rank;
        p.meta[kPerm2Tok + row] = t;
        p.dest[row] = pre.v[it];
      }
      p.meta[kExp2Perm + r] = row;
    }
  }
}

SGL_DEVICE void trig_at(const Params& p, int when) { if ((p.trig & 3) == when) pdl_go(); }

template <int W, int NT>
SGL_DEVICE void load_ids(const Params& p, MetaSmem<W>& sm) {
  constexpr int IT = (W * 256 + NT - 1) / NT;
  int v[IT];
#pragma unroll
  for (int i = 0; i < IT; ++i) { const int r = threadIdx.x + i * NT; v[i] = r < p.M * 8 ? __ldcg(p.ids + r) : -1; }
#pragma unroll
  for (int i = 0; i < IT; ++i) { const int r = threadIdx.x + i * NT; if (r < p.M * 8) take<W>(sm, r, v[i]); }
  __syncthreads();
}

// GIVEN: ids come from the caller instead of packets.
template <int W, bool GIVEN>
__global__ void __launch_bounds__(256) meta_kernel(const __grid_constant__ Params p) {
  constexpr int NT = 256;
  if (blockIdx.x > 0) {
    pdl_wait();
    pdl_go();
    quant_all<NT>(p, blockIdx.x - 1, gridDim.x - 1);
    return;
  }
  __shared__ MetaSmem<W> sm;
  Pre<W, NT> pre;
  pre.load(p);
  clear_mask<W, NT>(sm);
  __syncthreads();
  if constexpr (GIVEN) {
    pdl_wait();
    pdl_go();
    for (int i = threadIdx.x; i < p.maxtiles; i += NT) p.meta[kCounters + i] = 0;
    load_ids<W, NT>(p, sm);
  } else {
    trig_at(p, 0);
    get_ids<W, NT>(p, sm);
    trig_at(p, 1);
  }
  build_meta<W, NT>(p, sm, pre);
  if constexpr (!GIVEN) pdl_wait();
}

// ---- top-k. S > 1: poll S partials from gemm_kernel. S == 1: read p.scores.
// HAND 0: packets for meta_kernel. 1: CTA 0 polls packets. 2: one CTA, local. 3: last arriver.
// Quantization: extra CTAs after nroute, or (q_in) by the routing CTAs themselves.
template <int S, int NW, int W, int HAND>
__global__ void __launch_bounds__(NW * 32) topk_kernel(const __grid_constant__ Params p, int nroute, int tpc, int q_in) {
  constexpr int NT = NW * 32;
  constexpr int TPC = NW;  // rows per round
  const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
  if (static_cast<int>(blockIdx.x) >= nroute) {
    pdl_wait();
    if constexpr (HAND == 0) pdl_go(); else trig_at(p, 0);
    quant_all<NT>(p, blockIdx.x - nroute, gridDim.x - nroute);
    return;
  }
  constexpr int RR = S > 1 ? 2 : 1;  // rows reduced per round
  constexpr int NV = RR * 64;
  constexpr int SS = (S > 1 && NT / NV >= 2) ? ((NT / NV) > S ? S : NT / NV) : 1;
  constexpr int SPG = S / SS;
  __shared__ __align__(16) float sc[TPC][kE];
  __shared__ __align__(16) float red[S > 1 ? SS * RR * kE : 4];
  __shared__ bool masked[RR];
  __shared__ int last;
  __shared__ __align__(16) unsigned char mraw[HAND ? sizeof(MetaSmem<W>) : 16];
  MetaSmem<W>& sm = *reinterpret_cast<MetaSmem<W>*>(mraw);
  Pre<W, NT> pre;

  float bs[8];
  {
    const float4* b = reinterpret_cast<const float4*>(p.bias + lane * 8);
    unpack8(__ldg(b), __ldg(b + 1), bs);
  }
  const bool builder = HAND >= 2 || (HAND == 1 && blockIdx.x == 0);
  if (builder) {
    pre.load(p);
    clear_mask<W, NT>(sm);
  }
  const int tb = blockIdx.x * tpc, te = min(p.M, tb + tpc);
  int nvalid = p.M;
  if constexpr (S == 1) {
    pdl_wait();
    if constexpr (HAND == 0) pdl_go(); else trig_at(p, 0);
    for (int i = blockIdx.x * NT + tid; i < p.maxtiles; i += nroute * NT) p.meta[kCounters + i] = 0;
    if (p.nvalid) nvalid = *p.nvalid;
    if (builder) __syncthreads();
  } else {
    if constexpr (HAND == 0) pdl_go(); else trig_at(p, 0);
  }
  constexpr int STEP = S > 1 ? RR : NW;
  for (int t0 = tb; t0 < te; t0 += STEP) {
    const int nr = min(STEP, te - t0);
    const int i = tid % NV, sg = tid / NV;
    float* src = p.part + sg * SPG * kSplitStride + t0 * kE + i * 4;
    const bool part = S > 1 && tid < NV * SS && i < nr * 64;
    if constexpr (S > 1) {
      if (part) {
        uint4 v[SPG];
#pragma unroll
        for (int s = 0; s < SPG; ++s) v[s] = ld_poll4(src + s * kSplitStride);
        bool again;
        do {
          again = false;
#pragma unroll
          for (int s = 0; s < SPG; ++s)
            if (pending(v[s])) { v[s] = ld_poll4(src + s * kSplitStride); again = true; }
        } while (again);
        float4 a = make_float4(__uint_as_float(v[0].x), __uint_as_float(v[0].y), __uint_as_float(v[0].z), __uint_as_float(v[0].w));
#pragma unroll
        for (int s = 1; s < SPG; ++s) {
          a.x += __uint_as_float(v[s].x); a.y += __uint_as_float(v[s].y);
          a.z += __uint_as_float(v[s].z); a.w += __uint_as_float(v[s].w);
        }
        reinterpret_cast<float4*>(red)[tid] = a;
        if (tid < NV && (tid & 63) == 0) masked[tid >> 6] = v[0].x == kMasked;
      }
      __syncthreads();
    }
    if (wid < nr) {
      const int t = t0 + wid;
      int e = -1;
      float w = 0.f;
      const bool live = S > 1 ? !masked[wid] : t < nvalid;
      if (live) {
        float lg[8];
        if constexpr (S > 1) {
          const float4* r4 = reinterpret_cast<const float4*>(red + wid * kE) + 2 * lane;
          float4 a = r4[0], b = r4[1];
#pragma unroll
          for (int s = 1; s < SS; ++s) {
            const float4 c = r4[s * NV], d = r4[s * NV + 1];
            a.x += c.x; a.y += c.y; a.z += c.z; a.w += c.w;
            b.x += d.x; b.y += d.y; b.z += d.z; b.w += d.w;
          }
          unpack8(a, b, lg);
        } else {
          const float4* s4 = reinterpret_cast<const float4*>(p.scores + t * kE) + 2 * lane;
          unpack8(__ldcg(s4), __ldcg(s4 + 1), lg);
        }
        e = select8(lg, bs, sc[wid], lane);
        if constexpr (HAND <= 1) put_ids(p, t, lane, e);
        w = route_weight(lane < 8 ? sc[wid][e] : 0.0f, p.scale);
        __syncwarp();
      } else if constexpr (HAND <= 1) {
        put_ids(p, t, lane, e);
      }
      if (lane < 8) {
        p.ids[t * 8 + lane] = e;
        p.wts[t * 8 + lane] = w;
        if constexpr (HAND == 2) take<W>(sm, t * 8 + lane, e);
      }
    }
    if constexpr (S > 1) {
      if (part)
#pragma unroll
        for (int s = 0; s < SPG; ++s) *reinterpret_cast<uint4*>(src + s * kSplitStride) = make_uint4(kSent, kSent, kSent, kSent);
      if (t0 + STEP < te) __syncthreads();
    }
  }
  if (q_in) quant_all<NT>(p, blockIdx.x, nroute);
  if constexpr (HAND == 1) {
    if (builder) {
      __syncthreads();
      get_ids<W, NT>(p, sm);
      trig_at(p, 1);
      build_meta<W, NT>(p, sm, pre);
    } else trig_at(p, 1);
  } else if constexpr (HAND == 2) {
    __syncthreads();
    trig_at(p, 1);
    build_meta<W, NT>(p, sm, pre);
  } else if constexpr (HAND == 3) {
    __syncthreads();
    if (tid == 0) {
      uint32_t old;
      asm volatile("atom.add.acq_rel.gpu.u32 %0, [%1], 1;" : "=r"(old) : "l"(p.ticket) : "memory");
      last = old == static_cast<uint32_t>(nroute - 1);
      if (last) *p.ticket = 0;
    }
    __syncthreads();
    trig_at(p, 1);
    if (last) {
      load_ids<W, NT>(p, sm);
      build_meta<W, NT>(p, sm, pre);
    }
  }
  if constexpr (S > 1) pdl_wait();
}

// ---- host
using View = tvm::ffi::TensorView;

struct Cfg { int hand, tpc, nq, nw, gcfg; };
// cfg bits: hand 0-2, trig 3-4, tpc 5-9, nq 10-18 (511 = inside routing CTAs), gcfg 20-23, nopre 24, wide 25
inline Cfg decode(int64_t c, Params& p) {
  Cfg k{int(c & 7), int((c >> 5) & 31), int((c >> 10) & 511), ((c >> 19) & 1) ? 16 : 8, int((c >> 20) & 15)};
  p.trig = int((c >> 3) & 3) | (((c >> 24) & 1) ? 16 : 0);
  if ((c >> 25) & 1) {
    const int routes = p.M * kK, filled = min(kE, routes);
    p.shift = 5;
    p.maxtiles = filled + ((routes - filled) >> 5);
  }
  return k;
}

template <int S, int NW, int W, int HAND>
inline void launch_topk(const Params& p, DLDevice d, Cfg k) {
  int tpc = HAND == 2 ? p.M : max(1, k.tpc);
  const int nr = (p.M + tpc - 1) / tpc;
  const int qin = k.nq == 511;
  const int nq = (S > 1 || qin) ? 0 : k.nq;
  host::LaunchKernel(nr + nq, NW * 32, d).enable_pdl(true)(topk_kernel<S, NW, W, HAND>, p, nr, tpc, S > 1 ? 0 : qin);
  if constexpr (HAND == 0) host::LaunchKernel(1, 256, d).enable_pdl(true)(meta_kernel<W, false>, p);
}
template <int S, int NW, int W>
inline void dispatch_hand(const Params& p, DLDevice d, Cfg k) {
  if (k.hand == 0) launch_topk<S, NW, W, 0>(p, d, k);
  else launch_topk<S, NW, W, 1>(p, d, k);
}

template <int EM, int S, int TG, int TSP, int W>
inline void launch_fused(const Params& p, DLDevice d, bool early, Cfg k) {
  using g = GemmCfg<EM, S, 8, TG, TSP>;
  auto kern = gemm_kernel<EM, S, 8, TG, TSP>;
  host::init_once<g>(d.device_id, [&] {
    host::RuntimeDeviceCheck(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, g::SMEM));
    return true;
  });
  host::LaunchKernel(g::NCTA, 256, d, g::SMEM).enable_pdl(early)(kern, p);
  dispatch_hand<S, 8, W>(p, d, k);
}

inline Params bind(const View x, const View bias, const tvm::ffi::Optional<View> num_non_padded, const View q,
                   const View sf, const View ids, const View weights, const View meta, const View slots,
                   const View dest, const View ws, double scale, DLDevice& d) {
  using namespace host;
  auto dev = SymbolicDevice{};
  dev.set_options<kDLGPU>();
  auto m = SymbolicSize{"tokens"};
  TensorMatcher({m, 8192}).with_dtype<bf16_t>().with_device(dev).ensure_alignment(16).verify(x);
  TensorMatcher({256}).with_dtype<float>().with_device(dev).ensure_alignment(16).verify(bias);
  d = dev.unwrap();
  Params p{};
  p.M = static_cast<int>(m.unwrap());
  RuntimeCheck(p.M >= 1 && p.M <= kMaxRows, "tpx front: rows out of range");
  RuntimeCheck(meta.numel() >= kMetaSize && ids.numel() >= p.M * kK && weights.numel() >= p.M * kK &&
                   dest.numel() >= kMaxTiles * kTile && slots.numel() >= p.M * kK && q.numel() >= p.M * kH &&
                   sf.numel() >= p.M * 256 && ws.numel() >= kWsSize,
               "tpx front: buffers too small");
  p.x = static_cast<const bf16_t*>(x.data_ptr());
  p.bias = static_cast<const float*>(bias.data_ptr());
  if (num_non_padded.has_value()) p.nvalid = static_cast<const int32_t*>(num_non_padded.value().data_ptr());
  p.q = static_cast<fp8_e4m3_t*>(q.data_ptr());
  p.sf = static_cast<uint8_t*>(sf.data_ptr());
  p.ids = static_cast<int32_t*>(ids.data_ptr());
  p.wts = static_cast<float*>(weights.data_ptr());
  p.meta = static_cast<int32_t*>(meta.data_ptr());
  p.slots = static_cast<const int64_t*>(slots.data_ptr());
  p.dest = static_cast<int64_t*>(dest.data_ptr());
  p.packets = static_cast<uint32_t*>(ws.data_ptr());
  p.part = reinterpret_cast<float*>(p.packets + kWsPart);
  p.ticket = p.packets + kWsTicket;
  const int routes = p.M * kK, filled = min(kE, routes);
  p.maxtiles = filled + (routes - filled) / kTile;
  p.scale = static_cast<float>(scale);
  p.shift = 3;
  return p;
}

inline Cfg setup(int64_t cfg, Params& p, const View meta, const View dest) {
  Cfg k = decode(cfg, p);
  if (p.shift != 3)
    host::RuntimeCheck(meta.numel() >= kPerm2Tok + kWideRows && dest.numel() >= kWideRows, "tpx front: buffers too small");
  return k;
}

struct FastFront {
  static void run(const View x, const tvm::ffi::Optional<View> scores, const View bias,
                  const tvm::ffi::Optional<View> num_non_padded, const View q, const View sf, const View ids,
                  const View weights, const View meta, const View slots, const View dest, const View ws,
                  double scale, int64_t cfg) {
    DLDevice d;
    Params p = bind(x, bias, num_non_padded, q, sf, ids, weights, meta, slots, dest, ws, scale, d);
    Cfg k = setup(cfg, p, meta, dest);
    if (!scores.has_value()) {
      const int nq = min(128, (p.M * 1024 + 1023) / 1024);
      host::LaunchKernel(1 + nq, 256, d).enable_pdl(true)(meta_kernel<8, true>, p);
      return;
    }
    host::TensorMatcher({p.M, 256}).with_dtype<float>().with_device(d).ensure_alignment(16).verify(scores.value());
    p.scores = static_cast<const float*>(scores.value().data_ptr());
    if (p.M <= 32) dispatch_hand<1, 8, 1>(p, d, k);
    else if (p.M <= 64) dispatch_hand<1, 8, 2>(p, d, k);
    else if (p.M <= 128) dispatch_hand<1, 8, 4>(p, d, k);
    else dispatch_hand<1, 8, 8>(p, d, k);
  }

  static void fused(const View x, const View gate, const View bias, const tvm::ffi::Optional<View> num_non_padded,
                    const View q, const View sf, const View ids, const View weights, const View meta,
                    const View slots, const View dest, const View ws, double scale, bool early, int64_t cfg) {
    DLDevice d;
    Params p = bind(x, bias, num_non_padded, q, sf, ids, weights, meta, slots, dest, ws, scale, d);
    host::RuntimeCheck(p.M <= kFusedRows, "tpx front: too many rows for the fused router");
    host::TensorMatcher({256, 8192}).with_dtype<bf16_t>().with_device(d).ensure_alignment(16).verify(gate);
    p.gate = static_cast<const bf16_t*>(gate.data_ptr());
    Cfg k = setup(cfg, p, meta, dest);
    // gcfg 0: wide grid. 1: fewer CTAs, leaving SMs to the shared expert.
    if (p.M <= 8) {
      if (k.gcfg) launch_fused<4, 8, 1, 1, 1>(p, d, early, k);  // 32 CTAs
      else launch_fused<2, 16, 1, 1, 1>(p, d, early, k);        // 128
    } else if (p.M <= 16) {
      if (k.gcfg) launch_fused<2, 8, 2, 1, 1>(p, d, early, k);  // 64
      else launch_fused<2, 16, 2, 1, 1>(p, d, early, k);        // 128
    } else if (p.M <= 32) {
      if (k.gcfg) launch_fused<2, 8, 2, 2, 1>(p, d, early, k);  // 128
      else launch_fused<2, 8, 1, 4, 1>(p, d, early, k);         // 256
    } else {
      if (k.gcfg) launch_fused<4, 8, 2, 4, 2>(p, d, early, k);  // 128
      else launch_fused<2, 8, 2, 4, 2>(p, d, early, k);         // 256
    }
  }
};

}  // namespace sglang::ergo_tpx_fast2
