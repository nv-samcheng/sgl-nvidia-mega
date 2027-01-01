// SPDX-License-Identifier: Apache-2.0
// Front and combine of the output-split TP Ergo experts over W ranks.
// Global token t = owner * R + i. Each rank supplies R rows and receives their routed outputs.
// Rank r owns output channels [r*NC, (r+1)*NC) of every token.
//
//   front: routing CTAs pick the top 8 and multicast ids and weights as self-validating words;
//          sender CTAs quantize this rank's rows to MXFP8 and multicast them, and the last sender
//          of each rank arrives on a barrier that the expert kernel waits on before reading inputs;
//          CTA 0 builds the tile metadata, identical on every rank.
//   comb:  sums the per-route squares the expert kernel published, applies the per-expert norm and
//          the weighted sum on this rank's channels and sends the slice to the token owner.
//   recv:  moves the received slices into the output.
// Top-8 selection and quantization follow gate_dispatch.cuh.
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

#include <sgl_kernel/quantization/fp8.cuh>

#include <cstdint>

namespace sglang::ergo_spx {
using namespace device;
typedef uint32_t u32; typedef uint16_t u16; typedef unsigned long long u64;
constexpr int W = SPX_W;
constexpr int H = 8192, K = 8, E = 256, NC = H / W, NQ = NC / 128;
constexpr u32 SENT32 = 0xFFFFFFFFu, SENT16 = 0x80008000u;
#define SPX_DEV __device__ __forceinline__

// Exchange buffer offsets (bytes) into every rank's symmetric allocation:
//   q   [2][cap][8192]      s  [2][cap][256]
//   id  [2][cap][12] u64    2 id words (bit 63 set when filled) and 8 weight words (low word 1 when filled);
//                           idle at 0 and cleared by the reader
//   bar u32
//   qr  [2][maxrows][W][NQ] f32, idle at 0xFFFFFFFF
//   ob  [2][cap/W][8192] bf16, idle at -0
struct Ctx {
  char* peer[W];
  char* mc;
  long long o_q, o_s, o_id, o_bar, o_qr, o_ob;
  int* st;     // [0] epoch [1] comb arrivals [2] barrier base [3] sender arrivals [4] barrier target [8..9] qr multicast base
  int* tbase;
  int* meta;   // [0] tiles, [4..) expert, [4+maxt..) limit, perm[cap*8], gid[cap*8], tok[maxrows]
  u16* y;
  int rank, cap, maxt, maxrows;
};
enum { ST_EP = 0, ST_ARR = 1, ST_BAR = 2, ST_SARR = 3, ST_WANT = 4, ST_QR = 8 };

struct P {
  const Ctx* cx;
  const u16* x;
  const float* scores;  // [R, 256] or null
  const float* bias;
  const void* ids;      // [R, 8] int32 or int64 when scores is null
  const float* w;
  const int* nvalid;
  const float* gain;    // [256, NC]
  u16* out;
  int* dbg;             // optional [R, 8] chosen ids
  float eps, scale;
  int R, shift, nsend, nroute, id64, pad;
};

struct Meta { int *n, *e, *lim, *perm, *gid, *tok; };
SPX_DEV Meta meta(const Ctx& c) {
  Meta M; int r = c.cap * K;
  M.n = c.meta; M.e = c.meta + 4; M.lim = M.e + c.maxt; M.perm = M.lim + c.maxt; M.gid = M.perm + r; M.tok = M.gid + r;
  return M;
}

SPX_DEV uint4 ldv(const void* p) { uint4 v; asm volatile("ld.volatile.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p) : "memory"); return v; }
SPX_DEV void st4(void* p, uint4 v) { asm volatile("st.global.v4.u32 [%0], {%1,%2,%3,%4};" :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory"); }
SPX_DEV void mc4(void* p, uint4 v) { asm volatile("multimem.st.relaxed.sys.global.v4.f32 [%0], {%1,%2,%3,%4};" :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory"); }
SPX_DEV void mc2(void* p, uint2 v) { asm volatile("multimem.st.relaxed.sys.global.v2.f32 [%0], {%1,%2};" :: "l"(p), "r"(v.x), "r"(v.y) : "memory"); }
SPX_DEV u64 ld64(const void* p) { u64 v; asm volatile("ld.relaxed.sys.global.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory"); return v; }
SPX_DEV void mcred(void* p, u32 v) { asm volatile("multimem.red.release.sys.global.add.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory"); }
SPX_DEV u32 atom_ar(int* p) { u32 o; asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;" : "=r"(o) : "l"(p) : "memory"); return o; }
SPX_DEV u32 atom_ars(int* p) { u32 o; asm volatile("atom.acq_rel.sys.global.add.u32 %0, [%1], 1;" : "=r"(o) : "l"(p) : "memory"); return o; }
SPX_DEV int ldi(const int* p) { int v; asm volatile("ld.volatile.global.s32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v; }
SPX_DEV u64 gtime() { u64 t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
struct Spin { u64 dl = 0; SPX_DEV void tick() { u64 t = gtime(); if (!dl) dl = t + 60000000000ull; else if (t > dl) __trap(); } };
SPX_DEV void pdl_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
SPX_DEV void pdl_go() { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }

SPX_DEV float lo(u32 w) { return __uint_as_float(w << 16); }
SPX_DEV float hi(u32 w) { return __uint_as_float(w & 0xFFFF0000u); }
SPX_DEV u32 pk(float a, float b) { u32 r; asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(b), "f"(a)); return r; }
SPX_DEV bool d16(u32 w) { return (w & 0xFFFF) == 0x8000 || (w >> 16) == 0x8000; }
SPX_DEV bool d16(uint4 v) { return d16(v.x) | d16(v.y) | d16(v.z) | d16(v.w); }
SPX_DEV bool d32(uint4 v) { return (v.x == SENT32) | (v.y == SENT32) | (v.z == SENT32) | (v.w == SENT32); }
SPX_DEV u32 s16(u32 w) { if ((w & 0xFFFF) == 0x8000) w &= 0xFFFF0000u; if ((w >> 16) == 0x8000) w &= 0xFFFFu; return w; }
SPX_DEV uint4 fill4(u32 s) { return make_uint4(s, s, s, s); }

SPX_DEV size_t idoff(const Ctx& c, int ep, int t) { return c.o_id + ((size_t)(ep & 1) * c.cap + t) * 96; }
SPX_DEV u64 pack4(u32 a, u32 b, u32 c, u32 d) { return u64(a) | u64(b) << 9 | u64(c) << 18 | u64(d) << 27 | u64(1) << 63; }
SPX_DEV bool noid(uint4 v) { return !(v.y >> 31) || !(v.w >> 31); }
SPX_DEV size_t qroff(const Ctx& c, int ep) { return c.o_qr + (size_t)(ep & 1) * c.maxrows * (W * NQ * 4); }
SPX_DEV size_t oboff(const Ctx& c, int ep, int i) { return c.o_ob + ((size_t)(ep & 1) * (c.cap / W) + i) * (H * 2); }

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



// ---------------- front ----------------
// One warp quantizes 256 values.
SPX_DEV void quant256(const u16* x, int lane, uint2& q, u32& sw) {
  uint4 raw = __ldcg((const uint4*)x + lane);
  float v[8] = {lo(raw.x), hi(raw.x), lo(raw.y), hi(raw.y), lo(raw.z), hi(raw.z), lo(raw.w), hi(raw.w)};
  float mx = 0.f;
#pragma unroll
  for (int i = 0; i < 8; i++) mx = fmaxf(mx, fabsf(v[i]));
  mx = fmaxf(warp::reduce_max<4>(mx), 1e-10f);
  const u32 ex = fp8::cast_to_ue8m0(mx / math::FP8_E4M3_MAX);
  const float inv = __uint_as_float((254u - ex) << 23);
  AlignedVector<fp8x2_e4m3_t, 4> o;
#pragma unroll
  for (int j = 0; j < 4; ++j) o[j] = fp8::pack_fp8(v[2 * j] * inv, v[2 * j + 1] * inv);
  q = *reinterpret_cast<const uint2*>(o.data());
  sw = ex << (8 * ((lane >> 2) & 3));
  sw |= __shfl_xor_sync(0xffffffffu, sw, 4);
  sw |= __shfl_xor_sync(0xffffffffu, sw, 8);
}

// One warp routes row i and publishes its ids and weights.
SPX_DEV void route_row(const Ctx& c, const P& a, int ep, int i, int nv, int lane, float* sc) {
  char* p = c.mc + idoff(c, ep, c.rank * a.R + i);
  int e = -1; float w = 0.f;
  if (i < nv) {
    if (a.scores) {
      float lg[8], bs[8];
      const float4* s4 = (const float4*)(a.scores + i * E) + 2 * lane;
      const float4* b4 = (const float4*)(a.bias + lane * 8);
      unpack8(__ldcg(s4), __ldcg(s4 + 1), lg);
      unpack8(__ldg(b4), __ldg(b4 + 1), bs);
      e = select8(lg, bs, sc, lane);
      w = route_weight(lane < 8 ? sc[e] : 0.0f, a.scale);
    } else if (lane < 8) {
      e = a.id64 ? int(__ldcg((const long long*)a.ids + i * 8 + lane)) : __ldcg((const int*)a.ids + i * 8 + lane);
      w = __ldcg(a.w + i * 8 + lane);
    }
  }
  if (a.dbg && lane < 8) a.dbg[i * 8 + lane] = e;
  u32 u = (e < 0 || e >= E) ? 256u : u32(e);
  u32 v[8];
#pragma unroll
  for (int k = 0; k < 8; k++) v[k] = __shfl_sync(~0u, u, k);
  u32 w0 = __float_as_uint(w), w1 = __shfl_down_sync(~0u, w0, 1);
  if (lane == 16) {
    u64 x0 = pack4(v[0], v[1], v[2], v[3]), x1 = pack4(v[4], v[5], v[6], v[7]);
    mc4(p, make_uint4(u32(x0), u32(x0 >> 32), u32(x1), u32(x1 >> 32)));
  }
  // The combine reads and clears the weights of live routes only.
  u32 live = __ballot_sync(~0u, lane < 8 && u < 256);
  if (lane < 8 && !(lane & 1) && ((live >> lane) & 3)) {
    mc4(p + 16 + lane * 8, make_uint4((live >> lane) & 1, w0, (live >> (lane + 1)) & 1, w1));
  }
}

template <int NWD> struct MSm {
  u32 mask[NWD][E];
  u16 pre[NWD][E];
  u16 ids[NWD * 256];
  int ws[8];
};

template <int NWD, int NT>
SPX_DEV void build_meta(const Ctx& c, const P& a, MSm<NWD>& S, int ep) {
  const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
  const int tot = a.R * W, qoff = (ep & 1) * c.cap, sh = a.shift;
  Meta M = meta(c);
  char* me = c.peer[c.rank];
  constexpr int IT = (NWD * 32 + NT - 1) / NT;
  uint4 A[IT];
#pragma unroll
  for (int k = 0; k < IT; k++) {
    int i = tid + k * NT; A[k] = make_uint4(0, 0, 0, 0);
    if (i < tot) A[k] = ldv(me + idoff(c, ep, i));
  }
#pragma unroll
  for (int k = 0; k < IT; k++) {
    int i = tid + k * NT;
    if (i < tot) {
      char* p = me + idoff(c, ep, i);
      if (noid(A[k])) { Spin s; do { s.tick(); A[k] = ldv(p); } while (noid(A[k])); }
      st4(p, make_uint4(0, 0, 0, 0));
      u64 l = u64(A[k].x) | u64(A[k].y) << 32, h = u64(A[k].z) | u64(A[k].w) << 32;
      u32 o[4];
#pragma unroll
      for (int j = 0; j < 4; j++) {
        u64 src = j < 2 ? l : h;
        u32 e0 = u32(src >> (18 * (j & 1))) & 511, e1 = u32(src >> (18 * (j & 1) + 9)) & 511;
        o[j] = e0 | e1 << 16;
        if (e0 < 256) atomicOr(&S.mask[i >> 5][e0], 1u << (i & 31));
        if (e1 < 256) atomicOr(&S.mask[i >> 5][e1], 1u << (i & 31));
      }
      *(uint4*)&S.ids[i * 8] = make_uint4(o[0], o[1], o[2], o[3]);
    }
  }
  __syncthreads();
  int cnt = 0, nt = 0, incl = 0;
  if (tid < E) {
#pragma unroll
    for (int w = 0; w < NWD; w++) cnt += __popc(S.mask[w][tid]);
    nt = (cnt + (1 << sh) - 1) >> sh; incl = nt;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) { int o = __shfl_up_sync(0xffffffffu, incl, d); if (lane >= d) incl += o; }
    if (lane == 31) S.ws[wid] = incl;
  }
  __syncthreads();
  if (tid < E) {
    int v = lane < 8 ? S.ws[lane] : 0;
    int t0 = __reduce_add_sync(0xffffffffu, lane < wid ? v : 0) + incl - nt;
    int all = __reduce_add_sync(0xffffffffu, v);
    int acc = t0 << sh, end = acc + cnt;
#pragma unroll
    for (int w = 0; w < NWD; w++) { S.pre[w][tid] = acc; acc += __popc(S.mask[w][tid]); }
    for (int j = 0; j < nt; j++) { M.e[t0 + j] = tid; M.lim[t0 + j] = min((t0 + j + 1) << sh, end); }
    if (tid == 0) { *M.n = all; if (!all) M.e[0] = 0; }
  }
  __syncthreads();
  constexpr int RT = NWD * 256 / NT;
#pragma unroll
  for (int k = 0; k < RT; k++) {
    int r = tid + k * NT;
    if (r < tot * 8) {
      int e = S.ids[r], i = r >> 3, w = i >> 5;
      if (e >= 256) { M.perm[r] = -1; M.gid[r] = 0; }
      else {
        int row = S.pre[w][e] + __popc(S.mask[w][e] & ((1u << (i & 31)) - 1u));
        M.tok[row] = i + qoff; M.perm[r] = row; M.gid[r] = e;
      }
    }
  }
}

constexpr int RW = 4;  // routing warps per routing CTA

SPX_DEV void send_rows(const Ctx& c, const P& a, int ep, int b, int nw) {
  const int tid = threadIdx.x, lane = tid & 31, gw = b * nw + (tid >> 5);
  const size_t base = ((size_t)(ep & 1) * c.cap + (size_t)c.rank * a.R) * 32;
  char* dq = c.mc + c.o_q; char* ds = c.mc + c.o_s;
  for (int ch = gw; ch < a.R * 32; ch += a.nsend * nw) {
    uint2 q; u32 sw;
    quant256(a.x + (size_t)ch * 256, lane, q, sw);
    u32 sw1 = __shfl_sync(~0u, sw, 16);
    u32 x2 = __shfl_down_sync(~0u, q.x, 1), y2 = __shfl_down_sync(~0u, q.y, 1);
    size_t g = base + ch;
    if (!(lane & 1)) mc4(dq + g * 256 + lane * 8, make_uint4(q.x, q.y, x2, y2));
    if (lane == 0) mc2(ds + g * 8, make_uint2(sw, sw1));
  }
  __syncthreads();
  // The last sender arrives for the whole rank.
  if (tid == 0 && atom_ars(c.st + ST_SARR) == u32(a.nsend - 1)) {
    c.st[ST_SARR] = 0; mcred(c.mc + c.o_bar, 1);
  }
}

// grid: [nroute routing CTAs][1 metadata CTA][nsend sender CTAs]
template <int NWD, int NT>
__global__ void __launch_bounds__(NT) front_k(const __grid_constant__ P a) {
  constexpr int NW = NT / 32;
  __shared__ __align__(16) char smem[sizeof(MSm<NWD>) > RW * 1024 ? sizeof(MSm<NWD>) : RW * 1024];
  const Ctx& c = *a.cx;
  const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
  const int b = int(blockIdx.x) - a.nroute;
  MSm<NWD>& S = *(MSm<NWD>*)smem;
  if (b == 0) {
    for (int i = tid; i < NWD * E; i += NT) (&S.mask[0][0])[i] = 0;
    __syncthreads();
  }
  pdl_wait();
  pdl_go();
  const int ep = ldi(c.st + ST_EP) + 1;
  if (b < 0) {
    int i = blockIdx.x * RW + wid;
    if (wid < RW && i < a.R) route_row(c, a, ep, i, a.nvalid ? __ldcg(a.nvalid) : a.R, lane, (float*)smem + wid * E);
    return;
  }
  if (b == 0) {
    if (tid == NT - 1) {
      *(long long*)(c.st + ST_QR) = (long long)(c.mc + qroff(c, ep));
      int want = ldi(c.st + ST_BAR) + W;
      c.st[ST_WANT] = want; c.st[ST_BAR] = want;
    }
    build_meta<NWD, NT>(c, a, S, ep);
    return;
  }
  send_rows(c, a, ep, b - 1, NW);
}

// ---------------- combine ----------------
SPX_DEV float wload(const Ctx& c, int ep, int tok, int k) {
  u64* p = (u64*)(c.peer[c.rank] + idoff(c, ep, tok)) + 2 + k; u64 v = ld64(p);
  if (!u32(v)) { Spin s; do { s.tick(); v = ld64(p); } while (!u32(v)); }
  return __uint_as_float(u32(v >> 32));
}

constexpr int CV = 8, CG = 2, CNT = NC / CV, CKG = K / CG, CTT = CNT * CG;
constexpr int CNV = W * NQ / 4;  // uint4 of partial squares per route
constexpr int LPR = CNV < CTT / 8 ? CNV : CTT / 8;

SPX_DEV void wclear(const Ctx& c, int ep, int tok, int k) { ((u64*)(c.peer[c.rank] + idoff(c, ep, tok)))[2 + k] = 0; }

__global__ void __launch_bounds__(CTT) comb_k(const __grid_constant__ P a) {
  __shared__ float fac[8];
  __shared__ __align__(16) float hand[NC];
  const Ctx& c = *a.cx;
  const int tok = blockIdx.x, tid = threadIdx.x, g = tid / CNT, col = (tid % CNT) * CV;
  Meta M = meta(c);
  // Every CTA of the expert kernel passes its own wait on the front before it releases this grid, so the
  // epoch, the metadata and the route weights are final here.
  const int ep = ldi(c.st + ST_EP) + 1;
  char* me = c.peer[c.rank];
  const int o = tok / a.R;
  char* dst = c.peer[o] + oboff(c, ep, tok - o * a.R) + (c.rank * NC + col) * 2;
  int4 p0 = __ldcg((const int4*)(M.perm + tok * K)), p1 = __ldcg((const int4*)(M.perm + tok * K) + 1);
  const bool any = max(max(max(p0.x, p0.y), max(p0.z, p0.w)), max(max(p1.x, p1.y), max(p1.z, p1.w))) >= 0;
  int row[CKG];
  float gn[CKG][CV];
  const int k = tid / LPR, sub = tid % LPR;
  int r = -1; float wk = 0.f;
  if (any) {
#pragma unroll
    for (int j = 0; j < CKG; j++) {
      int q = g * CKG + j;
      row[j] = __ldcg(M.perm + tok * K + q);
      const float4* gp = (const float4*)(a.gain + (size_t)__ldcg(M.gid + tok * K + q) * NC + col);
      unpack8(__ldg(gp), __ldg(gp + 1), gn[j]);
    }
    if (tid < 8 * LPR) {
      r = __ldcg(M.perm + tok * K + k);
      if (r >= 0) wk = wload(c, ep, tok, k);
    }
  }
  pdl_wait();
  pdl_go();
  if (tid == 0 && atom_ar(c.st + ST_ARR) == gridDim.x - 1) { c.st[ST_ARR] = 0; c.st[ST_EP] = ep; }
  {
    int nt = __ldcg(M.n);
    for (int i = tok * CTT + tid; i < nt; i += gridDim.x * CTT) c.tbase[i] += 32;
  }
  if (!any) {
    if (g == 0) st4(dst, make_uint4(0, 0, 0, 0));
    return;
  }
  uint4 yr[CKG];
#pragma unroll
  for (int j = 0; j < CKG; j++) yr[j] = row[j] >= 0 ? __ldcg((const uint4*)(c.y + (size_t)row[j] * NC + col)) : make_uint4(0, 0, 0, 0);
  if (tid < 8 * LPR) {
    float s = 0.f;
    if (r >= 0) {
      char* p = me + qroff(c, ep) + (size_t)r * (W * NQ * 4);
      constexpr int PER = CNV / LPR;
      uint4 v[PER];
#pragma unroll
      for (int j = 0; j < PER; j++) v[j] = ldv(p + (sub + j * LPR) * 16);
#pragma unroll
      for (int j = 0; j < PER; j++) {
        char* q = p + (sub + j * LPR) * 16;
        if (d32(v[j])) { Spin sp; do { sp.tick(); v[j] = ldv(q); } while (d32(v[j])); }
        st4(q, fill4(SENT32));
        s += (__uint_as_float(v[j].x) + __uint_as_float(v[j].y)) + (__uint_as_float(v[j].z) + __uint_as_float(v[j].w));
      }
    }
#pragma unroll
    for (int d = LPR / 2; d; d >>= 1) s += __shfl_xor_sync(0xffffffffu, s, d);
    if (sub == 0) {
      fac[k] = r >= 0 ? __fmul_rn(wk, rsqrtf(s / (float)H + a.eps)) : 0.f;
      if (r >= 0) wclear(c, ep, tok, k);
    }
  }
#pragma unroll
  for (int j = 0; j < CKG; j++) {
    u32 w4[4] = {yr[j].x, yr[j].y, yr[j].z, yr[j].w};
#pragma unroll
    for (int i = 0; i < 4; i++) {
      u32 t = pk(__fmul_rn(lo(w4[i]), gn[j][2 * i]), __fmul_rn(hi(w4[i]), gn[j][2 * i + 1]));
      gn[j][2 * i] = lo(t); gn[j][2 * i + 1] = hi(t);
    }
  }
  __syncthreads();
  float acc[CV];
#pragma unroll
  for (int i = 0; i < CV; i++) acc[i] = 0.f;
#pragma unroll
  for (int j = 0; j < CKG; j++) {
    float f = fac[g * CKG + j];
#pragma unroll
    for (int i = 0; i < CV; i++) acc[i] = __fmaf_rn(gn[j][i], f, acc[i]);
  }
  if (g == 1) {
#pragma unroll
    for (int i = 0; i < CV; i += 4) *(float4*)&hand[col + i] = make_float4(acc[i], acc[i + 1], acc[i + 2], acc[i + 3]);
  }
  __syncthreads();
  if (g == 0) {
#pragma unroll
    for (int i = 0; i < CV; i++) acc[i] = __fadd_rn(acc[i], hand[col + i]);
    st4(dst, make_uint4(s16(pk(acc[0], acc[1])), s16(pk(acc[2], acc[3])), s16(pk(acc[4], acc[5])), s16(pk(acc[6], acc[7]))));
  }
}

__global__ void __launch_bounds__(256) recv_k(const __grid_constant__ P a) {
  const Ctx& c = *a.cx;
  pdl_wait(); pdl_go();
  int s = blockIdx.x * 256 + threadIdx.x;
  char* p = c.peer[c.rank] + oboff(c, ldi(c.st + ST_EP), 0) + (size_t)s * 16;
  uint4 v = ldv(p);
  if (d16(v)) { Spin sp; do { sp.tick(); v = ldv(p); } while (d16(v)); }
  st4(p, fill4(SENT16));
  st4(a.out + (size_t)s * 8, v);
}

using View = tvm::ffi::TensorView;

struct Chain {
  // routes: fp32 [R, 256] logits, or int32/int64 [>=R, 8] ids with fp32 [>=R, 8] weights.
  static void front(const View cx, const View x, const View routes, const tvm::ffi::Optional<View> wts, const View bias,
                    const tvm::ffi::Optional<View> nvalid, const tvm::ffi::Optional<View> dbg, int64_t cap, int64_t shift,
                    int64_t nsend, double scale) {
    using namespace host;
    auto dev = SymbolicDevice{};
    dev.set_options<kDLGPU>();
    auto m = SymbolicSize{"rows"};
    TensorMatcher({m, 8192}).with_dtype<bf16_t>().with_device(dev).ensure_alignment(16).verify(x);
    TensorMatcher({256}).with_dtype<float>().with_device(dev).ensure_alignment(16).verify(bias);
    RuntimeCheck(cx.numel() * 8 >= int64_t(sizeof(Ctx)), "spx: bad context");
    P p{};
    p.R = int(m.unwrap());
    const int tot = p.R * W;
    RuntimeCheck(p.R >= 1 && tot <= cap && tot <= 640, "spx front: rows out of range");
    RuntimeCheck(shift >= 3 && shift <= 5, "spx front: bad tile");
    p.cx = static_cast<const Ctx*>(cx.data_ptr());
    p.x = static_cast<const u16*>(x.data_ptr());
    p.bias = static_cast<const float*>(bias.data_ptr());
    if (wts.has_value()) {
      RuntimeCheck(routes.numel() >= p.R * K && wts.value().numel() >= p.R * K && is_type<float>(wts.value().dtype()), "spx front: bad routes");
      p.id64 = is_type<int64_t>(routes.dtype());
      RuntimeCheck(p.id64 || is_type<int32_t>(routes.dtype()), "spx front: ids must be int32 or int64");
      p.ids = routes.data_ptr();
      p.w = static_cast<const float*>(wts.value().data_ptr());
    } else {
      TensorMatcher({p.R, 256}).with_dtype<float>().with_device(dev).ensure_alignment(16).verify(routes);
      p.scores = static_cast<const float*>(routes.data_ptr());
    }
    if (nvalid.has_value()) {
      RuntimeCheck(is_type<int32_t>(nvalid.value().dtype()), "spx front: bound must be int32");
      p.nvalid = static_cast<const int*>(nvalid.value().data_ptr());
    }
    if (dbg.has_value()) p.dbg = static_cast<int*>(dbg.value().data_ptr());
    p.shift = int(shift);
    p.scale = float(scale);
    p.nroute = (p.R + RW - 1) / RW;
    p.nsend = int(nsend);
    DLDevice d = dev.unwrap();
    dim3 grid(1 + p.nroute + p.nsend);
    if (tot <= 64) LaunchKernel(grid, 256, d).enable_pdl(true)(front_k<2, 256>, p);
    else if (tot <= 128) LaunchKernel(grid, 256, d).enable_pdl(true)(front_k<4, 256>, p);
    else if (tot <= 256) LaunchKernel(grid, 512, d).enable_pdl(true)(front_k<8, 512>, p);
    else if (tot <= 512) LaunchKernel(grid, 512, d).enable_pdl(true)(front_k<16, 512>, p);
    else LaunchKernel(grid, 512, d).enable_pdl(true)(front_k<20, 512>, p);
  }

  static void comb(const View cx, const View gain, const View out, double eps) {
    using namespace host;
    auto dev = SymbolicDevice{};
    dev.set_options<kDLGPU>();
    auto m = SymbolicSize{"rows"};
    TensorMatcher({m, 8192}).with_dtype<bf16_t>().with_device(dev).ensure_alignment(16).verify(out);
    TensorMatcher({256, NC}).with_dtype<float>().with_device(dev).ensure_alignment(16).verify(gain);
    P p{};
    p.R = int(m.unwrap());
    p.cx = static_cast<const Ctx*>(cx.data_ptr());
    p.gain = static_cast<const float*>(gain.data_ptr());
    p.out = static_cast<u16*>(out.data_ptr());
    p.eps = float(eps);
    DLDevice d = dev.unwrap();
    LaunchKernel(p.R * W, CTT, d).enable_pdl(true)(comb_k, p);
    LaunchKernel(p.R * 4, 256, d).enable_pdl(true)(recv_k, p);
  }
};

}  // namespace sglang::ergo_spx
