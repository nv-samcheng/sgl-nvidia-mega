// SPDX-License-Identifier: Apache-2.0
// Front and combine of the bit-exact output-split Ergo experts over W ranks (after g23's spx chain).
// Global token t = owner * R + i. Each rank supplies the R rows MegaMoE's pre-dispatch wrote into its
// symmetric buffer (MXFP8 codes, UE8M0 scales, int64 ids, FP32 weights). Rank r owns output channels
// [r*NC, (r+1)*NC) of every token.
//
//   front: multicasts ids, weights, codes and scales unchanged; CTA 0 builds the tile metadata.
//   comb:  sums the 64 per-tile partials the expert kernel published and applies MegaMoE's norm and
//          combine arithmetic on this rank's channels, then sends the slice to the receiving ranks.
//   recv:  moves the received slices into the output.
// Build without --use_fast_math.
#pragma once

#include <tvm/ffi/container/tensor.h>

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>

#include <cuda_bf16.h>
#include <cstdint>

namespace sglang::ergo_xsx8 {
typedef uint32_t u32; typedef uint16_t u16; typedef unsigned long long u64;
constexpr int W = XSX_W;
constexpr int H = 8192, K = 8, E = 256, NC = H / W, NQ = NC / 128;
// Empty-slot marker. Neither FP32 arithmetic nor cvt.rn.bf16x2.f32 produces this word.
constexpr u32 SENT = 0xFFFFFFFFu;
#define XSX_DEV __device__ __forceinline__

// Exchange buffer offsets (bytes) into every rank's symmetric allocation:
//   q   [2][cap][8192]      s  [2][cap][256]
//   id  [2][cap][12] u64    2 id words (bit 63 set) and 8 weight words (low word 1); idle 0, cleared by the reader
//   bar u32
//   qr  [2][maxrows][64] f32, idle SENT
//   tot [2][cap][8] f32, idle SENT
//   ob  [2][obrows][8192] bf16, idle SENT
struct Ctx {
  char* peer[W];
  char* mc;
  long long o_q, o_s, o_id, o_bar, o_qr, o_tot, o_ob;
  int* st;     // [0] epoch [1] comb arrivals [2] barrier base [3] sender arrivals [4] barrier target [8..9] qr multicast base
  int* tbase;
  int* meta;   // [0] tiles, [4..) expert, [4+maxt..) limit, perm[cap*8], gid[cap*8], tok[maxrows]
  u16* y;
  float* acc;  // [cap][8] local accumulators, idle 0
  int rank, cap, maxt, maxrows;
  int obrows, pad0, pad1, pad2;
};
enum { ST_EP = 0, ST_ARR = 1, ST_BAR = 2, ST_SARR = 3, ST_WANT = 4, ST_QR = 8 };
// How the 64 partials are summed.
enum { M_FIXED = 0, M_SHARED = 1, M_LOCAL = 2, M_REV = 3, M_PRE = 4, M_EARLY = 5 };
// Who receives a token's output.
enum { D_GROUP = 0, D_ALL = 1, D_OWNER = 2 };

struct P {
  const Ctx* cx;
  const char* x;        // [R, 8192] e4m3
  const char* sf;       // [R, 256] ue8m0
  const long long* ids; // [R, 8]
  const float* w;       // [R, 8]
  const float* gain;    // [256, NC]
  u16* out;
  float* dbg;           // optional [cap*8][65]: partials and total used
  long long sf_stride;
  float eps;
  int R, shift, nsend, nroute, dlv, fuse;
};

struct Meta { int *n, *e, *lim, *perm, *gid, *tok; };
XSX_DEV Meta meta(const Ctx& c) {
  Meta M; int r = c.cap * K;
  M.n = c.meta; M.e = c.meta + 4; M.lim = M.e + c.maxt; M.perm = M.lim + c.maxt; M.gid = M.perm + r; M.tok = M.gid + r;
  return M;
}

XSX_DEV uint4 ldv(const void* p) { uint4 v; asm volatile("ld.volatile.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p) : "memory"); return v; }
XSX_DEV void st4(void* p, uint4 v) { asm volatile("st.global.v4.u32 [%0], {%1,%2,%3,%4};" :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory"); }
XSX_DEV void mc4(void* p, uint4 v) { asm volatile("multimem.st.relaxed.sys.global.v4.f32 [%0], {%1,%2,%3,%4};" :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory"); }
XSX_DEV u64 ld64(const void* p) { u64 v; asm volatile("ld.relaxed.sys.global.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory"); return v; }
XSX_DEV void mcred(void* p, u32 v) { asm volatile("multimem.red.release.sys.global.add.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory"); }
XSX_DEV u32 atom_ar(int* p) { u32 o; asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;" : "=r"(o) : "l"(p) : "memory"); return o; }
XSX_DEV u32 atom_ars(int* p) { u32 o; asm volatile("atom.acq_rel.sys.global.add.u32 %0, [%1], 1;" : "=r"(o) : "l"(p) : "memory"); return o; }
// deep_gemm::ptx::red_add_sys(const float*, const float&)
XSX_DEV void red_add_sys(const float* p, float v) { asm volatile("red.sys.global.add.f32 [%0], %1;" :: "l"(p), "f"(v) : "memory"); }
XSX_DEV int ldi(const int* p) { int v; asm volatile("ld.volatile.global.s32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v; }
XSX_DEV u64 gtime() { u64 t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
struct Spin { u64 dl = 0; XSX_DEV void tick() { u64 t = gtime(); if (!dl) dl = t + 60000000000ull; else if (t > dl) __trap(); } };
XSX_DEV void pdl_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
XSX_DEV void pdl_go() { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }
XSX_DEV bool empty4(uint4 v) { return (v.x == SENT) | (v.y == SENT) | (v.z == SENT) | (v.w == SENT); }
XSX_DEV uint4 fill4(u32 s) { return make_uint4(s, s, s, s); }
XSX_DEV uint4 poll4(char* p, uint4 v) {
  if (empty4(v)) { Spin s; do { s.tick(); v = ldv(p); } while (empty4(v)); }
  st4(p, fill4(SENT));
  return v;
}
XSX_DEV float faddz(float a, float b) { float r; asm("add.rn.ftz.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b)); return r; }
XSX_DEV u32 s32(float f) { u32 w = __float_as_uint(f); return w == SENT ? 0x7FFFFFFFu : w; }

XSX_DEV size_t idoff(const Ctx& c, int ep, int t) { return c.o_id + ((size_t)(ep & 1) * c.cap + t) * 96; }
XSX_DEV u64 pack4(u32 a, u32 b, u32 c, u32 d) { return u64(a) | u64(b) << 9 | u64(c) << 18 | u64(d) << 27 | u64(1) << 63; }
XSX_DEV bool noid(uint4 v) { return !(v.y >> 31) || !(v.w >> 31); }
XSX_DEV size_t qroff(const Ctx& c, int ep) { return c.o_qr + (size_t)(ep & 1) * c.maxrows * 256; }
XSX_DEV size_t totoff(const Ctx& c, int ep, int t) { return c.o_tot + ((size_t)(ep & 1) * c.cap + t) * 32; }
XSX_DEV size_t oboff(const Ctx& c, int ep, int i) { return c.o_ob + ((size_t)(ep & 1) * c.obrows + i) * (H * 2); }

// ---------------- front ----------------
XSX_DEV void send_ids(const Ctx& c, const P& a, int ep, int i, int lane) {
  char* p = c.mc + idoff(c, ep, c.rank * a.R + i);
  int e = -1; float w = 0.f;
  if (lane < 8) {
    e = int(__ldcg(a.ids + i * 8 + lane));
    w = __ldcg(a.w + i * 8 + lane);
  }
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
XSX_DEV void build_meta(const Ctx& c, const P& a, MSm<NWD>& S, int ep) {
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

constexpr int RW = 4;  // id warps per id CTA

// One warp moves 512 code bytes and the 16 scale bytes that go with them.
XSX_DEV void send_rows(const Ctx& c, const P& a, int ep, int b, int nw) {
  const int tid = threadIdx.x, lane = tid & 31, gw = b * nw + (tid >> 5);
  const size_t base = ((size_t)(ep & 1) * c.cap + (size_t)c.rank * a.R) * 16;
  char* dq = c.mc + c.o_q; char* ds = c.mc + c.o_s;
  for (int ch = gw; ch < a.R * 16; ch += a.nsend * nw) {
    uint4 q = __ldcg((const uint4*)(a.x + (size_t)ch * 512) + lane);
    size_t g = base + ch;
    mc4(dq + g * 512 + lane * 16, q);
    if (lane == 0) mc4(ds + g * 16, __ldcg((const uint4*)(a.sf + (size_t)(ch >> 4) * a.sf_stride + (ch & 15) * 16)));
  }
  __syncthreads();
  // The last sender arrives for the whole rank.
  if (tid == 0 && atom_ars(c.st + ST_SARR) == u32(a.nsend - 1)) {
    c.st[ST_SARR] = 0; mcred(c.mc + c.o_bar, 1);
  }
}

// grid: [nroute id CTAs][1 metadata CTA][nsend sender CTAs]
template <int NWD, int NT>
__global__ void __launch_bounds__(NT) front_k(const __grid_constant__ P a) {
  constexpr int NW = NT / 32;
  __shared__ __align__(16) char smem[sizeof(MSm<NWD>)];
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
    if (wid < RW && i < a.R) send_ids(c, a, ep, i, lane);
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
XSX_DEV float wload(const Ctx& c, int ep, int tok, int k) {
  u64* p = (u64*)(c.peer[c.rank] + idoff(c, ep, tok)) + 2 + k; u64 v = ld64(p);
  if (!u32(v)) { Spin s; do { s.tick(); v = ld64(p); } while (!u32(v)); }
  *p = 0;
  return __uint_as_float(u32(v >> 32));
}

XSX_DEV void deliver(const Ctx& c, const P& a, int ep, int tok, int col, uint4 v) {
  const int o = tok / a.R, i = tok - o * a.R;
  const size_t co = (size_t)(c.rank * NC + col) * 2;
  if (a.dlv == D_OWNER) { st4(c.peer[o] + oboff(c, ep, i) + co, v); return; }
  if (a.dlv == D_ALL || W == 8) { mc4(c.mc + oboff(c, ep, tok) + co, v); return; }
  const int g0 = o & ~7;
  const size_t off = oboff(c, ep, (o & 7) * a.R + i) + co;
#pragma unroll
  for (int d = 0; d < 8; d++) st4(c.peer[g0 + ((d + c.rank) & 7)] + off, v);
}

template <int TT>
XSX_DEV void drain(const Ctx& c, const P& a, int ep, int b, int nb) {
  const int rows = a.dlv == D_OWNER ? a.R : a.R * 8;
  const int first = a.dlv == D_ALL ? (c.rank & ~7) * a.R : 0;
  const int n = rows * (H / 8), stride = nb * TT;
  char* src = c.peer[c.rank] + oboff(c, ep, first);
  for (int s0 = b * TT + threadIdx.x; s0 < n; s0 += stride * 4) {
    uint4 v[4];
#pragma unroll
    for (int u = 0; u < 4; u++) { int s = s0 + u * stride; if (s < n) v[u] = ldv(src + (size_t)s * 16); }
#pragma unroll
    for (int u = 0; u < 4; u++) {
      int s = s0 + u * stride;
      if (s < n) st4(a.out + (size_t)s * 8, poll4(src + (size_t)s * 16, v[u]));
    }
  }
}

XSX_DEV u32 pk2(float2 f) { __nv_bfloat162 r = __float22bfloat162_rn(f); return *reinterpret_cast<u32*>(&r); }
XSX_DEV float2 un2(u32 w) { return __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&w)); }

// M_PRE: this rank's share of the shared sums, started beside the expert kernel. One CTA of 128 threads per token.
__global__ void __launch_bounds__(128) sum_k(const __grid_constant__ P a) {
  __shared__ __align__(16) float tot[8];
  const Ctx& c = *a.cx;
  const int tid = threadIdx.x, k = tid >> 4, sub = tid & 15, tok = blockIdx.x * W + c.rank;
  pdl_go();
  const int ep = ldi(c.st + ST_EP) + 1;
  Meta M = meta(c);
  int r = __ldcg(M.perm + tok * K + k);
  int4 p0 = __ldcg((const int4*)(M.perm + tok * K)), p1 = __ldcg((const int4*)(M.perm + tok * K) + 1);
  if (max(max(max(p0.x, p0.y), max(p0.z, p0.w)), max(max(p1.x, p1.y), max(p1.z, p1.w))) < 0) return;
  float s = 0.f;
  if (r >= 0) {
    char* p = c.peer[c.rank] + qroff(c, ep) + (size_t)r * 256 + sub * 16;
    uint4 v = poll4(p, ldv(p));
    if (a.dbg) *(uint4*)(a.dbg + ((size_t)tok * 8 + k) * 68 + sub * 4) = v;
    float* ac = c.acc + tok * 8 + k;
    red_add_sys(ac, __uint_as_float(v.x)); red_add_sys(ac, __uint_as_float(v.y));
    red_add_sys(ac, __uint_as_float(v.z)); red_add_sys(ac, __uint_as_float(v.w));
  }
  __syncwarp();  // the other half of the warp may hold a masked route
  if (r >= 0 && sub == 0) { float* ac = c.acc + tok * 8 + k; s = __ldcg(ac); *ac = 0.f; }
  if (sub == 0) tot[k] = s;
  __syncthreads();
  if (tid < 2) {
    float4 v = *(float4*)&tot[tid * 4];
    mc4(c.mc + totoff(c, ep, tok) + tid * 16, make_uint4(s32(v.x), s32(v.y), s32(v.z), s32(v.w)));
  }
}

// V channels per thread, CG groups of consecutive slots. Slots accumulate in slot order.
template <int V, int CG, int MODE>
__global__ void __launch_bounds__((NC / V) * CG) comb_k(const __grid_constant__ P a) {
  constexpr int NT = NC / V, KG = K / CG, TT = NT * CG, NV = V / 2;
  static_assert(TT % 64 == 0 && TT >= 64, "block");
  constexpr int LPR = TT >= 128 ? 16 : 8;  // lanes per route while summing
  constexpr int PER = 16 / LPR;
  __shared__ float fac[8];
  __shared__ __align__(16) float part[8][64];
  __shared__ __align__(16) float tot[8];
  __shared__ __align__(16) float chain[CG > 1 ? NC : 4];
  __shared__ __align__(16) u32 obuf[V == 8 ? 4 : NC / 2];
  const Ctx& c = *a.cx;
  const int tid = threadIdx.x, g = tid / NT, col = (tid % NT) * V;
  const int T = a.R * W;
  Meta M = meta(c);
  // Every CTA of the expert kernel passes its own wait on the front before it releases this grid, so the
  // epoch, the metadata and the route weights are final here.
  const int ep = ldi(c.st + ST_EP) + 1;
  char* me = c.peer[c.rank];
  char* qr = me + qroff(c, ep);
  bool waited = false;
  for (int tok = blockIdx.x; tok < T; tok += gridDim.x) {
    int4 p0 = __ldcg((const int4*)(M.perm + tok * K)), p1 = __ldcg((const int4*)(M.perm + tok * K) + 1);
    const bool any = max(max(max(p0.x, p0.y), max(p0.z, p0.w)), max(max(p1.x, p1.y), max(p1.z, p1.w))) >= 0;
    int row[KG];
    float2 gn[KG][NV];
    const int k = tid / LPR, sub = tid % LPR;
    int r = -1; float wk = 0.f;
    if (any) {
#pragma unroll
      for (int j = 0; j < KG; j++) {
        int q = g * KG + j;
        row[j] = __ldcg(M.perm + tok * K + q);
        const float4* gp = (const float4*)(a.gain + (size_t)__ldcg(M.gid + tok * K + q) * NC + col);
#pragma unroll
        for (int i = 0; i < V / 4; i++) {
          float4 f = __ldg(gp + i);
          gn[j][2 * i] = make_float2(f.x, f.y); gn[j][2 * i + 1] = make_float2(f.z, f.w);
        }
      }
      if (tid < 8 * LPR) {
        r = __ldcg(M.perm + tok * K + k);
        if (r >= 0 && sub == 0) wk = wload(c, ep, tok, k);
      }
    }
    // M_EARLY: the rank that sums this token's routes does so while the expert kernel finishes.
    const bool early = MODE == M_EARLY && !waited;
    if (MODE == M_EARLY && early && any && (tok % W) == c.rank) {
      if (tid < 8 * LPR) {
        float s = 0.f;
        if (r >= 0) {
          char* p = qr + (size_t)r * 256;
          uint4 v[PER];
#pragma unroll
          for (int j = 0; j < PER; j++) v[j] = ldv(p + (sub + j * LPR) * 16);
#pragma unroll
          for (int j = 0; j < PER; j++) {
            v[j] = poll4(p + (sub + j * LPR) * 16, v[j]);
            if (a.dbg) *(uint4*)(a.dbg + ((size_t)tok * 8 + k) * 68 + (sub + j * LPR) * 4) = v[j];
            float* ac = c.acc + tok * 8 + k;
            red_add_sys(ac, __uint_as_float(v[j].x)); red_add_sys(ac, __uint_as_float(v[j].y));
            red_add_sys(ac, __uint_as_float(v[j].z)); red_add_sys(ac, __uint_as_float(v[j].w));
          }
        }
        __syncwarp();
        if (sub == 0) {
          if (r >= 0) { s = __ldcg(c.acc + tok * 8 + k); c.acc[tok * 8 + k] = 0.f; }
          tot[k] = s;
        }
      }
      __syncthreads();
      if (tid < 2) {
        float4 v = *(float4*)&tot[tid * 4];
        mc4(c.mc + totoff(c, ep, tok) + tid * 16, make_uint4(s32(v.x), s32(v.y), s32(v.z), s32(v.w)));
      }
    }
    if (!waited) {
      waited = true;
      pdl_wait();
      pdl_go();
      if (tid == 0 && atom_ar(c.st + ST_ARR) == gridDim.x - 1) { c.st[ST_ARR] = 0; c.st[ST_EP] = ep; }
      int nt = __ldcg(M.n);
      for (int i = blockIdx.x * TT + tid; i < nt; i += gridDim.x * TT) c.tbase[i] += 32;
    }
    if (!any) {
      if (tid < NC / 8) deliver(c, a, ep, tok, tid * 8, make_uint4(0, 0, 0, 0));
      continue;
    }
    u32 yr[KG][NV];
#pragma unroll
    for (int j = 0; j < KG; j++) {
      const u16* yp = c.y + (size_t)max(row[j], 0) * NC + col;
      if constexpr (V == 8) { uint4 t = __ldcg((const uint4*)yp); yr[j][0] = t.x; yr[j][1] = t.y; yr[j][2] = t.z; yr[j][3] = t.w; }
      else { uint2 t = __ldcg((const uint2*)yp); yr[j][0] = t.x; yr[j][1] = t.y; }
    }
    const bool summer = (MODE != M_SHARED && MODE != M_EARLY) || (tok % W) == c.rank;
    const bool summed = early && summer;
    if constexpr (MODE == M_PRE) {
      if (tid >= 32 && tid < 34) {
        char* p = me + totoff(c, ep, tok) + (tid - 32) * 16;
        *(uint4*)&tot[(tid - 32) * 4] = poll4(p, ldv(p));
      }
      __syncthreads();
      if (tid < 8 * LPR) {
        if (r >= 0 && (tok % W) != c.rank) {
#pragma unroll
          for (int j = 0; j < PER; j++) {
            char* p = qr + (size_t)r * 256 + (sub + j * LPR) * 16;
            uint4 v = poll4(p, ldv(p));
            if (a.dbg) *(uint4*)(a.dbg + ((size_t)tok * 8 + k) * 68 + (sub + j * LPR) * 4) = v;
          }
        }
        if (sub == 0) {
          float s = tot[k];
          const float inv_rms = rsqrtf(s / static_cast<float>(H) + a.eps);
          fac[k] = wk * inv_rms;
          if (a.dbg) a.dbg[((size_t)tok * 8 + k) * 68 + 64] = s;
        }
      }
    } else if (tid < 8 * LPR) {
      float s = 0.f;
      if (r >= 0) {
        char* p = qr + (size_t)r * 256;
        uint4 v[PER];
        if (!summed) {
#pragma unroll
        for (int j = 0; j < PER; j++) v[j] = ldv(p + (sub + j * LPR) * 16);
#pragma unroll
        for (int j = 0; j < PER; j++) {
          v[j] = poll4(p + (sub + j * LPR) * 16, v[j]);
          if (a.dbg) *(uint4*)(a.dbg + ((size_t)tok * 8 + k) * 68 + (sub + j * LPR) * 4) = v[j];
          if constexpr (MODE == M_FIXED || MODE == M_REV) *(uint4*)&part[k][(sub + j * LPR) * 4] = v[j];
          else if (summer) {
            float* ac = c.acc + tok * 8 + k;
            red_add_sys(ac, __uint_as_float(v[j].x)); red_add_sys(ac, __uint_as_float(v[j].y));
            red_add_sys(ac, __uint_as_float(v[j].z)); red_add_sys(ac, __uint_as_float(v[j].w));
          }
        }
        }
      }
      __syncwarp();
      if (sub == 0 && r >= 0 && !summed) {
        if constexpr (MODE == M_FIXED) {
#pragma unroll 8
          for (int b = 0; b < 64; b++) s = faddz(s, part[k][b]);
        } else if constexpr (MODE == M_REV) {
          for (int b = 63; b >= 0; b--) s = faddz(s, part[k][b]);
        } else if (summer) {
          s = __ldcg(c.acc + tok * 8 + k);
          c.acc[tok * 8 + k] = 0.f;
        }
      }
      if (sub == 0) {
        if constexpr (MODE == M_SHARED || MODE == M_EARLY) { if (!summed) tot[k] = s; }
        else {
          const float inv_rms = rsqrtf(s / static_cast<float>(H) + a.eps);
          fac[k] = wk * inv_rms;
          if (a.dbg) a.dbg[((size_t)tok * 8 + k) * 68 + 64] = s;
        }
      }
    }
#pragma unroll
    for (int j = 0; j < KG; j++)
#pragma unroll
      for (int i = 0; i < NV; i++) gn[j][i] = un2(pk2(__fmul2_rn(un2(yr[j][i]), gn[j][i])));
    if constexpr (MODE == M_SHARED || MODE == M_EARLY) {
      __syncthreads();
      if (summer && !summed) {
        if (tid < 2) {
          float4 v = *(float4*)&tot[tid * 4];
          mc4(c.mc + totoff(c, ep, tok) + tid * 16, make_uint4(s32(v.x), s32(v.y), s32(v.z), s32(v.w)));
        }
      }
      if (tid >= 32 && tid < 34) {
        char* p = me + totoff(c, ep, tok) + (tid - 32) * 16;
        *(uint4*)&tot[(tid - 32) * 4] = poll4(p, ldv(p));
      }
      __syncthreads();
      if (tid < 8 * LPR && sub == 0) {
        float s = tot[k];
        const float inv_rms = rsqrtf(s / static_cast<float>(H) + a.eps);
        fac[k] = wk * inv_rms;
        if (a.dbg) a.dbg[((size_t)tok * 8 + k) * 68 + 64] = s;
      }
    }
    __syncthreads();
#pragma unroll
    for (int h = 0; h < CG; h++) {
      if (g == h) {
        float2 acc[NV];
#pragma unroll
        for (int i = 0; i < NV; i++) acc[i] = (CG > 1 && h > 0) ? *(float2*)&chain[col + 2 * i] : make_float2(0.f, 0.f);
#pragma unroll
        for (int j = 0; j < KG; j++) {
          if (row[j] >= 0) {
            float f = fac[h * KG + j];
#pragma unroll
            for (int i = 0; i < NV; i++) { acc[i].x = __fmaf_rn(gn[j][i].x, f, acc[i].x); acc[i].y = __fmaf_rn(gn[j][i].y, f, acc[i].y); }
          }
        }
        if (h < CG - 1) {
#pragma unroll
          for (int i = 0; i < NV; i++) *(float2*)&chain[col + 2 * i] = acc[i];
        } else if constexpr (V == 8) {
          deliver(c, a, ep, tok, col, make_uint4(pk2(acc[0]), pk2(acc[1]), pk2(acc[2]), pk2(acc[3])));
        } else {
          *(uint2*)&obuf[col / 2] = make_uint2(pk2(acc[0]), pk2(acc[1]));
        }
      }
      if (h < CG - 1) __syncthreads();
    }
    if constexpr (V != 8) {
      __syncthreads();
      if (tid < NC / 8) deliver(c, a, ep, tok, tid * 8, *(uint4*)&obuf[tid * 4]);
    }
    if (tok + gridDim.x < T) __syncthreads();
  }
  if (a.fuse) drain<TT>(c, a, ep, blockIdx.x, gridDim.x);
}

__global__ void __launch_bounds__(256) recv_k(const __grid_constant__ P a) {
  const Ctx& c = *a.cx;
  pdl_wait(); pdl_go();
  drain<256>(c, a, ldi(c.st + ST_EP), blockIdx.x, gridDim.x);
}

using View = tvm::ffi::TensorView;

template <int V, int CG>
static void launch_comb(const P& p, int mode, int ncta, DLDevice d) {
  using namespace host;
  int T = p.R * W, n = ncta > 0 && ncta < T ? ncta : T;
  constexpr int TT = (NC / V) * CG;
  switch (mode) {
    case M_FIXED: LaunchKernel(n, TT, d).enable_pdl(true)(comb_k<V, CG, M_FIXED>, p); break;
    case M_SHARED: LaunchKernel(n, TT, d).enable_pdl(true)(comb_k<V, CG, M_SHARED>, p); break;
    case M_LOCAL: LaunchKernel(n, TT, d).enable_pdl(true)(comb_k<V, CG, M_LOCAL>, p); break;
    case M_PRE: LaunchKernel(p.R, 128, d).enable_pdl(true)(sum_k, p); LaunchKernel(n, TT, d).enable_pdl(true)(comb_k<V, CG, M_PRE>, p); break;
    case M_EARLY: LaunchKernel(n, TT, d).enable_pdl(true)(comb_k<V, CG, M_EARLY>, p); break;
    case M_REV: LaunchKernel(n, TT, d).enable_pdl(true)(comb_k<V, CG, M_REV>, p); break;
    default: RuntimeCheck(false, "xsx: bad sum mode");
  }
}

struct Chain {
  static void front(const View cx, const View x, const View sf, const View ids, const View wts, int64_t rows,
                    int64_t cap, int64_t shift, int64_t nsend) {
    using namespace host;
    auto dev = SymbolicDevice{};
    dev.set_options<kDLGPU>();
    auto m = SymbolicSize{"rows"};
    TensorMatcher({m, 8192}).with_dtype<int8_t, fp8_e4m3_t>().with_device(dev).verify(x);
    TensorMatcher({m, 64}).with_strides({-1, 1}).with_dtype<int32_t>().with_device(dev).verify(sf);
    TensorMatcher({m, 8}).with_dtype<int64_t>().with_device(dev).verify(ids);
    TensorMatcher({m, 8}).with_dtype<float>().with_device(dev).verify(wts);
    RuntimeCheck(cx.numel() * 8 >= int64_t(sizeof(Ctx)), "xsx: bad context");
    P p{};
    p.R = int(rows);
    const int tot = p.R * W;
    RuntimeCheck(p.R >= 1 && p.R <= m.unwrap() && tot <= cap && tot <= 640, "xsx front: rows out of range");
    RuntimeCheck(shift >= 3 && shift <= 5 && nsend >= 1, "xsx front: bad tile");
    p.cx = static_cast<const Ctx*>(cx.data_ptr());
    p.x = static_cast<const char*>(x.data_ptr());
    p.sf = static_cast<const char*>(sf.data_ptr());
    p.sf_stride = sf.stride(0) * 4;
    RuntimeCheck(p.sf_stride % 16 == 0, "xsx front: scale stride");
    p.ids = static_cast<const long long*>(ids.data_ptr());
    p.w = static_cast<const float*>(wts.data_ptr());
    p.shift = int(shift);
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

  // shape: V*10 + CG
  static void comb(const View cx, const View gain, const View out, const tvm::ffi::Optional<View> dbg, int64_t rows,
                   double eps, int64_t mode, int64_t dlv, int64_t shape, int64_t ncta, int64_t fuse) {
    using namespace host;
    auto dev = SymbolicDevice{};
    dev.set_options<kDLGPU>();
    auto m = SymbolicSize{"rows"};
    TensorMatcher({m, 8192}).with_dtype<bf16_t>().with_device(dev).ensure_alignment(16).verify(out);
    TensorMatcher({256, NC}).with_dtype<float>().with_device(dev).ensure_alignment(16).verify(gain);
    RuntimeCheck(m.unwrap() == (dlv == D_OWNER ? rows : rows * 8), "xsx comb: bad output rows");
    P p{};
    p.R = int(rows);
    p.cx = static_cast<const Ctx*>(cx.data_ptr());
    p.gain = static_cast<const float*>(gain.data_ptr());
    p.out = static_cast<u16*>(out.data_ptr());
    if (dbg.has_value()) p.dbg = static_cast<float*>(dbg.value().data_ptr());
    p.eps = float(eps);
    p.dlv = int(dlv);
    p.fuse = int(fuse);
    DLDevice d = dev.unwrap();
    if (shape == 41) launch_comb<4, 1>(p, mode, ncta, d);
    else if (shape == 42) launch_comb<4, 2>(p, mode, ncta, d);
    else if (shape == 82) launch_comb<8, 2>(p, mode, ncta, d);
    else if (shape == 84) launch_comb<8, 4>(p, mode, ncta, d);
    else if constexpr (NC >= 512) launch_comb<8, 1>(p, mode, ncta, d);
    else RuntimeCheck(false, "xsx comb: bad shape");
    if (!fuse) {
      int n = int(m.unwrap()) * 4;
      LaunchKernel(n < 256 ? n : 256, 256, d).enable_pdl(true)(recv_k, p);
    }
  }
};

}  // namespace sglang::ergo_xsx8
