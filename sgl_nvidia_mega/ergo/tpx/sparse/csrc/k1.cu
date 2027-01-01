// K/1 sparse W2 chain kernels and C entry points.
#include "front.cuh"
#include "w2.cuh"
#include <cuda_bf16.h>

namespace k1 {
constexpr u32 SENT32 = 0xFFFFFFFFu, SENT16 = 0x80008000u;

struct Ctx {
  u8* xbox; long long xstride;  // [3][xstride] gathered intermediate, [slot][8][KC] bytes
  u8* speer[TP];                // per rank [3][TP src][cap][NOUT] bf16 shared partials
  u8* qbox; u8* qmc;            // [3][cap][TP src][12] f32 partial sums of squares
  u8* omc;                      // boundary out mailbox (multicast) [3][TP][ocap][H] bf16
  u32* stage;                   // boundary stage state {next, active}
  int rank, cap, ocap, pad;
};
struct FArgs { const int* nsl; const int* lim; FOut o; };
struct CArgs { float* y; const int* perm; const int* ids; const float* w; const float* gain; const float* sw; float eps, eeps; int m, raw; };

DEV void front_one(const Ctx& c, const FArgs& a, int slot) {
  FSmem& S = *(FSmem*)k1smem;
  u32* D = (u32*)(c.xbox + (size_t)ldvol(c.stage) * c.xstride + (size_t)slot * 8 * KC);
  const int nt = __ldcg(a.lim + slot) - slot * 8;
  if (nt <= 2) front_slot<2>(S, D, slot, nt, a.o);
  else if (nt <= 4) front_slot<4>(S, D, slot, nt, a.o);
  else front_slot<8>(S, D, slot, nt, a.o);
}
__global__ void __launch_bounds__(FNT) front_k(const __grid_constant__ Ctx c, const __grid_constant__ FArgs a) {
  if (c.pad) pdl_go();  // let the W2 kernel set up while this one runs
  if ((int)blockIdx.x < __ldcg(a.nsl)) front_one(c, a, blockIdx.x);
}
// Same work on a capped grid.
__global__ void __launch_bounds__(FNT) front_loop_k(const __grid_constant__ Ctx c, const __grid_constant__ FArgs a) {
  const int ns = __ldcg(a.nsl);
  for (int slot = blockIdx.x; slot < ns; slot += gridDim.x) { front_one(c, a, slot); __syncthreads(); }
}

DEV float lo(u32 w) { return __uint_as_float(w << 16); }
DEV float hi(u32 w) { return __uint_as_float(w & 0xFFFF0000u); }
DEV u32 pk(float a, float b) { u32 r; asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(b), "f"(a)); return r; }
DEV bool d16(u32 w) { return (w & 0xFFFF) == 0x8000 || (w >> 16) == 0x8000; }
DEV bool d16(uint4 v) { return d16(v.x) | d16(v.y) | d16(v.z) | d16(v.w); }
DEV bool d32(uint4 v) { return (v.x == SENT32) | (v.y == SENT32) | (v.z == SENT32) | (v.w == SENT32); }
DEV u32 s16(u32 w) { if ((w & 0xFFFF) == 0x8000) w &= 0xFFFF0000u; if ((w >> 16) == 0x8000) w &= 0xFFFFu; return w; }
DEV uint4 s16(uint4 v) { return make_uint4(s16(v.x), s16(v.y), s16(v.z), s16(v.w)); }
DEV uint4 fill4(u32 s) { return make_uint4(s, s, s, s); }
DEV float div_full(float a, float b) { float y; asm("div.full.f32 %0, %1, %2;" : "=f"(y) : "f"(a), "f"(b)); return y; }
DEV float sqrt_ap(float x) { float y; asm("sqrt.approx.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
DEV float rsqrt_ap(float x) { float y; asm("rsqrt.approx.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
DEV float wsum(float v) {
#pragma unroll
  for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}
DEV void unp8(uint4 t, float* o) {
  o[0] = lo(t.x); o[1] = hi(t.x); o[2] = lo(t.y); o[3] = hi(t.y);
  o[4] = lo(t.z); o[5] = hi(t.z); o[6] = lo(t.w); o[7] = hi(t.w);
}
DEV uint4 pk8(const float* f) { return make_uint4(pk(f[0], f[1]), pk(f[2], f[3]), pk(f[4], f[5]), pk(f[6], f[7])); }
DEV void ldw8(const float* p, float* o) {
  float4 a = __ldg((const float4*)p), b = __ldg((const float4*)p + 1);
  o[0] = a.x; o[1] = a.y; o[2] = a.z; o[3] = a.w; o[4] = b.x; o[5] = b.y; o[6] = b.z; o[7] = b.w;
}

DEV size_t soff(const Ctx& c, int st, int src, int tok) { return (((size_t)st * TP + src) * c.cap + tok) * (NOUT * 2); }
DEV size_t qoff(const Ctx& c, int st, int tok, int src) { return (((size_t)st * c.cap + tok) * TP + src) * 48; }
DEV size_t ooff(const Ctx& c, int st, int r, int tok, int col) { return (((size_t)st * TP + r) * c.ocap + tok) * (H * 2) + col * 2; }

// Send this rank's shared partial to the channel owners. grid (TP, m).
__global__ void __launch_bounds__(128) ssend_k(const __grid_constant__ Ctx c, const u16* sh) {
  const int r = blockIdx.x, tok = blockIdx.y, i = threadIdx.x;
  const int st = ldvol(c.stage);
  if (r == 0 && tok == 0 && i == 0) c.stage[1] = st;
  st4(c.speer[r] + soff(c, st, c.rank, tok) + i * 16, s16(*(const uint4*)(sh + (size_t)tok * H + r * NOUT + i * 8)));
}

DEV void red_shared(const Ctx& c, int st, int tok, int col, float* sh) {
  uint4 q[TP];
  u8* me = c.speer[c.rank];
#pragma unroll
  for (int r = 0; r < TP; r++) q[r] = ldv(me + soff(c, st, r, tok) + col * 2);
  Spin sp;
  while (true) {
    bool d = false;
#pragma unroll
    for (int r = 0; r < TP; r++) d |= d16(q[r]);
    if (!d) break;
    sp.tick();
#pragma unroll
    for (int r = 0; r < TP; r++) q[r] = ldv(me + soff(c, st, r, tok) + col * 2);
  }
#pragma unroll
  for (int i = 0; i < 8; i++) sh[i] = 0;
#pragma unroll
  for (int r = 0; r < TP; r++) {
    float u[8]; unp8(q[r], u);
#pragma unroll
    for (int i = 0; i < 8; i++) sh[i] = __fadd_rn(sh[i], u[i]);
    st4(me + soff(c, st, r, tok) + col * 2, fill4(SENT16));
  }
  unp8(pk8(sh), sh);
}
DEV void load_y(float* p, float* y) {
  float4 u = __ldcg((float4*)p), v = __ldcg((float4*)p + 1);
  unp8(make_uint4(pk(u.x, u.y), pk(u.z, u.w), pk(v.x, v.y), pk(v.z, v.w)), y);
}
DEV float sq8(const float* y) {
  float s = 0;
#pragma unroll
  for (int i = 0; i < 8; i++) s = __fmaf_rn(y[i], y[i], s);
  return wsum(s);
}

// ---- two-kernel form (no co-residency requirement) ----
// ssq_k: one CTA per token, each group of 128 threads handles 3 of the 9 parts.
// The reduced shared row is left in this rank's own inbox slot.
constexpr int SG = 3;
__global__ void __launch_bounds__(128 * SG) ssq_k(const __grid_constant__ Ctx c, const __grid_constant__ CArgs a) {
  __shared__ float red[9][4];
  const int tok = blockIdx.x, tid = threadIdx.x, g = tid >> 7, t = tid & 127, lane = tid & 31, col = t * 8;
  const int st = ldvol(c.stage);
  for (int k = g; k < 9; k += SG) {
    float y[8];
    if (k < 8) {
      const int row = __ldcg(a.perm + tok * 8 + k), e = __ldcg(a.ids + tok * 8 + k);
      if (row < 0 || e < 0) { if (lane == 0) red[k][t >> 5] = 0.f; continue; }
      load_y(a.y + (size_t)row * NOUT + col, y);
    } else {
      red_shared(c, st, tok, col, y);
      st4(c.speer[c.rank] + soff(c, st, c.rank, tok) + col * 2, pk8(y));
    }
    const float s = sq8(y);
    if (lane == 0) red[k][t >> 5] = s;
  }
  __syncthreads();
  if (tid < 3) {
    float v[4];
#pragma unroll
    for (int i = 0; i < 4; i++) { int k = tid * 4 + i; v[i] = k < 9 ? (red[k][0] + red[k][1]) + (red[k][2] + red[k][3]) : 0.f; }
    stmc(c.qmc + qoff(c, st, tok, c.rank) + tid * 16, make_uint4(__float_as_uint(v[0]), __float_as_uint(v[1]), __float_as_uint(v[2]), __float_as_uint(v[3])));
  }
}

// One warp: gather the 8 partial sums and turn them into per-route factors and the shared rms.
DEV void factors(const Ctx& c, const CArgs& a, int st, int tok, int lane, float (*part)[12], float* fac) {
  const int r = lane / 3, f = lane % 3;
  if (lane < 24) {
    u8* p = c.qbox + qoff(c, st, tok, r) + f * 16;
    uint4 v = ldv(p);
    if (d32(v)) { Spin sp; do { sp.tick(); v = ldv(p); } while (d32(v)); }
    st4(p, fill4(SENT32));
    *(uint4*)&part[r][f * 4] = v;
  }
  __syncwarp();
  if (lane < 9) {
    float s = 0;
#pragma unroll
    for (int r2 = 0; r2 < TP; r2++) s = __fadd_rn(s, part[r2][lane]);
    if (lane < 8 && (__ldcg(a.perm + tok * 8 + lane) < 0 || __ldcg(a.ids + tok * 8 + lane) < 0)) fac[lane] = 0.f;
    else if (lane < 8) fac[lane] = __fmul_rn(__ldcg(a.w + tok * 8 + lane), rsqrt_ap(__fadd_rn(__fmul_rn(s, 1.f / H), a.eeps)));
    else fac[8] = sqrt_ap(__fadd_rn(div_full(s, (float)H), a.eps));
  }
}

// CG groups of 128 threads per token. FUSED: also compute and publish the partial sums (needs all m CTAs resident).
template <int CG, bool FUSED>
__global__ void __launch_bounds__(128 * CG) comb_k(const __grid_constant__ Ctx c, const __grid_constant__ CArgs a) {
  constexpr int KG = 8 / CG;
  __shared__ float red[9][4];
  __shared__ float fac[12];
  __shared__ __align__(16) float part[TP][12];
  __shared__ __align__(16) float hand[CG][NOUT];
  const int tok = blockIdx.x, tid = threadIdx.x, g = tid >> 7, t = tid & 127, lane = tid & 31, wq = t >> 5;
  const int col = t * 8, gcol = c.rank * NOUT + col;
  const int st = ldvol(c.stage);
  int row[KG], e[KG];
  float y[KG][8], gn[KG][8];
#pragma unroll
  for (int j = 0; j < KG; j++) {
    row[j] = __ldcg(a.perm + tok * 8 + g * KG + j); e[j] = __ldcg(a.ids + tok * 8 + g * KG + j);
    if (e[j] < 0) row[j] = -1;
  }
#pragma unroll
  for (int j = 0; j < KG; j++) {
    if (row[j] >= 0) {
      float* p = a.y + (size_t)row[j] * NOUT + col;
      load_y(p, y[j]);
      ((float4*)p)[0] = make_float4(0, 0, 0, 0); ((float4*)p)[1] = make_float4(0, 0, 0, 0);
      ldw8(a.gain + (size_t)e[j] * H + gcol, gn[j]);
    } else {
#pragma unroll
      for (int i = 0; i < 8; i++) { y[j][i] = 0.f; gn[j][i] = 0.f; }
    }
    if (FUSED) { const float s = sq8(y[j]); if (lane == 0) red[g * KG + j][wq] = s; }
  }
  float sh[8];
  if (g == 0) {
    if (FUSED) {
      red_shared(c, st, tok, col, sh);
      const float s = sq8(sh);
      if (lane == 0) red[8][wq] = s;
    } else {
      u8* p = c.speer[c.rank] + soff(c, st, c.rank, tok) + col * 2;
      unp8(ldv(p), sh); st4(p, fill4(SENT16));
    }
  }
  if (FUSED) {
    __syncthreads();
    if (tid < 3) {
      float v[4];
#pragma unroll
      for (int i = 0; i < 4; i++) { int k = tid * 4 + i; v[i] = k < 9 ? (red[k][0] + red[k][1]) + (red[k][2] + red[k][3]) : 0.f; }
      stmc(c.qmc + qoff(c, st, tok, c.rank) + tid * 16, make_uint4(__float_as_uint(v[0]), __float_as_uint(v[1]), __float_as_uint(v[2]), __float_as_uint(v[3])));
    }
  }
  if (tid < 32) factors(c, a, st, tok, lane, part, fac);
  __syncthreads();
  float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
  for (int j = 0; j < KG; j++) {
    const float f = fac[g * KG + j];
#pragma unroll
    for (int i = 0; i < 8; i += 2) {
      u32 gg = pk(__fmul_rn(y[j][i], gn[j][i]), __fmul_rn(y[j][i + 1], gn[j][i + 1]));
      acc[i] = __fmaf_rn(lo(gg), f, acc[i]); acc[i + 1] = __fmaf_rn(hi(gg), f, acc[i + 1]);
    }
  }
  if (CG > 1) {
    if (g > 0) { *(float4*)&hand[g][col] = make_float4(acc[0], acc[1], acc[2], acc[3]); *(float4*)&hand[g][col + 4] = make_float4(acc[4], acc[5], acc[6], acc[7]); }
    __syncthreads();
    if (g == 0) for (int h = 1; h < CG; h++)
#pragma unroll
      for (int i = 0; i < 8; i++) acc[i] = __fadd_rn(acc[i], hand[h][col + i]);
  }
  if (g == 0) {
    const uint4 ro = pk8(acc);
    u8* o = c.omc + ooff(c, st, tok % TP, tok, gcol);
    if (a.raw) { stmc(o, s16(ro)); stmc(c.omc + ooff(c, st, (tok + 1) % TP, tok, gcol), s16(pk8(sh))); return; }
    float sw[8], rr[8], out[8];
    ldw8(a.sw + gcol, sw); unp8(ro, rr);
    const float rms = fac[8];
#pragma unroll
    for (int i = 0; i < 8; i += 2) {
      u32 s2 = pk(__fmul_rn(div_full(sh[i], rms), sw[i]), __fmul_rn(div_full(sh[i + 1], rms), sw[i + 1]));
      out[i] = __fadd_rn(rr[i], lo(s2)); out[i + 1] = __fadd_rn(rr[i + 1], hi(s2));
    }
    stmc(o, s16(pk8(out)));
  }
}

// ---- v2 single-kernel combine (same arithmetic as comb_k<4, true>) ----
// Four groups of 128 threads take two routes each and a fifth takes the shared term. The two sides exchange
// their sums of squares independently. Metadata, gains and the shared partials are read before the PDL wait:
// the kernel launched just before this one must have completed its own PDL wait, or have been launched without
// PDL, before it releases this one. ssend must be ordered before this kernel. All m CTAs must be co-resident.
DEV u32 s32(float f) { u32 w = __float_as_uint(f); return w == SENT32 ? 0x7FFFFFFFu : w; }
DEV float f32(u32 w) { return __uint_as_float(w); }
DEV uint4 poll4(const void* p) { uint4 v = ldv(p); if (d32(v)) { Spin s; do { s.tick(); v = ldv(p); } while (d32(v)); } return v; }
DEV void rbar() { asm volatile("bar.sync 1, 512;" ::: "memory"); }
DEV void sbar() { asm volatile("bar.sync 2, 128;" ::: "memory"); }
DEV float sum4(const float* r) { return (r[0] + r[1]) + (r[2] + r[3]); }
DEV float sqv(const float* y) { float s = 0;
#pragma unroll
  for (int i = 0; i < 8; i++) s = __fmaf_rn(y[i], y[i], s); return s; }


__global__ void __launch_bounds__(640) comb2_k(const __grid_constant__ Ctx c, const __grid_constant__ CArgs a) {
  __shared__ float red[9][4];
  __shared__ float fac[8];
  __shared__ float rmsv;
  __shared__ __align__(16) float part[TP][8];
  __shared__ __align__(16) float hand[3][NOUT];
  __shared__ __align__(16) uint4 shs[NOUT / 8];
  const int tok = blockIdx.x, tid = threadIdx.x, g = tid >> 7, t = tid & 127, lane = tid & 31, wq = t >> 5;
  const int col = t * 8, gcol = c.rank * NOUT + col;
  const int st = ldvol(c.stage);
  if (g == 4) {
    float sw[8], sh[8];
    ldw8(a.sw + gcol, sw);
    red_shared(c, st, tok, col, sh);
    const float s = wsum(sqv(sh));
    if (lane == 0) red[8][wq] = s;
    sbar();
    if (t == 0) stmc(c.qmc + qoff(c, st, tok, c.rank) + 32, make_uint4(s32(sum4(red[8])), 0, 0, 0));
    if (t < 32) {
      float v = 0.f;
      if (lane < 8) {
        u8* p = c.qbox + qoff(c, st, tok, lane) + 32;
        v = f32(poll4(p).x); st4(p, fill4(SENT32));
      }
      float tot = 0.f;
#pragma unroll
      for (int r = 0; r < TP; r++) tot = __fadd_rn(tot, __shfl_sync(~0u, v, r));
      if (lane == 0) rmsv = sqrt_ap(__fadd_rn(div_full(tot, (float)H), a.eps));
    }
    sbar();
    if (!a.raw) {
      const float rms = rmsv;
#pragma unroll
      for (int i = 0; i < 8; i++) sh[i] = __fmul_rn(div_full(sh[i], rms), sw[i]);
    }
    shs[t] = pk8(sh);
    pdl_wait();
    pdl_go();
    __syncthreads();
    return;
  }
  int row[2], e[2];
#pragma unroll
  for (int j = 0; j < 2; j++) {
    row[j] = __ldcg(a.perm + tok * 8 + g * 2 + j); e[j] = __ldcg(a.ids + tok * 8 + g * 2 + j);
    if (e[j] < 0) row[j] = -1;
    if (row[j] < 0) e[j] = 0;
  }
  const int ft = tid - 480;  // last route warp computes the factors
  int frow = -1; float fw = 0.f;
  if (ft >= 0 && ft < 8) {
    frow = __ldcg(a.perm + tok * 8 + ft); fw = __ldcg(a.w + tok * 8 + ft);
    if (__ldcg(a.ids + tok * 8 + ft) < 0) frow = -1;
  }
  float gn[2][8];
#pragma unroll
  for (int j = 0; j < 2; j++) ldw8(a.gain + (size_t)e[j] * H + gcol, gn[j]);
  pdl_wait();
  pdl_go();
  float y[2][8];
#pragma unroll
  for (int j = 0; j < 2; j++) {
    if (row[j] >= 0) {
      const float4* p = (const float4*)(a.y + (size_t)row[j] * NOUT + col);
      float4 u = __ldcg(p), v = __ldcg(p + 1);
      y[j][0] = u.x; y[j][1] = u.y; y[j][2] = u.z; y[j][3] = u.w; y[j][4] = v.x; y[j][5] = v.y; y[j][6] = v.z; y[j][7] = v.w;
    } else {
#pragma unroll
      for (int i = 0; i < 8; i++) y[j][i] = 0.f;
    }
  }
#pragma unroll
  for (int j = 0; j < 2; j++) {
    unp8(pk8(y[j]), y[j]);
    const float s = wsum(sqv(y[j]));
    if (lane == 0) red[g * 2 + j][wq] = s;
  }
  rbar();
  if (tid < 2) {
    u32 v[4];
#pragma unroll
    for (int i = 0; i < 4; i++) v[i] = s32(sum4(red[tid * 4 + i]));
    stmc(c.qmc + qoff(c, st, tok, c.rank) + tid * 16, make_uint4(v[0], v[1], v[2], v[3]));
  }
  if (ft >= 0) {
    if (ft < 16) {
      u8* p = c.qbox + qoff(c, st, tok, ft >> 1) + (ft & 1) * 16;
      *(uint4*)&part[ft >> 1][(ft & 1) * 4] = poll4(p);
      st4(p, fill4(SENT32));
    }
    __syncwarp();
    if (ft < 8) {
      float s = 0.f;
#pragma unroll
      for (int r = 0; r < TP; r++) s = __fadd_rn(s, part[r][ft]);
      fac[ft] = frow >= 0 ? __fmul_rn(fw, rsqrt_ap(__fadd_rn(__fmul_rn(s, 1.f / H), a.eeps))) : 0.f;
    }
  }
#pragma unroll
  for (int j = 0; j < 2; j++) {
#pragma unroll
    for (int i = 0; i < 8; i++) y[j][i] = __fmul_rn(y[j][i], gn[j][i]);
    unp8(pk8(y[j]), y[j]);
  }
  rbar();
  float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
  for (int j = 0; j < 2; j++) {
    const float f = fac[g * 2 + j];
#pragma unroll
    for (int i = 0; i < 8; i++) acc[i] = __fmaf_rn(y[j][i], f, acc[i]);
  }
  if (g > 0) { *(float4*)&hand[g - 1][col] = make_float4(acc[0], acc[1], acc[2], acc[3]); *(float4*)&hand[g - 1][col + 4] = make_float4(acc[4], acc[5], acc[6], acc[7]); }
  __syncthreads();
  if (g == 0) {
#pragma unroll
    for (int h = 0; h < 3; h++)
#pragma unroll
      for (int i = 0; i < 8; i++) acc[i] = __fadd_rn(acc[i], hand[h][col + i]);
    uint4 ro = pk8(acc);
    const uint4 sh = shs[t];
    u8* o = c.omc + ooff(c, st, tok % TP, tok, gcol);
    if (a.raw) { stmc(o, s16(ro)); stmc(c.omc + ooff(c, st, (tok + 1) % TP, tok, gcol), s16(sh)); }
    else {
      float rr[8], ss[8]; unp8(ro, rr); unp8(sh, ss);
#pragma unroll
      for (int i = 0; i < 8; i++) rr[i] = __fadd_rn(rr[i], ss[i]);
      stmc(o, s16(pk8(rr)));
    }
  }
#pragma unroll
  for (int j = 0; j < 2; j++) if (row[j] >= 0) {
    float4* p = (float4*)(a.y + (size_t)row[j] * NOUT + col);
    p[0] = make_float4(0, 0, 0, 0); p[1] = make_float4(0, 0, 0, 0);
  }
}
}  // namespace k1

using namespace k1;
template <typename... P, typename... A>
static int launch(void (*k)(P...), int grid, int nt, int smem, void* st, A... args) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(grid); cfg.blockDim = dim3(nt); cfg.stream = (cudaStream_t)st; cfg.dynamicSmemBytes = smem;
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization; at[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = at; cfg.numAttrs = 1;
  return (int)cudaLaunchKernelEx(&cfg, k, args...);
}
extern "C" {
int k1_info(int i) {
  const int v[] = {sizeof(Ctx), sizeof(FArgs), sizeof(CArgs), sizeof(W2Args), CAPK, MAXS};
  return v[i];
}
int k1_init() {
  int r = cudaFuncSetAttribute(front_k, cudaFuncAttributeMaxDynamicSharedMemorySize, sizeof(FSmem));
  if (!r) r = cudaFuncSetAttribute(front_loop_k, cudaFuncAttributeMaxDynamicSharedMemorySize, sizeof(FSmem));
  if (!r) r = cudaFuncSetAttribute(w2_k<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, W2SMEM);
  return r ? r : (int)cudaFuncSetAttribute(w2_k<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, W2SMEM);
}
// maxslots >= *nsl launches one CTA per slot; a negative value caps the grid at -maxslots CTAs.
int k1_front(const Ctx* c, const FArgs* a, int maxslots, void* st) {
  if (maxslots < 0) front_loop_k<<<-maxslots, FNT, sizeof(FSmem), (cudaStream_t)st>>>(*c, *a);
  else front_k<<<maxslots, FNT, sizeof(FSmem), (cudaStream_t)st>>>(*c, *a);
  return cudaGetLastError();
}
int k1_w2(const W2Args* a, int grid, void* st) {
  if ((MAXI - 2) * grid <= NTILE * MAXS) return (int)cudaErrorInvalidValue;
  w2_k<false><<<grid, NTHR, W2SMEM, (cudaStream_t)st>>>(*a); return cudaGetLastError(); }
// Same, chained with PDL to the front kernel before it and k2_comb after it.
int k2_w2(const W2Args* a, int grid, void* st) {
  if ((MAXI - 2) * grid <= NTILE * MAXS) return (int)cudaErrorInvalidValue;
  return launch(w2_k<true>, grid, NTHR, W2SMEM, st, *a); }
int k1_ssend(const Ctx* c, const void* sh, int m, void* st) { ssend_k<<<dim3(TP, m), 128, 0, (cudaStream_t)st>>>(*c, (const u16*)sh); return cudaGetLastError(); }
// mode 0: fused single kernel, requires all m CTAs resident at once; mode 1: two kernels, any m.
int k1_comb(const Ctx* c, const CArgs* a, int mode, void* s) {
  cudaStream_t st = (cudaStream_t)s;
  if (mode == 0) comb_k<4, true><<<a->m, 512, 0, st>>>(*c, *a);
  else { ssq_k<<<a->m, 128 * SG, 0, st>>>(*c, *a); comb_k<4, false><<<a->m, 512, 0, st>>>(*c, *a); }
  return cudaGetLastError();
}
// v2 combine for mode 0 and at most 128 rows; otherwise k1_comb.
int k2_comb(const Ctx* c, const CArgs* a, int mode, void* s) {
  if (mode == 0 && a->m <= 128) return launch(comb2_k, a->m, 640, 0, s, *c, *a);
  return k1_comb(c, a, mode, s);
}
}
