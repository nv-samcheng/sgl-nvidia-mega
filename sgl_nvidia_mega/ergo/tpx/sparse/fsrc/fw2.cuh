// Direct-consumption sparse W2 (g47). Reads the 8 per-rank fragments of each slot straight from the mailbox.
// Main loop derived from g02 w2.cuh / g25 sw10. N=16 with MN-major B, so a record is one B row.
#pragma once
#include "fbase.cuh"
#include "ffmt.cuh"
#include <cuda_fp16.h>

#ifdef FPROF
#define TS(i) if (threadIdx.x == 0) A.prof[blockIdx.x * 16 + (i)] = clock64();
#else
#define TS(i)
#endif
namespace fk {
constexpr int KC = 4096, NOUT = 1024, KS = 96;
constexpr int MT = 4, LW = 24, ST = 2, NACC = 2, NCOL = 16, PERK = KS / 32;
constexpr int ROWS = 128 * MT, NTILE = NOUT / ROWS, CB = ROWS / 2;
constexpr int AB = MT * KS * 128;
constexpr int ACCW = MT * NCOL, TCOLS = 256;
#ifndef FK_MAXI
#define FK_MAXI 32
#endif
#ifndef FK_RD
#define FK_RD 4
#endif
constexpr int MAXI = FK_MAXI, RD = FK_RD, NH = 3;  // RD: depth of the resolved-record ring
static_assert(PERK == NH, "one resolver warp per 32-step");
constexpr int MW = 1, E0 = 4, L0 = 8, NTHR = 32 * (L0 + LW);
constexpr int O_BAR = ST * AB, O_SF = O_BAR + 1024, O_IT = O_SF + 2048, O_WS = O_IT + MAXI * 32, O_FB = O_WS + 512;
constexpr int O_SEG = O_FB + FMAXS * 4;
constexpr int O_LB = O_SEG + MAXI * 33 * 16;
constexpr int O_RIX = O_LB + MAXI * 16;
constexpr int O_RB = (O_RIX + RD * KS * 2 + 1023) & ~1023;
constexpr int O_PART = 65536;  // scratch inside the A stages
constexpr int SMEMB = O_RB + RD * KS * 16 + 1024;
static_assert(FMAXS * 64 <= O_PART && O_PART + FMAXS * 16 <= ST * AB, "scratch");

// wv: stages of the whole slot; atomic when nst < wv or fold has bit 4 (the slot has raw fragments).
struct __align__(16) Item { int tb, l0, nst, slot, ntok, k0, wv, fold; };
// Where the previous call's buffer is re-armed when not done by FC1.
enum { FW_PDL = 1, FW_CLR_EPI = 2, FW_CLR_TAIL = 4, FW_CLR_RES = 8, FW_GO = 16 };
struct FArgs2 {
  const u8* W; const u8* S; const float* rs;   // rs: weight scale
  u8* box; long long sstride; int* ring;  // ring state, or null: buffer 0, no rotation
  const int* nsl; const int* eid; const int* lim; float* y;
  long long* prof;
  float cscale; int shift; int flags; int nsmax;
};

DEV u32 sa(const void* p) { return (u32)__cvta_generic_to_shared(p); }
DEV void binit(u32 b, u32 c) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(b), "r"(c) : "memory"); }
DEV void barr(u32 b) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(b) : "memory"); }
DEV void bwait(u32 b, u32 ph) { asm volatile("{.reg .pred p; W%=: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1; @!p bra W%=;}" ::"r"(b), "r"(ph) : "memory"); }
DEV void commit(u32 b) { asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];" ::"r"(b) : "memory"); }
DEV void mma(u32 d, u64 a, u64 b, u32 id, u32 sfa, u32 sfb, u32 acc) {
  asm volatile("{.reg .pred p; setp.ne.b32 p, %6, 0; tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale [%0], %1, %2, %3, [%4], [%5], p;}"
               ::"r"(d), "l"(a), "l"(b), "r"(id), "r"(sfa), "r"(sfb), "r"(acc) : "memory");
}
DEV bool elect() { u32 e; asm volatile("{.reg .pred p; elect.sync _|p, 0xffffffff; selp.u32 %0, 1, 0, p;}" : "=r"(e)); return e != 0; }
__host__ __device__ constexpr u64 desc(u32 lbo, u32 sbo, u32 code) { return ((u64)(lbo >> 4) << 16) | ((u64)(sbo >> 4) << 32) | (1ull << 46) | ((u64)code << 61); }
DEV void sts128(u32 a, u32 x) { asm volatile("st.shared.v4.u32 [%0], {%1,%1,%1,%1};" ::"r"(a), "r"(x) : "memory"); }
DEV void tld8(u32 t, float* v) {
  asm volatile("tcgen05.ld.sync.aligned.32x32b.x8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
               : "=f"(v[0]), "=f"(v[1]), "=f"(v[2]), "=f"(v[3]), "=f"(v[4]), "=f"(v[5]), "=f"(v[6]), "=f"(v[7]) : "r"(t));
}
DEV void qm2(u32& o0, u32& o1, u32 w, u32 s0, u32 s1) {
  asm("{.reg .b16 h0,h1; mov.b32 {h0,h1},%2; mul.rn.satfinite.e4m3x4.e2m1x4.e4m3x4 %0,h0,%3; mul.rn.satfinite.e4m3x4.e2m1x4.e4m3x4 %1,h1,%4;}"
      : "=&r"(o0), "=&r"(o1) : "r"(w), "r"(s0), "r"(s1));
}
DEV void sts(u32 a, uint4 v) { asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};" ::"r"(a), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory"); }
DEV uint4 ldg(const void* p) { uint4 v; asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p)); return v; }
DEV int4 lds4(u32 a) { int4 v; asm volatile("ld.shared.v4.s32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a)); return v; }
DEV u32 lds1(u32 a) { u32 v; asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(a)); return v; }
DEV Item ldi(u32 p, int i) { int4 a = lds4(p + 32 * i), b = lds4(p + 32 * i + 16); return Item{a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w}; }
extern __shared__ __align__(1024) u8 fksmem[];

DEV float2 f8x2(u32 two) {
  u32 h; asm("{.reg .b16 t; cvt.u16.u32 t, %1; cvt.rn.f16x2.e4m3x2 %0, t;}" : "=r"(h) : "r"(two));
  return __half22float2(*(__half2*)&h);
}
DEV float p2(int e) { return e >= -126 ? __uint_as_float((u32)(e + 127) << 23) : __uint_as_float(1u << max(e + 149, 0)); }

DEV bool rmiss(uint4 r) {
  return ((((r.x & 0x7f7f7f7fu) + 0x01010101u) | ((r.y & 0x7f7f7f7fu) + 0x01010101u) | ((r.z & 0x7f7f7f7fu) + 0x01010101u) | ((r.w & 0x7f7f7f7fu) + 0x01010101u)) & 0x80808080u) != 0;
}
DEV uint4 ldr(const void* p) { uint4 r = ldv(p); if (rmiss(r)) { Spin sp; do { sp.tick(); r = ldv(p); } while (rmiss(r)); } return r; }
DEV uint4 ldh(const void* p) {
  uint4 r = ldv(p);
  if ((r.x | r.y | r.z | r.w) >> 31) { Spin sp; do { sp.tick(); r = ldv(p); } while ((r.x | r.y | r.z | r.w) >> 31); }
  return r;
}
DEV int c32(int n) { return (n + 31) >> 5; }

// Exact SIMT path for raw fragments. fbl[i] = slot | mask<<16. Unit = (slot, fragment, 64 rows, <=4 tokens).
__device__ __noinline__ void fallback(FArgs2 A, const u8* box, const int* fbl, int nfb, float* red) {
  constexpr int RG = NOUT / 64, NU = RG * 2 * NFR;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int rg = lane & 7, ph = warp * 4 + (lane >> 3);
  for (int u = blockIdx.x; u < nfb * NU; u += gridDim.x) {
    const int ent = fbl[u / NU], slot = ent & 0xffff, r = u % NU, fr = r & 7;
    if (!((ent >> (16 + fr)) & 1)) continue;
    const int half = (r >> 3) & 1, row0 = (r >> 4) * 64;
    const int e = A.eid[slot], nt = min(A.lim[slot] - slot * 8 - half * 4, 4);
    if (nt <= 0) continue;
    const size_t tb = (size_t)e * NTILE + row0 / ROWS;
    const int cb = (row0 % ROWS) / 2 + rg * 4;
    const u32* raw = (const u32*)((const uint4*)(box + HDRB) + (size_t)(slot * NFR + fr) * FCAP) + half * 4 * 128;
    const float rs = A.rs[e];
    float acc[4][8];
#pragma unroll
    for (int t = 0; t < 4; t++)
#pragma unroll
      for (int i = 0; i < 8; i++) acc[t][i] = 0.f;
    for (int kk = ph; kk < FCH; kk += 128) {
      float av[4]; u32 anyc = 0;
#pragma unroll
      for (int t = 0; t < 4; t++) {
        av[t] = 0.f;
        if (t < nt) {
          const u32* q = raw + t * 128 + ((kk >> 2) & ~1);
          u32 a = ldvol(q), b = ldvol(q + 1);
          if ((((a & 0x7f7f7f7fu) + 0x01010101u) | ((b & 0x7f7f7f7fu) + 0x01010101u)) & 0x80808080u) {
            Spin sp; do { sp.tick(); a = ldvol(q); b = ldvol(q + 1); } while ((((a & 0x7f7f7f7fu) + 0x01010101u) | ((b & 0x7f7f7f7fu) + 0x01010101u)) & 0x80808080u);
          }
          const u32 c = (((kk >> 2) & 1 ? b : a) >> (8 * (kk & 3))) & 0x7f;
          anyc |= c;
          if (c) av[t] = f8x2(c).x * p2((int)(gather4b(a) | (gather4b(b) << 4)) - 127);
        }
      }
      if (!anyc) continue;
      const int k = fr * FCH + kk;
      const u32 wv = *(const u32*)(A.W + (tb * KC + k) * CB + cb);
      const u32 sv = *(const u32*)(A.S + (tb * (KC / 32) + (k >> 5)) * CB + cb);
      u32 o0, o1;
      qm2(o0, o1, wv, (sv << 3) & 0x78787878u, (sv >> 1) & 0x78787878u);
      float2 q[4] = {f8x2(o0 & 0xffff), f8x2(o0 >> 16), f8x2(o1 & 0xffff), f8x2(o1 >> 16)};
#pragma unroll
      for (int t = 0; t < 4; t++)
#pragma unroll
        for (int i = 0; i < 4; i++) {
          acc[t][2 * i] = fmaf(q[i].x * rs, av[t], acc[t][2 * i]);
          acc[t][2 * i + 1] = fmaf(q[i].y * rs, av[t], acc[t][2 * i + 1]);
        }
    }
    if (tid < 256) red[tid] = 0.f;
    __syncthreads();
#pragma unroll
    for (int t = 0; t < 4; t++)
#pragma unroll
      for (int i = 0; i < 8; i++) {
        float s = acc[t][i];
        s += __shfl_xor_sync(~0u, s, 8); s += __shfl_xor_sync(~0u, s, 16);
        if (lane < 8 && t < nt) atomicAdd(red + t * 64 + rg * 8 + i, s);
      }
    __syncthreads();
    if (tid < nt * 64) atomicAdd(A.y + ((size_t)slot * 8 + half * 4 + tid / 64) * NOUT + row0 + tid % 64, red[tid]);
    __syncthreads();
  }
}

__global__ void __launch_bounds__(NTHR, 1) fw2_k(const __grid_constant__ FArgs2 A) {
  u8* sm = fksmem + ((1024 - (sa(fksmem) & 1023)) & 1023);
  const u32 base = sa(sm);
  const u32 bars = base + O_BAR, tslot = bars + 512;
  auto full = [&](int i) { return bars + 8 * i; };
  auto empty = [&](int i) { return bars + 8 * (ST + i); };
  auto afull = [&](int i) { return bars + 8 * (2 * ST + i); };
  auto aempty = [&](int i) { return bars + 8 * (2 * ST + NACC + i); };
  auto rfull = [&](int i) { return bars + 8 * (2 * ST + 2 * NACC + i); };
  auto rdone = [&](int i) { return bars + 8 * (2 * ST + 2 * NACC + RD + i); };
  TS(0)
  const int tid = threadIdx.x, lane = tid & 31, warp = __shfl_sync(0xffffffff, tid >> 5, 0);
  // Issue the global loads before any setup.
  constexpr int NSW = FMAXS / 32;
  const int sl = tid & (FMAXS - 1), hf = tid / FMAXS;
  const int ns = __ldcg(A.nsl);
  const int2 rg = A.ring ? __ldcg((const int2*)A.ring) : make_int2(0, 0);
  int ev = 0, lv = 0;
  if (tid < FMAXS) { ev = __ldcg(A.eid + tid); lv = __ldcg(A.lim + tid) - tid * 8; }
  u8* box = A.box + (size_t)rg.x * A.sstride;
  const uint4* REC = (const uint4*)(box + HDRB);
  // headers: each thread handles 2 of the 4 uint4 of a slot
  uint4 ha = make_uint4(0, 0, 0, 0), hb = ha;
  const uint4* hp = (const uint4*)box + sl * 4 + hf * 2;
  if (sl < A.nsmax) { ha = ldv(hp); hb = ldv(hp + 1); }
  if (tid < 2 * ST + 2 * NACC + 2 * RD) {
    const int i = tid;
    const u32 c = i < ST ? LW : i < 2 * ST + NACC ? 1 : i < 2 * ST + 2 * NACC ? 4 : i < 2 * ST + 2 * NACC + RD ? NH : 1;
    binit(bars + 8 * i, c);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  if (tid < 32) sts128(base + O_SF + tid * 16, 0x7f7f7f7fu);
  else if (tid < 128) {
    const int f = (tid >> 5) - 1, g = (lane & 15) >> (3 - f);
    u32 w = 0;
    for (int j = 0; j < 4; j++) { int e = 127 - FWIN * min(max(lbase(f, j) + g, FWLO), FWHI); w |= (u32)e << (8 * j); }
    sts128(base + O_SF + tid * 16, w);
  }
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  if (warp == MW) {
    asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;" ::"r"(tslot), "r"(TCOLS) : "memory");
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;" ::: "memory");
  }
  int4* items = (int4*)(sm + O_IT);
  u32* wsm = (u32*)(sm + O_WS);
  int* fbl = (int*)(sm + O_FB);
  int4* segs = (int4*)(sm + O_SEG);
  int4* lbs = (int4*)(sm + O_LB);
  uint4* stash = (uint4*)sm;

  if (sl < ns) {
    if (sl >= A.nsmax || ((ha.x | ha.y | ha.z | ha.w | hb.x | hb.y | hb.z | hb.w) >> 31)) { ha = ldh(hp); hb = ldh(hp + 1); }
    stash[sl * 4 + hf * 2] = ha; stash[sl * 4 + hf * 2 + 1] = hb;
  } else ha = hb = make_uint4(0, 0, 0, 0);
  uint4* part = (uint4*)(sm + O_PART);
  u32 sx = 0, sy = 0, fbm = 0;
  {
    const uint4 hh[2] = {ha, hb};
#pragma unroll
    for (int i = 0; i < 2; i++) {
      if (hh[i].y & 0x8000u) fbm |= 1u << (2 * i); else { sx += hh[i].x; sy += hh[i].y; }
      if (hh[i].w & 0x8000u) fbm |= 2u << (2 * i); else { sx += hh[i].z; sy += hh[i].w; }
    }
  }
  if (hf && sl < ns) part[sl] = make_uint4(sx, sy, fbm << 4, 0);
  __syncthreads();
  TS(1)
  int wv = 0; u32 inc = 0, inc2 = 0, key2 = 0;
  if (warp < NSW) {
    if (tid < ns) {
      const uint4 o = part[tid]; sx += o.x; sy += o.y; fbm |= o.z;
      const int n = max(c32(sx & 0xffff), 1) + c32(sx >> 16) + c32(sy & 0xffff) + c32(sy >> 16);
      wv = fbm == 0xff ? 0 : (n + PERK - 1) / PERK;
    }
    key2 = (wv > 0) | ((u32)(fbm != 0) << 16);
    inc = wscan(wv * NTILE, lane); inc2 = wscan(key2, lane);
    if (lane == 31) { wsm[warp] = inc; wsm[16 + warp] = inc2; }
  }
  __syncthreads();
  if (warp < NSW) {
    const u32 a1 = lane < NSW ? wsm[lane] : 0, a2 = lane < NSW ? wsm[16 + lane] : 0;
    const u32 s1 = wscan(a1, lane), s2 = wscan(a2, lane);
    const int T = __shfl_sync(~0u, s1, 31); const u32 T2 = __shfl_sync(~0u, s2, 31);
    const int U = (T2 & 0xffff) * NTILE, G = gridDim.x, c = blockIdx.x;
    const u32 pre2 = __shfl_sync(~0u, s2 - a2, warp) + inc2 - key2;
    if (fbm) fbl[pre2 >> 16] = tid | (fbm << 16);
    int C = 0;
    if (T > (MAXI - 2) * G) C = (T - U + ((MAXI - 2) * G - U) - 1) / ((MAXI - 2) * G - U) - 1;
    if (C < 0) C = 0;
    const int TT = T + C * U;
    const int lo = (int)(((u32)TT * c) / G), hi = (int)(((u32)TT * (c + 1)) / G);
    const int uw = wv + C;
    const int s0 = (int)(__shfl_sync(~0u, s1 - a1, warp) + inc) - wv * NTILE + C * NTILE * (int)(pre2 & 0xffff);
    int cnt = 0, k0[NTILE], tk[NTILE];
#pragma unroll
    for (int t = 0; t < NTILE; t++) {
      const int u0 = s0 + t * uw + C;
      const int a = min(max(lo - u0, 0), wv), b = min(max(hi - u0, 0), wv);
      k0[t] = a; tk[t] = b - a; cnt += tk[t];
    }
    const u32 pk_ = ((u32)((tk[0] > 0) + (tk[1] > 0)) << 24) | cnt;
    const u32 ci = wscan(pk_, lane);
    if (lane == 31) wsm[32 + warp] = ci;
    asm volatile("bar.sync 1, %0;" ::"n"(FMAXS) : "memory");
    const u32 cw = lane < NSW ? wsm[32 + lane] : 0, cinc = wscan(cw, lane);
    const u32 pre = __shfl_sync(~0u, cinc - cw, warp) + ci - pk_;
    const u32 ntot = __shfl_sync(~0u, cinc, 31);
    if (tid == 0) { wsm[48] = ntot >> 24; wsm[49] = T2 >> 16; wsm[50] = ntot & 0xffffff; }
    int n = pre >> 24, l = pre & 0xffffff;
#pragma unroll
    for (int t = 0; t < NTILE; t++) if (tk[t] > 0) {
      items[2 * n] = make_int4(ev * NTILE + t, l, tk[t], tid);
      items[2 * n + 1] = make_int4(lv, k0[t], wv, fold_of(lv) | (fbm ? 4 : 0));
      n++; l += tk[t];
    }
  }
  __syncthreads();
  TS(2)
  const int ni = wsm[48], nloc = wsm[50];

  for (int i = warp; i < ni; i += NTHR / 32) {
    const int slot = items[2 * i].w, l = lane >> 3, f = lane & 7;
    uint2 h = ((const uint2*)stash)[slot * 8 + f];
    if (hraw(h)) h = make_uint2(0, 0);
    const int c0 = h.x & 0xffff, c1 = h.x >> 16, c2 = h.y & 0xffff, c3 = h.y >> 16;
    const int len = l == 0 ? c0 : l == 1 ? c1 : l == 2 ? c2 : c3;
    const int so = slot * (NFR * FCAP) + f * FCAP + (l > 0 ? c0 : 0) + (l > 1 ? c1 : 0) + (l > 2 ? c2 : 0);
    int x = len;
#pragma unroll
    for (int o = 1; o < 8; o <<= 1) { int y = __shfl_up_sync(~0u, x, o, 8); if (f >= o) x += y; }
    const int t0 = max(c32(__shfl_sync(~0u, x, 7)), 1), t1 = t0 + c32(__shfl_sync(~0u, x, 15)), t2 = t1 + c32(__shfl_sync(~0u, x, 23));
    const int v0 = (l == 0 ? 0 : l == 1 ? t0 : l == 2 ? t1 : t2) * 32 + x - len;
    // compacted nonempty segments {v0, v1, src - v0, frag * 512}, terminated by sentinels
    const u32 nzm = __ballot_sync(~0u, len > 0); const int nnz = __popc(nzm);
    if (len > 0) segs[i * 33 + __popc(nzm & ((1u << lane) - 1))] = make_int4(v0, v0 + len, so - v0, f * FCH);
    if (lane >= nnz) segs[i * 33 + lane] = make_int4(1 << 30, 1 << 30, 0, 0);
    if (lane == 0) segs[i * 33 + 32] = make_int4(1 << 30, 1 << 30, 0, 0);
    if (lane == 0) lbs[i] = make_int4(t0, t1, t2, 0);
  }
  __syncthreads();
  TS(3)
  asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
  const u32 tm = __shfl_sync(0xffffffff, lds1(tslot), 0);
  const u32 ITB = base + O_IT;

  if (warp >= L0) {
    const int lt = tid - 32 * L0;
    constexpr int CPR = ROWS / 32, PER = KS * CPR / (32 * LW);
    static_assert(PER == 2, "PER");
    const int cch = lt % CPR, kq = (lt / CPR) * PER, m = cch >> 2, c = (cch & 3) * 2;
    u32 dd[PER];
#pragma unroll
    for (int p = 0; p < PER; p++) { const int kk = kq + p; dd[p] = m * KS * 128 + kk * 128 + ((c ^ (kk & 7)) << 4); }
    int ci = 0, g = 0, end = 0, lr = 0; u32 lph = 0;
    const u8* wb = A.W; const u8* sb = A.S;
    auto setb = [&]() {
      const int4 q = lds4(ITB + 32 * ci); end = q.y + q.z;
      int t = q.x + A.shift; if (t >= 256 * NTILE) t -= 256 * NTILE;
      wb = A.W + (size_t)t * KC * CB + cch * 16; sb = A.S + (size_t)t * (KC / 32) * CB + cch * 16;
    };
    if (nloc) setb();
    uint4 v[PER], sv[PER];
    auto load = [&]() {
      if (g < nloc) {
        if (g == end) { ci++; setb(); }
        bwait(rfull(lr), lph);
        const u32 two = lds1(base + O_RIX + lr * KS * 2 + kq * 2);
        if (++lr == RD) { lr = 0; lph ^= 1; }
#pragma unroll
        for (int p = 0; p < PER; p++) {
          const u32 ix = (two >> (16 * p)) & 0xfff;
          v[p] = ldg(wb + ix * CB);
          sv[p] = __ldg((const uint4*)(sb + (ix >> 5) * CB));
        }
        g++;
      }
    };
    load();
    int st = 0; u32 ph = 0;
    for (int g0 = 0; g0 < nloc; g0++) {
      uint4 o0[PER], o1[PER]; u32 sc[8];
#pragma unroll
      for (int p = 0; p < PER; p++) {
        u32 xx[4] = {sv[p].x, sv[p].y, sv[p].z, sv[p].w};
#pragma unroll
        for (int j = 0; j < 4; j++) { sc[2 * j] = (xx[j] << 3) & 0x78787878u; sc[2 * j + 1] = (xx[j] >> 1) & 0x78787878u; }
        uint4 w = v[p];
        qm2(o0[p].x, o0[p].y, w.x, sc[0], sc[1]); qm2(o0[p].z, o0[p].w, w.y, sc[2], sc[3]);
        qm2(o1[p].x, o1[p].y, w.z, sc[4], sc[5]); qm2(o1[p].z, o1[p].w, w.w, sc[6], sc[7]);
      }
      load();
      bwait(empty(st), ph ^ 1);
      const u32 dst = base + st * AB;
#pragma unroll
      for (int p = 0; p < PER; p++) { sts(dst + dd[p], o0[p]); sts(dst + (dd[p] ^ 16), o1[p]); }
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      __syncwarp(); if (lane == 0) barr(full(st));
      if (++st == ST) { st = 0; ph ^= 1; }
    }
  } else if (warp == MW) {
    constexpr u32 id = (1u << 15) | (1u << 16) | (2u << 17) | (1u << 23) | (8u << 24);  // A and B MN-major, N=16
    constexpr u64 DA = desc(KS * 128, 1024, 2), DB = desc(128, 128, 0), DS = desc(16, 128, 0);
    const u32 sfa = tm + NACC * ACCW, sfb = sfa + 4;
    if (elect()) {
      asm volatile("tcgen05.cp.cta_group::1.32x128b.warpx4 [%0], %1;" ::"r"(sfa), "l"(DS + ((base + O_SF) >> 4)) : "memory");
      for (int f = 0; f < 3; f++)
        asm volatile("tcgen05.cp.cta_group::1.32x128b.warpx4 [%0], %1;" ::"r"(sfb + 4 * f), "l"(DS + ((base + O_SF + 512 * (f + 1)) >> 4)) : "memory");
    }
    __syncwarp();
    int st = 0; u32 ph = 0; int ab = 0; u32 aph = 1; int r = 0;
    for (int i = 0; i < ni; i++) {
      const Item it = ldi(ITB, i);
      const int4 lb = lds4(base + O_LB + 16 * i);
      bwait(aempty(ab), aph);
      for (int k = 0; k < it.nst; k++) {
        bwait(full(st), ph);
        asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
        if (elect()) {
          const u32 src = base + st * AB, bsrc = base + O_RB + r * KS * 16;
#pragma unroll
          for (int kk = 0; kk < PERK; kk++) {
            const int q = (it.k0 + k) * PERK + kk;
            const u32 idd = id | ((u32)((q >= lb.x) + (q >= lb.y) + (q >= lb.z)) << 4);
#pragma unroll
            for (int m = 0; m < MT; m++)
              mma(tm + ab * ACCW + m * NCOL, DA + ((src + m * KS * 128 + kk * 4096) >> 4), DB + ((bsrc + kk * 512) >> 4), idd, sfa, sfb + 4 * (it.fold & 3), (k | kk) ? 1 : 0);
          }
          commit(empty(st));
          commit(rdone(r));
        }
        __syncwarp();
        if (++st == ST) { st = 0; ph ^= 1; }
        if (++r == RD) r = 0;
      }
      if (elect()) commit(afull(ab));
      __syncwarp();
      if (++ab == NACC) { ab = 0; aph ^= 1; }
    }
  } else if (warp >= E0) {
    const int q = warp & 3;
    if (A.ring && q == 0 && lane == 0) {
      // Every CTA has read the ring state once all have arrived.
      if (atom_ar((u32*)A.ring + 2, 1) == gridDim.x - 1) {
        *(int4*)A.ring = make_int4(rnext(rg.x), ns, 0, 0);
      }
    }
    if (A.flags & FW_CLR_EPI) clear_frags(A.box + rprev(rg.x) * A.sstride, 0, rg.y * NFR, blockIdx.x * 4 + q, gridDim.x * 4);
    int ab = 0; u32 aph = 0;
    for (int i = 0; i < ni; i++) {
      const Item it = ldi(ITB, i);
      const int tile = it.tb % NTILE, e = it.tb / NTILE;
      // Release the combine kernel early. It reads routing metadata at once, so FC1 must be complete.
      if ((A.flags & FW_GO) && i == ni - 1) { if (A.flags & FW_PDL) pdl_wait(); asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }
      const float r0 = __ldg(A.rs + e) * A.cscale;
      bwait(afull(ab), aph);
      asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
      float v[MT][8], h8[MT][8];
#pragma unroll
      for (int m = 0; m < MT; m++) { tld8(tm + ((q * 32) << 16) + ab * ACCW + m * NCOL, v[m]); tld8(tm + ((q * 32) << 16) + ab * ACCW + m * NCOL + 8, h8[m]); }
      asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
      asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
      __syncwarp();
      if (lane == 0) barr(aempty(ab));
#pragma unroll
      for (int m = 0; m < MT; m++)
#pragma unroll
        for (int t = 0; t < 8; t++) v[m][t] += h8[m][t];
      const int fold = it.fold & 3;
      if (fold >= 1) {
#pragma unroll
        for (int m = 0; m < MT; m++)
#pragma unroll
          for (int t = 0; t < 4; t++) v[m][t] += v[m][t + 4];
      }
      if (fold == 2) {
#pragma unroll
        for (int m = 0; m < MT; m++) { v[m][0] += v[m][2]; v[m][1] += v[m][3]; }
      }
      float* ob = A.y + (size_t)it.slot * 8 * NOUT + tile * ROWS + q * 32 + lane;
      if (it.nst < it.wv || (it.fold & 4)) {
#pragma unroll
        for (int t = 0; t < 8; t++) if (t < it.ntok)
#pragma unroll
          for (int m = 0; m < MT; m++) atomicAdd(ob + t * NOUT + m * 128, v[m][t] * r0);
      } else {
#pragma unroll
        for (int t = 0; t < 8; t++) if (t < it.ntok)
#pragma unroll
          for (int m = 0; m < MT; m++) ob[t * NOUT + m * 128] = v[m][t] * r0;
      }
      if (++ab == NACC) { ab = 0; aph ^= 1; }
    }
  } else {
    // resolver warps: warp h fills 32-step h of every stage, one stage ahead in registers
    const int h = warp == 0 ? 0 : warp - 1;
    int ci = -1, end = 0, kofs = 0, g = 0;
    u32 SB = base + O_SEG; int4 sg; int myv = 0;
    struct Ent { uint4 r; int src; u32 fb; };
    auto fetch = [&](int gs) -> Ent {
      Ent e; e.src = -1; e.fb = 0; e.r = make_uint4(0, 0, 0, 0);
      if (gs < nloc) {
        if (gs >= end) {
          ci++; const int4 a = lds4(ITB + 32 * ci), b = lds4(ITB + 32 * ci + 16);
          end = a.y + a.z; kofs = (b.y - a.y) * KS; SB = base + O_SEG + ci * 33 * 16;
          myv = lds1(SB + 16 * lane + 4);
        }
        const int k0 = gs * KS + h * 32 + kofs, k = k0 + lane;
        // first segment that ends after k0
        g = __popc(__ballot_sync(~0u, myv <= k0));
        sg = lds4(SB + 16 * g);
        while (sg.y <= k) { g++; sg = lds4(SB + 16 * g); }
        e.fb = sg.w;
        if (k >= sg.x && k < sg.y) { e.src = k + sg.z; e.r = ldv(REC + e.src); }
      }
      return e;
    };
    auto put = [&](Ent e, int r, u32 rph) {
      u32 ix = e.fb;
      if (e.src >= 0) { if (rmiss(e.r)) e.r = ldr(REC + e.src); ix += recch(e.r); }
      bwait(rdone(r), rph ^ 1);
      sts(base + O_RB + (r * KS + h * 32 + lane) * 16, untag(e.r));
      asm volatile("st.shared.u16 [%0], %1;" ::"r"(base + O_RIX + (r * KS + h * 32 + lane) * 2), "h"((u16)ix) : "memory");
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      __syncwarp(); if (lane == 0) barr(rfull(r));
    };
    int r = 0; u32 rph = 0;
    Ent cur = fetch(0);
    for (int gs = 0; gs < nloc; gs++) {
      Ent nxt = fetch(gs + 1);
      put(cur, r, rph);
      cur = nxt;
      if (++r == RD) { r = 0; rph ^= 1; }
    }
    if (A.flags & FW_CLR_RES) clear_frags(A.box + rprev(rg.x) * A.sstride, 0, rg.y * NFR, blockIdx.x * NH + h, gridDim.x * NH);
  }
  __syncthreads();
  TS(6)
#ifdef FPROF
  if (tid == 0) { A.prof[blockIdx.x * 16 + 7] = nloc; A.prof[blockIdx.x * 16 + 8] = ni; }
#endif
  if (warp == MW) asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;" ::"r"(tm), "r"(TCOLS));
  const int nfb = wsm[49];
  if (nfb) fallback(A, box, fbl, nfb, (float*)sm);
  if (A.flags & FW_CLR_TAIL) clear_frags(A.box + rprev(rg.x) * A.sstride, 0, rg.y * NFR, blockIdx.x * (NTHR / 32) + warp, gridDim.x * (NTHR / 32));
  if (A.flags & FW_PDL) pdl_wait();
}
}  // namespace fk
