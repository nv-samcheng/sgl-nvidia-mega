// Sparse W2: y[row][1024] = sum_k W[e][n][k] * a[row][k] over the slot's live channels.
// tcgen05 mxf8f6f4, MN-major channel-gathered A decoded from e2m1 to e4m3, FP32 accumulation.
// Derived from g25's sw9/sw10. Device-side stream-K; split pieces accumulate with FP32 atomics into
// a zeroed y (the combine kernel re-zeroes every row it reads).
#pragma once
#include "k1.cuh"
#include <cuda_fp16.h>

namespace k1 {
constexpr int MT = 4, LW = 24, ST = 2, NACC = 2, NCOL = 8;
constexpr int ROWS = 128 * MT, NTILE = NOUT / ROWS, CB = ROWS / 2;
constexpr int AB = MT * KS * 128, BB = KS * NCOL, STB = (AB + BB + 1023) / 1024 * 1024;
constexpr int ACCW = MT * NCOL, TCOLS = 128;
#ifndef K1_MAXI
#define K1_MAXI 48
#endif
constexpr int MAXI = K1_MAXI;
constexpr int O_BAR = ST * STB, O_SF = O_BAR + 1024, O_IT = O_SF + 2048, O_WS = O_IT + MAXI * 32, O_FB = O_WS + 512;
constexpr int W2SMEM = O_FB + MAXS * 4 + 1024;
constexpr int MW = 1, E0 = 4, L0 = 8, NTHR = 32 * (L0 + LW);
static_assert(NTHR >= MAXS && NACC * ACCW + 16 <= TCOLS);

struct __align__(16) Item { int tb, st0, nst, slot, ntok, k0, atomic, fold; };
struct W2Args { const u8* W; const u8* S; const float* rs; const Hdr* hdr; const int* nsl; const int* eid; const int* lim;
                const u16* idx; const u8* act; const float* cs; float* y; };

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
DEV Item ldi(u32 p, int i) {
  int4 a = lds4(p + 32 * i), b = lds4(p + 32 * i + 16);
  return Item{a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
}
extern __shared__ __align__(1024) u8 k1smem[];

DEV float2 f8x2(u32 two) {
  u32 h; asm("{.reg .b16 t; cvt.u16.u32 t, %1; cvt.rn.f16x2.e4m3x2 %0, t;}" : "=r"(h) : "r"(two));
  return __half22float2(*(__half2*)&h);
}
DEV float p2(int e) { return e >= -126 ? __uint_as_float((u32)(e + 127) << 23) : __uint_as_float(1u << max(e + 149, 0)); }

// Exact SIMT path for slots the front end could not encode. Unit = (slot, 64 rows, 512 channels, <=4 tokens).
__device__ __noinline__ void fallback(W2Args A, const int* fbl, int nfb, float* red) {
  constexpr int KCH = 512, RG = NOUT / 64, NU = RG * (KC / KCH) * 2;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int rg = lane & 7, ph = warp * 4 + (lane >> 3);  // 8 lanes x 8 rows, 128 channel phases
  for (int u = blockIdx.x; u < nfb * NU; u += gridDim.x) {
    const int slot = fbl[u / NU], r = u % NU, half = r & 1, row0 = ((r >> 1) % RG) * 64, kc0 = ((r >> 1) / RG) * KCH;
    const int e = A.eid[slot], nt = min(A.lim[slot] - slot * 8 - half * 4, 4);
    if (nt <= 0) continue;
    const size_t tb = (size_t)e * NTILE + row0 / ROWS;
    const int cb = (row0 % ROWS) / 2 + rg * 4;
    const u8* codes = A.act + (size_t)slot * CAPK * 8 + half * 4 * KC;
    const u8* scl = A.act + (size_t)slot * CAPK * 8 + 8 * KC + half * 4 * (KC / 32);
    const float rs = A.rs[e];
    float acc[4][8];
#pragma unroll
    for (int t = 0; t < 4; t++)
#pragma unroll
      for (int i = 0; i < 8; i++) acc[t][i] = 0.f;
    for (int k = kc0 + ph; k < kc0 + KCH; k += 128) {
      float av[4]; u32 anyc = 0;
#pragma unroll
      for (int t = 0; t < 4; t++) {
        u32 c = t < nt ? codes[t * KC + k] : 0;
        anyc |= c;
        av[t] = c ? f8x2(c).x * p2((int)scl[t * (KC / 32) + (k >> 5)] - 127) : 0.f;
      }
      if (!anyc) continue;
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

// PDL: launched behind the front kernel and releasing the combine kernel early.
template <bool PDL>
__global__ void __launch_bounds__(NTHR, 1) w2_k(W2Args A) {
  u8* sm = k1smem + ((1024 - (sa(k1smem) & 1023)) & 1023);
  const u32 base = sa(sm);
  const u32 bars = base + O_BAR, tslot = bars + 512;
  auto full = [&](int i) { return bars + 8 * i; };
  auto empty = [&](int i) { return bars + 8 * (ST + i); };
  auto afull = [&](int i) { return bars + 8 * (2 * ST + i); };
  auto aempty = [&](int i) { return bars + 8 * (2 * ST + NACC + i); };
  const int tid = threadIdx.x, lane = tid & 31, warp = __shfl_sync(0xffffffff, tid >> 5, 0);
  if (tid == 0) {
    for (int i = 0; i < ST; i++) { binit(full(i), LW); binit(empty(i), 1); }
    for (int i = 0; i < NACC; i++) { binit(afull(i), 1); binit(aempty(i), 4); }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  if (tid < 32) sts128(base + O_SF + tid * 16, 0x7f7f7f7fu);
  else if (tid < 128) {
    // SFB tables: fold f has G=1<<f groups of 8>>f columns; window = pass*G + group
    const int f = (tid >> 5) - 1, G = 1 << f, g = (lane & 7) >> (3 - f);
    u32 w = 0;
    for (int j = 0; j < 4; j++) { int e = 127 - WIN * (j * G + g); w |= (u32)(e < 1 ? 1 : e) << (8 * j); }
    sts128(base + O_SF + tid * 16, w);
  }
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  if (warp == MW) {
    asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;" ::"r"(tslot), "r"(TCOLS) : "memory");
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;" ::: "memory");
  }

  if (PDL) pdl_wait();  // the metadata and encoded operands come from earlier kernels
  // ---- stream-K schedule over (slot, tile) units, one thread per slot
  int4* items = (int4*)(sm + O_IT);
  u32* wsm = (u32*)(sm + O_WS);  // [0,16) stages, [16,32) live|fb counts, [32,48) items, [48] nitems, [49] nfb
  int* fbl = (int*)(sm + O_FB);
  constexpr int NSW = MAXS / 32;
  int wv = 0, ev = 0, lv = 0; u32 fb = 0, inc = 0, inc2 = 0;
  if (warp < NSW) {
    const int ns = __ldcg(A.nsl);
    const int2 h = __ldcg((const int2*)(A.hdr + tid));
    ev = __ldcg(A.eid + tid); lv = __ldcg(A.lim + tid) - tid * 8;
    if (tid < ns) { wv = h.x; fb = h.y < 0; }
    inc = wscan(wv * NTILE, lane);
    inc2 = wscan((wv > 0) | (fb << 16), lane);
    if (lane == 31) { wsm[warp] = inc; wsm[16 + warp] = inc2; }
  }
  __syncthreads();
  if (warp < NSW) {
    const u32 a1 = lane < NSW ? wsm[lane] : 0, a2 = lane < NSW ? wsm[16 + lane] : 0;
    const u32 s1 = wscan(a1, lane), s2 = wscan(a2, lane);
    const int T = __shfl_sync(~0u, s1, 31); const u32 T2 = __shfl_sync(~0u, s2, 31);
    const int U = (T2 & 0xffff) * NTILE, G = gridDim.x, c = blockIdx.x;
    const u32 pre2 = __shfl_sync(~0u, s2 - a2, warp) + inc2 - ((wv > 0) | (fb << 16));
    if (fb) fbl[pre2 >> 16] = tid;
    // Charge C extra per unit when needed so that no CTA's window touches more than MAXI units.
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
      k0[t] = a; tk[t] = b - a; cnt += b > a;
    }
    const u32 ci = wscan(cnt, lane);
    if (lane == 31) wsm[32 + warp] = ci;
    asm volatile("bar.sync 1, %0;" ::"n"(MAXS) : "memory");
    const u32 cw = lane < NSW ? wsm[32 + lane] : 0, cinc = wscan(cw, lane);
    int n = __shfl_sync(~0u, cinc - cw, warp) + ci - cnt;
    const u32 ntot = __shfl_sync(~0u, cinc, 31);
    if (tid == 0) { wsm[48] = ntot; wsm[49] = T2 >> 16; }
#pragma unroll
    for (int t = 0; t < NTILE; t++) if (tk[t] > 0) {
      items[2 * n] = make_int4(ev * NTILE + t, tid * CAPS + k0[t], tk[t], tid);
      items[2 * n + 1] = make_int4(lv, k0[t], tk[t] < wv, lv <= 2 ? 2 : lv <= 4 ? 1 : 0);
      n++;
    }
  }
  __syncthreads();
  const int i0 = 0, i1 = wsm[48];
  const u32 ITB = base + O_IT;
  asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
  u32 tm; asm volatile("ld.shared.u32 %0,[%1];" : "=r"(tm) : "r"(tslot)); tm = __shfl_sync(0xffffffff, tm, 0);

  if (warp >= L0) {
    const int lt = tid - 32 * L0;
    constexpr int LT = 32 * LW;
    int st = 0; u32 ph = 0;
    // fp4 decode, g25 sw10 loop: flattened pipeline across items, branchless scale unpack.
    constexpr int CPR = ROWS / 32, TOT = KS * CPR, PER = TOT / LT;
    static_assert(TOT % LT == 0 && PER >= 1 && BB / 16 <= LT);
    const int cch = lt % CPR, kq = (lt / CPR) * PER, m = cch >> 2, c = (cch & 3) * 2;
    u32 dd[PER];
#pragma unroll
    for (int p = 0; p < PER; p++) { const int kk = kq + p; dd[p] = m * KS * 128 + kk * 128 + ((c ^ (kk & 7)) << 4); }
    int ci = i0, ck = 0; Item cit = ldi(ITB, 0);
    const u8* wb = A.W; const u8* sb = A.S;
    auto setb = [&]() { size_t tb = cit.tb; wb = A.W + tb * KC * CB + cch * 16; sb = A.S + tb * (KC / 32) * CB + cch * 16; };
    if (i0 < i1) setb();
    Item nit = ldi(ITB, (i0 + 1 < i1 ? i0 + 1 : 0));
    auto adv = [&]() { if (++ck == cit.nst) { ck = 0; ci++; if (ci < i1) { cit = nit; setb(); if (ci + 1 < i1) nit = ldi(ITB, ci + 1); } } };
    u32 ix[PER];
    auto lix = [&]() { if (ci < i1) { const u16* q = A.idx + (size_t)(cit.st0 + ck) * KS + kq;
#pragma unroll
      for (int p = 0; p < PER; p++) ix[p] = __ldg(q + p); } };
    uint4 v[PER], sv[PER]; uint4 bv = make_uint4(0, 0, 0, 0);
    auto load = [&]() {
      if (ci < i1) {
#pragma unroll
        for (int p = 0; p < PER; p++) {
          v[p] = ldg(wb + ix[p] * CB);
          sv[p] = __ldg((const uint4*)(sb + (ix[p] >> 5) * CB));
        }
        if (lt < BB / 16) bv = __ldg((const uint4*)(A.act + (size_t)(cit.st0 + ck) * BB) + lt);
        adv(); lix();
      }
    };
    int tot = 0;
    for (int i = i0; i < i1; i++) tot += ldi(ITB, i).nst;
    lix(); load();
    for (int g0 = 0; g0 < tot; g0++) {
      uint4 o0[PER], o1[PER]; u32 sc[8];
#pragma unroll
      for (int p = 0; p < PER; p++) {
        u32 xx[4] = {sv[p].x, sv[p].y, sv[p].z, sv[p].w};
#pragma unroll
        for (int j = 0; j < 4; j++) { sc[2 * j] = (xx[j] << 3) & 0x78787878u; sc[2 * j + 1] = (xx[j] >> 1) & 0x78787878u; }
        uint4 w = v[p];
        qm2(o0[p].x, o0[p].y, w.x, sc[0], sc[1]); qm2(o0[p].z, o0[p].w, w.y, sc[2], sc[3]);
        qm2(o1[p].x, o1[p].y, w.z, sc[4], sc[5]);
        qm2(o1[p].z, o1[p].w, w.w, sc[6], sc[7]);
      }
      uint4 bb = bv;
      load();
      bwait(empty(st), ph ^ 1);
      const u32 dst = base + st * STB;
      if (lt < BB / 16) sts(dst + AB + lt * 16, bb);
#pragma unroll
      for (int p = 0; p < PER; p++) { sts(dst + dd[p], o0[p]); sts(dst + (dd[p] ^ 16), o1[p]); }
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      __syncwarp(); if (lane == 0) barr(full(st));
      if (++st == ST) { st = 0; ph ^= 1; }
    }
  } else if (warp == MW) {
    constexpr u32 id = (1u << 15) | (1u << 17) | (1u << 23) | (8u << 24);
    constexpr u64 DA = desc(KS * 128, 1024, 2), DB = desc(128, 256, 0), DS = desc(16, 128, 0);
    const u32 sfa = tm + NACC * ACCW, sfb = sfa + 4;
    if (elect()) {
      asm volatile("tcgen05.cp.cta_group::1.32x128b.warpx4 [%0], %1;" ::"r"(sfa), "l"(DS + ((base + O_SF) >> 4)) : "memory");
      for (int f = 0; f < 3; f++)
        asm volatile("tcgen05.cp.cta_group::1.32x128b.warpx4 [%0], %1;" ::"r"(sfb + 4 * f), "l"(DS + ((base + O_SF + 512 * (f + 1)) >> 4)) : "memory");
    }
    __syncwarp();
    int st = 0; u32 ph = 0; int ab = 0; u32 aph = 1;
    for (int i = i0; i < i1; i++) {
      const Item it = ldi(ITB, i);
      const int4 h = __ldcg((const int4*)(A.hdr + it.slot));
      bwait(aempty(ab), aph);
      for (int k = 0; k < it.nst; k++) {
        bwait(full(st), ph);
        asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
        if (elect()) {
          const u32 src = base + st * STB;
#pragma unroll
          for (int kk = 0; kk < KS / 32; kk++) {
            const int q = (it.k0 + k) * (KS / 32) + kk;
            const u32 idd = id | ((u32)((q >= h.y) + (q >= h.z) + (q >= h.w)) << 4);
#pragma unroll
            for (int m = 0; m < MT; m++)
              mma(tm + ab * ACCW + m * NCOL, DA + ((src + m * KS * 128 + kk * 4096) >> 4), DB + ((src + AB + kk * 256) >> 4), idd, sfa, sfb + 4 * it.fold, (k | kk) ? 1 : 0);
          }
          commit(empty(st));
        }
        __syncwarp();
        if (++st == ST) { st = 0; ph ^= 1; }
      }
      if (elect()) commit(afull(ab));
      __syncwarp();
      if (++ab == NACC) { ab = 0; aph ^= 1; }
    }
  } else if (warp >= E0 && warp < E0 + 4) {
    const int q = warp & 3;
    int ab = 0; u32 aph = 0;
    for (int i = i0; i < i1; i++) {
      const Item it = ldi(ITB, i);
      if (PDL && i == i1 - 1) pdl_go();  // the combine kernel may load its metadata now
      const int tile = it.tb % NTILE;
      float cs[8];
      const float r0 = __ldg(A.rs + it.tb / NTILE);
#pragma unroll
      for (int c = 0; c < 8; c++) cs[c] = __ldcg(A.cs + it.slot * 8 + c) * r0;
      bwait(afull(ab), aph);
      asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
      float v[MT][8];
#pragma unroll
      for (int m = 0; m < MT; m++) tld8(tm + ((q * 32) << 16) + ab * ACCW + m * NCOL, v[m]);
      asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
      asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
      __syncwarp();
      if (lane == 0) barr(aempty(ab));
      float* ob = A.y + (size_t)it.slot * 8 * NOUT + tile * ROWS + q * 32 + lane;
      if (it.fold == 2) {
#pragma unroll
        for (int m = 0; m < MT; m++)
#pragma unroll
          for (int t = 0; t < 2; t++) v[m][t] = (v[m][t] + v[m][t + 2]) + (v[m][t + 4] + v[m][t + 6]);
      } else if (it.fold == 1) {
#pragma unroll
        for (int m = 0; m < MT; m++)
#pragma unroll
          for (int t = 0; t < 4; t++) v[m][t] += v[m][t + 4];
      }
#pragma unroll
      for (int m = 0; m < MT; m++)
#pragma unroll
        for (int t = 0; t < 8; t++) v[m][t] *= cs[t];
      if (it.atomic) {
#pragma unroll
        for (int t = 0; t < 8; t++) if (t < it.ntok)
#pragma unroll
          for (int m = 0; m < MT; m++) atomicAdd(ob + t * NOUT + m * 128, v[m][t]);
      } else {
#pragma unroll
        for (int t = 0; t < 8; t++) if (t < it.ntok)
#pragma unroll
          for (int m = 0; m < MT; m++) ob[t * NOUT + m * 128] = v[m][t];
      }
      if (++ab == NACC) { ab = 0; aph ^= 1; }
    }
  }
  __syncthreads();
  if (warp == MW) asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;" ::"r"(tm), "r"(TCOLS) : "memory");
  const int nfb = wsm[49];
  if (nfb) fallback(A, fbl, nfb, (float*)sm);
}
}  // namespace k1
