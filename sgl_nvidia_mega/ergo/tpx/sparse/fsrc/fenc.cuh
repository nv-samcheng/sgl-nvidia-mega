// Producer-side encoder: one 512-channel fragment of one slot, 128 threads, 4 channels per thread.
// Input is the FC1 output layout: d[slot*8+t][512], s[slot][2048] (tile*512 + t*16 + blk).
#pragma once
#include "ffmt.cuh"

namespace fk {
#ifndef FK_BAR
#define FK_BAR 3
#endif

// Per-chain parameters, read through the FC1 `destinations` pointer. Behind this struct: the ring state
// at RINGOFF and one ticket counter per slot at TICKOFF.
struct EParams {
  u8* mc;            // multicast (or local) base of the mailbox
  long long sstride; // bytes per buffer
  u8* loc;           // local base of the mailbox
  int* nfb;          // k1's counters: [1] raw fragments so far, [2] force raw, [4:6] optional host mirror
  int frag, anchor;
};
constexpr int RINGOFF = 48, TICKOFF = 64;

#ifndef FK_RC
#define FK_RC 192
#endif
constexpr int RCAP = FK_RC;  // side records per fragment, all lists
struct __align__(16) ESmem { u32 wcnt[4]; u32 rcnt[4]; u32 misc[4]; u32 cur[4]; uint4 rr[RCAP]; u32 rl[RCAP]; };

#ifdef FK_SYNC
FDEV void ebar() { __syncthreads(); }
#else
FDEV void ebar() { asm volatile("bar.sync %0, 128;" ::"n"(FK_BAR) : "memory"); }
#endif
FDEV u32 escan(u32 v, int lane) {
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) { u32 y = __shfl_up_sync(~0u, v, o); if (lane >= o) v += y; }
  return v;
}
#ifdef FK_EMU
FDEV void mc4(void* p, uint4 v) { *(uint4*)p = v; }
FDEV void mc2(void* p, uint2 v) { *(uint2*)p = v; }
FDEV void mc1(void* p, u32 v) { *(u32*)p = v; }
#else
FDEV void mc4(void* p, uint4 v) { asm volatile("multimem.st.relaxed.sys.global.v4.bf16x2 [%0], {%1,%2,%3,%4};" ::"l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory"); }
FDEV void mc2(void* p, uint2 v) { asm volatile("multimem.st.relaxed.sys.global.v2.bf16x2 [%0], {%1,%2};" ::"l"(p), "r"(v.x), "r"(v.y) : "memory"); }
FDEV void mc1(void* p, u32 v) { asm volatile("multimem.st.relaxed.sys.global.bf16x2 [%0], %1;" ::"l"(p), "r"(v) : "memory"); }
#endif

FDEV u32 ex8(u32 b) { return (b >> 7) * 0xffu; }
FDEV u32 tr4(u32 a, u32 b, u32 c, u32 d, int j) {
  u32 sel = j | ((4 + j) << 4);
  return __byte_perm(__byte_perm(a, b, sel), __byte_perm(c, d, sel), 0x5410);
}

// Split 4 codes between window b (wa), b+1 (wb), b+2 (wc, subnormals only). d = delta - 14b in [0,14].
FDEV void split3(u32 x, int d, u32& wa, u32& wb, u32& wc) {
  const u32 nz = (x + 0x7f7f7f7fu) & 0x80808080u;
  const u32 oka = (x + (u32)(120 - 8 * d) * 0x01010101u) & 0x80808080u;
  wa = ((x | 0x80808080u) - (u32)(8 * d) * 0x01010101u) & ((oka >> 7) * 0x7fu);
  const u32 t1 = nz ^ oka;
  wb = 0; wc = 0;
  if (t1) {
    const u32 nrm = (x + 0x78787878u) & 0x80808080u;
    u32 y = ((x & ex8(t1 & nrm)) + (u32)(112 - 8 * d) * 0x01010101u) & ex8(t1 & nrm);
    const u32 sub = t1 & ~nrm;
    if (sub) {
      u32 sel = x & 0x07070707u; sel = (sel | (sel >> 4)) & 0x00ff00ffu; sel = (sel | (sel >> 8)) & 0xffffu;
      const u32 tb = __byte_perm(0x0c080000u, 0x16141210u, sel);
      if (d <= 11) y |= (tb + (u32)(96 - 8 * d) * 0x01010101u) & ex8(sub);
      else {
        const u32 z = tb + (u32)(128 - 8 * d) * 0x01010101u;      // code in b+1, plus 32: [16, 54]
        const u32 inb = (z + 0x58585858u) & 0x80808080u;          // z >= 40
        const u32 mb = sub & inb, mc = sub & ~inb;
        y |= ((z | 0x80808080u) - 0x20202020u) & ((mb >> 7) * 0x7fu);
        wc = (z + 0x50505050u) & ex8(mc);  // z <= 54 -> <= 134, no carry
      }
    }
    wb = y;
  }
}

// -> code | (w+64)<<8
FDEV u32 encw(u32 c, int delta) {
  int f = c >> 3, m = c & 7;
  if (!f) { int sh = __clz(m) - 28; m = (m << sh) & 7; f = 1 - sh; }
  const int L = f - delta;
  int w = L >= 1 ? 0 : (14 - L) / 14;
  int r = L * 8 + m;
  if (r > 126) w = -((r - 8) / 112);
  return (u32)(r + 112 * w) | ((u32)(w + 64) << 8);
}
FDEV int wof(u32 e) { return (int)(e >> 8) - 64; }

FDEV void put16(uint4& r, int col, u32 c) {
  const u32 v = (c & 0xff) << (8 * (col & 3)); const int k = col >> 2;
  if (k == 0) r.x |= v; else if (k == 1) r.y |= v; else if (k == 2) r.z |= v; else r.w |= v;
}
FDEV bool any4(uint4 r) { return (r.x | r.y | r.z | r.w) != 0; }

template <int WD>
FDEV uint4 gather16(const u32* w0, const u32* w1, int j) {
  if (WD == 8) return make_uint4(tr4(w0[0], w0[1], w0[2], w0[3], j), tr4(w0[4], w0[5], w0[6], w0[7], j),
                                 tr4(w1[0], w1[1], w1[2], w1[3], j), tr4(w1[4], w1[5], w1[6], w1[7], j));
  if (WD == 4) return make_uint4(tr4(w0[0], w0[1], w0[2], w0[3], j), tr4(w1[0], w1[1], w1[2], w1[3], j), 0, 0);
  return make_uint4(0, tr4(w0[0], w0[1], w1[0], w1[1], j), 0, 0);
}

struct EIn { const u32* d; const u8* s; };
FDEV EIn ein(const u8* d, const u8* s, int slot, int tid) {
  return EIn{(const u32*)(d + (size_t)slot * 4096) + tid, s + (size_t)slot * 2048 + (tid >> 5) * 512 + ((tid >> 3) & 3)};
}

FDEV void emit_raw(EIn in, int nt, int tid, uint4* R) {
  u32* O = (u32*)R + tid; u32 c[8], sc[8];
#pragma unroll
  for (int t = 0; t < 8; t++) if (t < nt) { c[t] = __ldcg(in.d + t * 128); sc[t] = __ldcg(in.s + t * 16); }
#pragma unroll
  for (int t = 0; t < 8; t++) if (t < nt) mc1(O + t * 128, (c[t] & 0x7f7f7f7fu) | spread4(sc[t] >> (4 * (tid & 1))));
}

FDEV void stash(ESmem& S, int l, uint4 r, u32 ch) {
  const u32 i = atomicAdd(&S.misc[1], 1u);
  atomicAdd(&S.rcnt[l], 1u);
  if (i < RCAP) { S.rr[i] = tagrec(r, ch); S.rl[i] = l; }
}
FDEV uint4 one(int col, u32 c) { uint4 r = make_uint4(0, 0, 0, 0); put16(r, col, c); return r; }

template <int F>
FDEV void single(ESmem& S, int t, int wn, u32 code, u32 ch) {
  if (wn < FWLO || wn > FWHI) { S.misc[2] = 1; return; }
  const int l = list_of(F, wn);
  stash(S, l, one(t + (8 >> F) * (wn - lbase(F, l)), code), ch);
}

template <int WD>
FDEV void enc_slot(ESmem& S, EIn in, int nt, int anchor, int tid, uint2* H, uint4* R, int* nfb, bool force) {
  constexpr int F = WD == 8 ? 0 : WD == 4 ? 1 : 2;
  const int lane = tid & 31, w = tid >> 5;
  if (tid < 4) { S.rcnt[tid] = 0; if (tid) S.misc[tid] = tid == 2 ? (u32)force : 0u; }
  u32 v[WD]; int dl[WD];
#pragma unroll
  for (int t = 0; t < WD; t++) {
    v[t] = t < nt ? __ldcg(in.d + t * 128) & 0x7f7f7f7fu : 0u;
    dl[t] = anchor - (t < nt ? (int)__ldcg(in.s + t * 16) : 0);
  }
  ebar();
  u32 w0[8], w1[8], w2[8], any = 0;
#pragma unroll
  for (int t = 0; t < 8; t++) { w0[t] = 0; w1[t] = 0; w2[t] = 0; }
#pragma unroll
  for (int t = 0; t < WD; t++) any |= v[t];
  uint4 rec[4];
  u32 live = 0;
  if (any) {
    u32 slowm = 0, any2 = 0;
#pragma unroll
    for (int t = 0; t < WD; t++) if (v[t]) {
      const int d = dl[t];
      if ((u32)d <= 14u) split3(v[t], d, w0[t], w1[t], w2[t]);
      else if ((u32)d <= 25u) { u32 c3; split3(v[t], d - 14, w1[t], w2[t], c3); }
      else slowm |= 1u << t;
      any2 |= w2[t];
    }
#pragma unroll
    for (int j = 0; j < 4; j++) rec[j] = gather16<WD>(w0, w1, j);
    if (any2) {
#pragma unroll
      for (int j = 0; j < 4; j++) {
        if (F == 0) {
          const uint4 r = make_uint4(tr4(w2[0], w2[1], w2[2], w2[3], j), tr4(w2[4], w2[5], w2[6], w2[7], j), 0, 0);
          if (r.x | r.y) stash(S, 1, r, tid * 4 + j);
        } else if (F == 1) rec[j].z = tr4(w2[0], w2[1], w2[2], w2[3], j);
        else rec[j].z = tr4(w2[0], w2[1], 0, 0, j);
      }
    }
    if (slowm) {
      // rare: one single-value record per value
#pragma unroll 1
      while (slowm) {
        const int t = __ffs(slowm) - 1; slowm &= slowm - 1;
        u32 x = __ldcg(in.d + t * 128) & 0x7f7f7f7fu; const int d = anchor - (int)__ldcg(in.s + t * 16);
#pragma unroll 1
        for (int j = 0; j < 4; j++, x >>= 8) if (x & 0xff) { const u32 e = encw(x & 0xff, d); single<F>(S, t, wof(e), e & 0xff, tid * 4 + j); }
      }
    }
#pragma unroll
    for (int j = 0; j < 4; j++) live |= (u32)any4(rec[j]) << j;
  }
  const u32 cn = __popc(live);
  const u32 inc = escan(cn, lane);
  if (lane == 31) S.wcnt[w] = inc;
  ebar();
  const uint4 a4 = *(const uint4*)S.wcnt, b4 = *(const uint4*)S.rcnt;
  const u32 m0 = a4.x + a4.y + a4.z + a4.w, n0 = m0 + b4.x, n1 = b4.y, n2 = b4.z, n3 = b4.w;
  const u32 nr = S.misc[1];
  if (S.misc[2] || nr > RCAP || m0 + nr > FCAP) {
    emit_raw(in, nt, tid, R);
    if (tid == 0) {
      mc2(H, make_uint2(0, 0x8000u | nt));
      if (nfb) {
        const int total = atomicAdd(nfb + 1, 1) + 1;
        int* mon = *(int* const*)(nfb + 4);
        if (mon) *(volatile int*)mon = total;
      }
    }
    return;
  }
  int pos = (w > 0 ? a4.x : 0) + (w > 1 ? a4.y : 0) + (w > 2 ? a4.z : 0) + inc - cn;
#pragma unroll
  for (int j = 0; j < 4; j++) if ((live >> j) & 1) mc4(R + pos++, tagrec(rec[j], tid * 4 + j));
  if (tid == 0) mc2(H, make_uint2(n0 | (n1 << 16), n2 | (n3 << 16)));
  if (nr) {
    if (tid < 4) S.cur[tid] = tid == 0 ? m0 : tid == 1 ? n0 : tid == 2 ? n0 + n1 : n0 + n1 + n2;
    ebar();
    for (int q = tid; q < nr; q += 128) mc4(R + atomicAdd(&S.cur[S.rl[q]], 1u), S.rr[q]);
  }
}

FDEV void encode(ESmem& S, const EParams& P, const u8* d, const u8* s, int nt, bool force, int stage, int slot, int tid) {
  const int anchor = P.anchor;
  u8* box = P.mc + stage * P.sstride;
  const int fi = slot * NFR + P.frag;
  uint2* H = (uint2*)box + fi;
  uint4* R = (uint4*)(box + HDRB) + (size_t)fi * FCAP;
  const EIn in = ein(d, s, slot, tid);
  if (nt <= 2) enc_slot<2>(S, in, nt, anchor, tid, H, R, P.nfb, force);
  else if (nt <= 4) enc_slot<4>(S, in, nt, anchor, tid, H, R, P.nfb, force);
  else enc_slot<8>(S, in, nt, anchor, tid, H, R, P.nfb, force);
}
}  // namespace fk
