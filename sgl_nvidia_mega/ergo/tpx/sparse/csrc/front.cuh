// Front end: one CTA per 8-token slot. Reads the gathered MXFP8 intermediate from the Lamport mailbox
// and emits the compacted channel list and e4m3 B operand for w2.cuh.
//
// Mailbox word (4 channels): e4m3 magnitudes in bits 0-6 of each byte; the sign bits carry one nibble of
// the 32-block's ue8m0 scale (even word: low nibble, odd word: high nibble). 0xFF bytes = empty.
//
// Encoding per token: top = max block scale. Level L = f - (top - s), f = normalized e4m3 exponent field.
// Window p = 0 for L in [1,15], else p = ceil((1-L)/14); code = 8*(L+14p)+m. Column scale = 2^(top-127).
// Windows map to (K pass, column group): T<=2 -> 4 groups, T<=4 -> 2, else 1.
#pragma once
#include "k1.cuh"

namespace k1 {
constexpr int FNT = 1024, FNW = FNT / 32;
#ifndef K1_TCAP
#define K1_TCAP 1024
#endif
#ifndef K1_RCAP
#define K1_RCAP 128
#endif
constexpr int TCAP = K1_TCAP, RCAP = K1_RCAP;

// nfb[1] = running count of fallback slots, nfb[2] != 0 forces the fallback (self-check).
struct FOut { Hdr* hdr; u16* idx; u8* act; float* cs; int* nfb; };

DEV u32 enc1(u32 c, int delta) {
  int f = c >> 3, m = c & 7;
  if (!f) { int sh = __clz(m) - 28; m = (m << sh) & 7; f = 1 - sh; }
  int L = f - delta;
  int p = L >= 1 ? 0 : (14 - L) / 14;
  return (u32)(((L + 14 * p) << 3) | m) | ((u32)p << 8);
}
DEV u32 ex8(u32 b) { return (b >> 7) * 0xffu; }
DEV u32 tr4(u32 a, u32 b, u32 c, u32 d, int j) {
  u32 sel = j | ((4 + j) << 4);
  return __byte_perm(__byte_perm(a, b, sel), __byte_perm(c, d, sel), 0x5410);
}
DEV u32 unscale(u32 x, int lane) {
  u32 nb = ((((x >> 7) & 0x01010101u) * 0x01020408u) >> 24) << (4 * (lane & 1));
  return nb | __shfl_xor_sync(~0u, nb, 1);
}

struct FSmem {
  uint2 rec[KC];
  u16 ix[KC];
  uint2 trec[TCAP];
  u16 tix[TCAP];
  uint2 rrec[3][RCAP];
  u16 rix[3][RCAP];
  u32 wmax[FNW][8];
  u32 wcnt[FNW];
  u32 rcnt[4];  // [0] = overflow flag
};

DEV void put(uint2& r, int col, u32 c) {
  u32 v = (c & 0xff) << (8 * (col & 3));
  if (col < 4) r.x |= v; else r.y |= v;
}

// delta <= 11: every code lands in window 0 or 1.
DEV void split(u32 x, int delta, u32& w0, u32& w1) {
  const u32 nz = (x + 0x7f7f7f7fu) & 0x80808080u;
  const u32 ok0 = (x + (u32)(120 - 8 * delta) * 0x01010101u) & 0x80808080u;
  w0 = ((x | 0x80808080u) - (u32)(8 * delta) * 0x01010101u) & ((ok0 >> 7) * 0x7fu);
  const u32 t1 = nz ^ ok0;
  w1 = 0;
  if (t1) {
    const u32 nrm = (x + 0x78787878u) & 0x80808080u;
    u32 y = (x & ex8(t1 & nrm)) + (u32)(112 - 8 * delta) * 0x01010101u;
    const u32 sub = t1 & ~nrm;
    if (sub) {
      u32 sel = x & 0x07070707u; sel = (sel | (sel >> 4)) & 0x00ff00ffu; sel = (sel | (sel >> 8)) & 0xffffu;
      u32 tb = __byte_perm(0x0c080000u, 0x16141210u, sel) + (u32)(96 - 8 * delta) * 0x01010101u;
      y = (y & ~ex8(sub)) | (tb & ex8(sub));
    }
    w1 = y & ex8(t1);
  }
}
DEV u32 split_slow(u32 x, int delta, u32& w0, u32& w1) {
  u32 r = 0; w0 = w1 = 0;
#pragma unroll
  for (int j = 0; j < 4; j++) {
    u32 c = (x >> (8 * j)) & 0xff;
    if (c) {
      u32 e = enc1(c, delta), p = e >> 8;
      if (p == 0) w0 |= (e & 0xff) << (8 * j);
      else if (p == 1) w1 |= (e & 0xff) << (8 * j);
      else r |= 0x80u << (8 * j);
    }
  }
  return r;
}
template <int MT_> DEV uint2 gather4(const u32* w0, const u32* w1, int j) {
  if (MT_ == 2) return make_uint2(tr4(w0[0], w0[1], w1[0], w1[1], j), 0);
  if (MT_ == 4) return make_uint2(tr4(w0[0], w0[1], w0[2], w0[3], j), tr4(w1[0], w1[1], w1[2], w1[3], j));
  return make_uint2(tr4(w0[0], w0[1], w0[2], w0[3], j), tr4(w0[4], w0[5], w0[6], w0[7], j));
}

template <int MT_>
DEV void front_slot(FSmem& S, u32* D, int slot, int nt, const FOut& o) {
  constexpr int G = 8 / MT_;
  const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, c0 = tid * 4;
  if (tid < 4) S.rcnt[tid] = tid == 0 ? (u32)(__ldcg(o.nfb + 2) != 0) : 0u;
  u32 v[MT_]; int sc[MT_];
#pragma unroll
  for (int t = 0; t < MT_; t++) v[t] = t < nt ? ldvol(D + t * (KC / 4) + tid) : 0u;
  {
    Spin sp;
    while (true) {
      u32 miss = 0;
#pragma unroll
      for (int t = 0; t < MT_; t++) miss |= (v[t] & 0x7f7f7f7fu) + 0x01010101u;
      if (!__any_sync(~0u, miss & 0x80808080u)) break;
      sp.tick();
#pragma unroll
      for (int t = 0; t < MT_; t++) v[t] = t < nt ? ldvol(D + t * (KC / 4) + tid) : 0u;
    }
  }
#pragma unroll
  for (int t = 0; t < MT_; t++) {
    sc[t] = unscale(v[t], lane);
    v[t] &= 0x7f7f7f7fu;
    if (t < nt) D[t * (KC / 4) + tid] = 0xffffffffu;
    u32 m = __reduce_max_sync(~0u, (u32)sc[t]);
    if (lane == 0) S.wmax[w][t] = m;
  }
  __syncthreads();
  int top[MT_];
#pragma unroll
  for (int t = 0; t < MT_; t++) top[t] = __reduce_max_sync(~0u, S.wmax[lane][t]);

  uint2 rec[4], trc[4];
  u32 live = 0, tlive = 0;
  u32 w0[8], w1[8], any = 0, rare = 0;
#pragma unroll
  for (int t = 0; t < MT_; t++) {
    any |= v[t];
    // keep column scale * weight scale well inside the FP32 normal range
    if (v[t] && (top[t] < 64 || top[t] > 190)) S.rcnt[0] = 1;
  }
#pragma unroll
  for (int t = 0; t < 8; t++) { w0[t] = 0; w1[t] = 0; }
  if (any) {
#pragma unroll
    for (int t = 0; t < MT_; t++) {
      const int delta = top[t] - sc[t];
      if (v[t]) {
        if (delta <= 11) split(v[t], delta, w0[t], w1[t]);
        else rare |= split_slow(v[t], delta, w0[t], w1[t]);
      }
    }
#pragma unroll
    for (int j = 0; j < 4; j++) {
      rec[j] = gather4<MT_>(w0, w1, j);
      if (MT_ == 8) trc[j] = gather4<8>(w1, w1, j);
    }
    if (rare) {
      for (int j = 0; j < 4; j++) if ((rare >> (8 * j + 7)) & 1) {
        uint2 rr[4] = {{0, 0}, {0, 0}, {0, 0}, {0, 0}};
        u32 has = 0;
#pragma unroll
        for (int t = 0; t < MT_; t++) {
          u32 c = (v[t] >> (8 * j)) & 0xff;
          if (c) {
            u32 e = enc1(c, top[t] - sc[t]);
            int p = e >> 8;
            if (p < 2) continue;
            if (p > 3) { S.rcnt[0] = 1; continue; }
            int kp = p / G, col = t + MT_ * (p % G);
            has |= 1u << kp;
#pragma unroll
            for (int k = 0; k < 4; k++) if (k == kp) put(rr[k], col, e);
          }
        }
        if (MT_ == 2) {
#pragma unroll
          for (int jj = 0; jj < 4; jj++) if (jj == j) rec[jj].y = rr[0].y;
        } else {
#pragma unroll
          for (int k = 1; k < 4; k++) if ((has >> k) & 1) {
            u32 i = atomicAdd(&S.rcnt[k], 1u);
            if (i < RCAP) { S.rrec[k - 1][i] = rr[k]; S.rix[k - 1][i] = c0 + j; }
          }
        }
      }
    }
#pragma unroll
    for (int j = 0; j < 4; j++) {
      if (rec[j].x | rec[j].y) live |= 1u << j;
      if (MT_ == 8 && (trc[j].x | trc[j].y)) tlive |= 1u << j;
    }
  }
  const u32 cnt = __popc(live) | (__popc(tlive) << 16);
  const u32 inc = wscan(cnt, lane);
  if (lane == 31) S.wcnt[w] = inc;
  __syncthreads();
  const u32 a = S.wcnt[lane], x = wscan(a, lane);
  const u32 tot = __shfl_sync(~0u, x, 31), base = __shfl_sync(~0u, x - a, w) + inc - cnt;
  int n[4] = {(int)(tot & 0xffff), MT_ == 8 ? (int)(tot >> 16) : (int)S.rcnt[1], (int)S.rcnt[2], (int)S.rcnt[3]};
  int off[5]; off[0] = 0;
  off[1] = max(1, (n[0] + 31) >> 5);
#pragma unroll
  for (int k = 1; k < 4; k++) off[k + 1] = off[k] + ((n[k] + 31) >> 5);
  const int nst = (off[4] * 32 + KS - 1) / KS;
  u8* O = o.act + (size_t)slot * CAPK * 8;
  if (S.rcnt[0] || n[1] > (MT_ == 8 ? TCAP : RCAP) || n[2] > RCAP || n[3] > RCAP || nst > CAPS) {
    // Exact fallback: keep the raw slot for w2's SIMT path.
#pragma unroll
    for (int t = 0; t < MT_; t++) if (t < nt) {
      ((u32*)O)[t * (KC / 4) + tid] = v[t];
      if ((tid & 7) == 0) O[8 * KC + t * (KC / 32) + (tid >> 3)] = sc[t];
    }
    if (tid == 0) {
      o.hdr[slot] = Hdr{0, -1, 0, 0};
      const int total = atomicAdd(o.nfb + 1, 1) + 1;
      int* mon = *(int* const*)(o.nfb + 4);  // optional host mirror
      if (mon) *(volatile int*)mon = total;
    }
    return;
  }
  {
    int pos = base & 0xffff, tp = base >> 16;
#pragma unroll
    for (int j = 0; j < 4; j++) {
      if ((live >> j) & 1) { S.rec[pos] = rec[j]; S.ix[pos] = c0 + j; pos++; }
      if (MT_ == 8 && ((tlive >> j) & 1)) { S.trec[tp] = trc[j]; S.tix[tp] = c0 + j; tp++; }
    }
  }
  if (tid == 0) o.hdr[slot] = Hdr{nst, off[1], off[2], off[3]};
  if (w == FNW - 1 && lane < 8) {
    int tp = 0;
#pragma unroll
    for (int t = 0; t < MT_; t++) if (t == lane) tp = top[t];
    o.cs[slot * 8 + lane] = lane < nt ? __uint_as_float((u32)tp << 23) : 0.f;
  }
  __syncthreads();
  u16* I = o.idx + (size_t)slot * CAPK;
  const u16 fill = n[0] ? S.ix[0] : 0;
  for (int g = tid; g < nst * KS / 4; g += FNT) {
    const int q = g * 4, st = q >> 5;
    int lq = q, ln = n[0]; const uint2* R = S.rec; const u16* X = S.ix;
    if (st >= off[1]) {
      if (st < off[2]) { lq = q - off[1] * 32; ln = n[1]; if (MT_ == 8) { R = S.trec; X = S.tix; } else { R = S.rrec[0]; X = S.rix[0]; } }
      else if (st < off[3]) { lq = q - off[2] * 32; ln = n[2]; R = S.rrec[1]; X = S.rix[1]; }
      else { lq = q - off[3] * 32; ln = n[3]; R = S.rrec[2]; X = S.rix[2]; }
    }
    uint2 e[4]; u32 ii[4];
#pragma unroll
    for (int j = 0; j < 4; j++) {
      if (lq + j < ln) { e[j] = R[lq + j]; ii[j] = X[lq + j]; } else { e[j] = make_uint2(0, 0); ii[j] = fill; }
    }
    *(uint2*)(I + q) = make_uint2(ii[0] | (ii[1] << 16), ii[2] | (ii[3] << 16));
    u8* ob = O + st * 256 + ((q >> 4) & 1) * 128 + (q & 15);
#pragma unroll
    for (int c = 0; c < 4; c++) *(u32*)(ob + c * 16) = tr4(e[0].x, e[1].x, e[2].x, e[3].x, c);
#pragma unroll
    for (int c = 0; c < 4; c++) *(u32*)(ob + (c + 4) * 16) = tr4(e[0].y, e[1].y, e[2].y, e[3].y, c);
  }
}
}  // namespace k1
