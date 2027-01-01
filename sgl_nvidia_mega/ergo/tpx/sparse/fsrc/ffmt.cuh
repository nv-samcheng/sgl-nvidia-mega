// Fragment format shared by the producer-side encoder and the direct W2 consumer .
//
// Each rank encodes its 512 FC1 channels of every 8-token slot into a "fragment" and multicasts it.
// Mailbox: NRING buffers, each uint2 hdr[FMAXS][8] then uint4 rec[nslots][8][FCAP]. Empty words are 0xFFFFFFFF.
// Buffers rotate once per call. The buffer of the previous call is re-armed during the current call, off the
// critical path. No rank can start call j+2 (= the next use of buffer j-1) before this rank has taken part in
// the cross-rank combine of call j+1, so that buffer is quiescent throughout call j.
//
// A record holds 16 e4m3 magnitudes, one per MMA column. The 9-bit channel inside the fragment rides in
// the sign bits: bits 0-3 in word x, 4-7 in word y, bit 8 in byte 0 of word z.
// value = e4m3(code) * 2^(anchor-127) * 2^(-14*w). With r = 8*(f-(anchor-s))+m (f normalized):
//   w = 0 for r in [8,126]; w > 0 for r in [8-112w, 119-112w]; w = -1 for [127,231]; w = -2 for [232,343].
// Fold f: width 8>>f tokens, G = 2<<f column groups. Column = t + width*group.
// Lists (K passes), in K order. Supported windows [-2,5]; anything else sends the fragment raw.
#pragma once
typedef unsigned int u32;
typedef unsigned long long u64;
typedef unsigned short u16;
typedef unsigned char u8;
#ifndef FDEV
#define FDEV __device__ __forceinline__
#endif
#define FHD __host__ __device__ constexpr

namespace fk {
constexpr int NRING = 3;
// Local ring state: x = buffer of this call, y = slots used by the previous call, z = arrivals.
FHD int rprev(int c) { return c ? c - 1 : NRING - 1; }
FHD int rnext(int c) { return c == NRING - 1 ? 0 : c + 1; }
constexpr int FWIN = 14, FCH = 512, NFR = 8, FMAXS = 512;
#ifndef FK_CAP
#define FK_CAP 640
#endif
constexpr int FCAP = FK_CAP;                 // records per fragment
constexpr int FWLO = -2, FWHI = 5;
constexpr int HDRB = FMAXS * NFR * 8;        // header bytes per stage
constexpr int RAWR = 8 * FCH / 16;           // records used by a raw fragment: [8][512] bytes, k1 mailbox coding
static_assert(FCAP >= RAWR && FCAP >= 512, "FCAP");

FHD int fold_of(int nt) { return nt <= 2 ? 2 : nt <= 4 ? 1 : 0; }
// first window of list l in fold f
FHD int lbase(int f, int l) {
  return f == 0 ? (l == 0 ? 0 : l == 1 ? 2 : l == 2 ? -2 : 4)
       : f == 1 ? (l == 0 ? 0 : l == 1 ? 4 : l == 2 ? -4 : 8)
       : (l == 0 ? -2 : 6 + 8 * l);
}
FHD int list_of(int f, int w) {  // w in [FWLO, FWHI]
  return f == 0 ? (w < 0 ? 2 : w < 2 ? 0 : w < 4 ? 1 : 3) : f == 1 ? (w < 0 ? 2 : w < 4 ? 0 : 1) : 0;
}

// header: x = c0 | c1<<16, y = c2 | c3<<16 | raw<<15. Counts <= 1023 each; sums over 8 fragments < 32768.
FDEV int hc(uint2 h, int l) { return ((l < 2 ? h.x : h.y) >> (16 * (l & 1))) & 0x7fff; }
FDEV bool hraw(uint2 h) { return (h.y >> 15) & 1; }

FDEV u32 spread4(u32 n) { return ((n & 15u) * 0x10204080u) & 0x80808080u; }
FDEV u32 gather4b(u32 w) { return (((w >> 7) & 0x01010101u) * 0x01020408u) >> 24; }
FDEV uint4 tagrec(uint4 r, u32 ch) { r.x |= spread4(ch); r.y |= spread4(ch >> 4); r.z |= (ch >> 8) << 7; return r; }
FDEV u32 recch(uint4 r) { return gather4b(r.x) | (gather4b(r.y) << 4) | (((r.z >> 7) & 1) << 8); }
FDEV uint4 untag(uint4 r) { return make_uint4(r.x & 0x7f7f7f7fu, r.y & 0x7f7f7f7fu, r.z & 0x7f7f7f7fu, r.w); }
FDEV int hlen(uint2 h) { return hraw(h) ? (int)(h.y & 0xff) * 32 : (int)((h.x & 0xffff) + (h.x >> 16) + (h.y & 0xffff) + (h.y >> 16)); }

// Re-arm fragments [f0, f1) with warp w0 of nw. A warp loads CG headers at once.
FDEV void clear_frags(u8* box, int f0, int f1, int w0, int nw) {
  constexpr int CG = 4;
  const int lane = threadIdx.x & 31;
  for (int b = f0 + w0 * CG; b < f1; b += nw * CG) {
    const int cnt = min(CG, f1 - b);
    int n = 0;
    if (lane < cnt) { n = hlen(__ldcg((const uint2*)box + b + lane)); ((uint2*)box)[b + lane] = make_uint2(~0u, ~0u); }
#pragma unroll
    for (int j = 0; j < CG; j++) {
      const int nj = __shfl_sync(~0u, n, j);
      uint4* R = (uint4*)(box + HDRB) + (size_t)(b + j) * FCAP;
      for (int i = lane; i < nj; i += 32) R[i] = make_uint4(~0u, ~0u, ~0u, ~0u);
    }
  }
}
}
