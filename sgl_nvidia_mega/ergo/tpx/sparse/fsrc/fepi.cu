// Entries spliced into the FC1 kernel.
#include "fenc.cuh"
using namespace fk;
// All 128 epilogue threads call this after storing one 128-channel job; the fourth job of a slot encodes.
extern "C" __device__ void fk_epi(unsigned long long prm, unsigned long long d, unsigned long long s,
                                  unsigned long long lim, unsigned smem, int slot) {
  unsigned long long gs; asm("cvta.shared.u64 %0, %1;" : "=l"(gs) : "l"((unsigned long long)smem));
  ESmem& S = *(ESmem*)gs;
  const int tid = threadIdx.x & 127;
  const EParams P = *(const EParams*)prm;
  const int cur = __ldcg((const int*)(prm + RINGOFF));
  const int nt = ((const int*)lim)[slot] - slot * 8;
  const bool force = P.nfb && P.nfb[2];
  ebar();
  if (tid == 0) {
    u32* c = (u32*)(prm + TICKOFF) + slot; u32 o;
    asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;" : "=r"(o) : "l"(c) : "memory");
    S.misc[0] = o == 3;
    if (o == 3) *c = 0;
  }
  ebar();
  if (S.misc[0]) encode(S, P, (const u8*)d, (const u8*)s, nt, force, cur, slot, tid);
  ebar();
}
// One otherwise idle warp per CTA re-arms the previous call's buffer.
extern "C" __device__ void fk_clr(unsigned long long prm, int on) {
  if (!on) return;
  const EParams P = *(const EParams*)prm;
  const int2 r = __ldcg((const int2*)(prm + RINGOFF));
  clear_frags(P.loc + rprev(r.x) * P.sstride, 0, r.y * NFR, blockIdx.x, gridDim.x);
}
