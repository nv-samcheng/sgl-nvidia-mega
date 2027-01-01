// C entry points for the fragment path.
#define FK_SYNC 1
#include "fenc.cuh"
#include "fw2.cuh"
using namespace fk;

// Standalone encoder (testing). grid (slots, nfrag); fragment p.frag + blockIdx.y.
struct PArgs { const u8* d; const u8* s; long long dstride, sstride; const int* nsl; const int* lim; const int* ring; EParams p; };
__global__ void __launch_bounds__(128) fenc_k(const __grid_constant__ PArgs a) {
  __shared__ ESmem S;
  const int slot = blockIdx.x;
  if (slot >= a.nsl[0]) return;
  EParams p = a.p; p.frag += blockIdx.y;
  encode(S, p, a.d + blockIdx.y * a.dstride, a.s + blockIdx.y * a.sstride, a.lim[slot] - slot * 8, p.nfb && p.nfb[2],
         a.ring ? a.ring[0] : 0, slot, threadIdx.x);
}
// Test helper: re-arm buffer 0 (ring == null) or the previous call's buffer.
__global__ void __launch_bounds__(256) fclr_k(u8* box, long long sstride, const int* ring, const int* nsl) {
  if (ring) clear_frags(box + rprev(ring[0]) * sstride, 0, ring[1] * NFR, blockIdx.x * 8 + (threadIdx.x >> 5), gridDim.x * 8);
  else clear_frags(box, 0, __ldcg(nsl) * NFR, blockIdx.x * 8 + (threadIdx.x >> 5), gridDim.x * 8);
}
extern "C" {
int fk_info(int i) { const int v[] = {sizeof(EParams), sizeof(PArgs), sizeof(FArgs2), sizeof(ESmem), FCAP, HDRB, FMAXS, TICKOFF, RINGOFF, NRING}; return v[i]; }
int fk_init() { return cudaFuncSetAttribute(fw2_k, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEMB); }
int fk_enc(const PArgs* a, int n, int nf, void* st) { fenc_k<<<dim3(n, nf), 128, 0, (cudaStream_t)st>>>(*a); return cudaGetLastError(); }
int fk_w2(const FArgs2* a, int grid, void* st) {
  if ((MAXI - 2) * grid <= NTILE * FMAXS) return (int)cudaErrorInvalidValue;
  if (a->flags & FW_PDL) {
    cudaLaunchConfig_t cfg = {};
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.gridDim = dim3(grid); cfg.blockDim = dim3(NTHR); cfg.dynamicSmemBytes = SMEMB; cfg.stream = (cudaStream_t)st;
    cfg.attrs = at; cfg.numAttrs = 1;
    return cudaLaunchKernelEx(&cfg, fw2_k, *a);
  }
  fw2_k<<<grid, NTHR, SMEMB, (cudaStream_t)st>>>(*a); return cudaGetLastError();
}
int fk_clear(void* box, long long ss, const void* stage, const void* nsl, int grid, void* st) {
  fclr_k<<<grid, 256, 0, (cudaStream_t)st>>>((u8*)box, ss, (const int*)stage, (const int*)nsl); return cudaGetLastError();
}
}
