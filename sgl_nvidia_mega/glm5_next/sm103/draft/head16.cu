// SPDX-License-Identifier: Apache-2.0
// GLM-5.3 Flash TP16. One warp per 16 output rows. Restore all BF16 bits
// in registers before each HMMA step. K order is the same as TGV tactic 1.
// The caller supplies the ordinary draft logits to H98 or the ordinary shard selector.
using U32 = unsigned;
constexpr int kGroups = 16;
constexpr int kTiles = 9680 / 16;
#ifndef HEAD_WARPS
#define HEAD_WARPS 4
#endif
constexpr int kWarps = HEAD_WARPS;
static_assert(kWarps >= 1 && kWarps <= 10);

__device__ __forceinline__ uint4 read_weight(const uint4* ptr) {
  uint4 a;
  asm volatile("ld.global.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(a.x), "=r"(a.y), "=r"(a.z), "=r"(a.w) : "l"(ptr));
  return a;
}

__device__ __forceinline__ U32 decode(U32 pair) {
  return (pair & 0x8fff8fffu) + 0x2e802e80u;
}

// Each fragment of the extra 3 steps takes 3 bits each from four steps
// and both sign bits from a fifth source. The two BF16s in a word never
// carry bits into one another.
__device__ __forceinline__ U32 high(U32 a, U32 b, U32 c, U32 d, U32 signs, int n) {
  const U32 u = ((a >> 12) & 0x00070007u) | ((b >> 9) & 0x00380038u)
              | ((c >> 6) & 0x01c001c0u) | ((d >> 3) & 0x0e000e00u)
              | ((signs << (3 - n)) & 0x80008000u);
  return u + 0x2e802e80u;
}

__device__ __forceinline__ uint4 high4(uint4 a, uint4 b, uint4 c, uint4 d, uint4 signs, int n) {
  return {high(a.x,b.x,c.x,d.x,signs.x,n), high(a.y,b.y,c.y,d.y,signs.y,n),
          high(a.z,b.z,c.z,d.z,signs.z,n), high(a.w,b.w,c.w,d.w,signs.w,n)};
}

__device__ __forceinline__ void consume(uint4 a, U32 b0, U32 b1, float (&z)[4]) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
               "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(z[0]), "+f"(z[1]), "+f"(z[2]), "+f"(z[3])
               : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
}

__device__ __forceinline__ int offset(int tile, int g, int j) {
  // Walk adjacent vocabulary tiles in each of the first 12 planes.
  // Plane 12 is accessed in tile-major order to supply the sign bits.
  if (j == 12) return (12 * kTiles * kGroups + tile * kGroups + g) * 32;
  return ((j * kGroups + g) * kTiles + tile) * 32;
}

extern "C" __global__ void __launch_bounds__(HEAD_WARPS * 32)
glm_draft_shuffle_16(const uint4* __restrict__ packed, const U32* __restrict__ x, unsigned short* out) {
  int lane = threadIdx.x % 32;
  // All warps follow PDL. The last CTA may have surplus warps.
  const int logical = blockIdx.x * kWarps + threadIdx.x / 32;
  const int tile = (kTiles % kWarps == 0) ? logical : min(logical, kTiles - 1);
  const uint4* w = packed + lane;
  const U32* b = x + (lane % 4);
  float z[4] = {};
  uint4 a[13];
  // Packed weights are immutable and independent of the preceding kernel.
  #pragma unroll
  for (int i = 0; i < 13; ++i) a[i] = read_weight(w + offset(tile,0,i));
  asm volatile("griddepcontrol.wait;" ::: "memory");
  #pragma unroll 1
  for (int g = 0; g < kGroups; ++g) {
    // Load each group of 256 BF16 activations once per warp. At a given
    // K step lanes 4*r..4*r+3 source the same four pairs for all eight rows.
    U32 cached[2][2];
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
      int k = (g * 2 + i) * 64 + (lane / 4) * 8;
      cached[i][0] = b[k];
      cached[i][1] = b[k + 4];
    }
    uint4 extra[3];
    #pragma unroll
    for (int j = 0; j < 3; ++j) {
      int t = 4*j;
      extra[j] = high4(a[t],a[t+1],a[t+2],a[t+3],a[12],j);
    }
    #pragma unroll
    for (int j = 0; j < 13; ++j) {
      uint4 v = a[j];
      if (g+1 < kGroups) a[j] = read_weight(w + offset(tile,g+1,j));
      const int step = j;
      const int src = (step % 8) * 4 + lane % 4;
      const U32 b0 = __shfl_sync(0xffffffffu, cached[step / 8][0], src);
      const U32 b1 = __shfl_sync(0xffffffffu, cached[step / 8][1], src);
      consume({decode(v.x),decode(v.y),decode(v.z),decode(v.w)},b0,b1,z);
    }
    #pragma unroll
    for (int j = 0; j < 3; ++j) {
      const int step = 13+j;
      const int src = (step % 8) * 4 + lane % 4;
      const U32 b0 = __shfl_sync(0xffffffffu, cached[step / 8][0], src);
      const U32 b1 = __shfl_sync(0xffffffffu, cached[step / 8][1], src);
      consume(extra[j],b0,b1,z);
    }
  }
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  if ((lane % 4) == 0 && (kTiles % kWarps == 0 || logical < kTiles)) {
    const int row = tile * 16 + lane/4;
    U32 pair;
    asm("cvt.rn.bf16x2.f32 %0,%1,%2;" : "=r"(pair) : "f"(z[2]), "f"(z[0]));
    out[row] = pair;
    out[row+8] = pair >> 16;
  }
}
