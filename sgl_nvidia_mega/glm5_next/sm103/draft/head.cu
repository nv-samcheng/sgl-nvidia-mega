// SPDX-License-Identifier: Apache-2.0
// BF16 SM103 TP4 draft head. An HMMA warp consumes 16 vocabulary rows,
// with 12 or 13 packed weight loads per 16 HMMA steps. K order is unchanged.
using U32 = unsigned;
constexpr int kGroups = 16;
constexpr int kTiles = 38720 / 16;
#ifndef HEAD_WARPS
#define HEAD_WARPS 4
#endif
#ifndef TILE_GROUP
#define TILE_GROUP 1
#endif
#ifndef BATCH
#define BATCH 1
#endif
constexpr int kWarps = HEAD_WARPS;
static_assert(kTiles % kWarps == 0);
static_assert(BATCH == 1);

__device__ __forceinline__ uint4 read_weight(const uint4* ptr) {
  uint4 a;
  asm volatile("ld.global.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(a.x), "=r"(a.y), "=r"(a.z), "=r"(a.w)
               : "l"(ptr));
  return a;
}

template <bool wide>
__device__ __forceinline__ U32 decode(U32 pair) {
  constexpr U32 mask = wide ? 0x8fff8fffu : 0x87ff87ffu;
  constexpr U32 bias = wide ? 0x2e802e80u : 0x36003600u;
  return (pair & mask) + bias;
}

template <bool wide>
__device__ __forceinline__ U32 high(U32 a, U32 b, U32 c, U32 d, U32 signs,
                                    int n) {
  if constexpr (wide) {
    const U32 u = ((a >> 12) & 0x00070007u) | ((b >> 9) & 0x00380038u) |
                  ((c >> 6) & 0x01c001c0u) | ((d >> 3) & 0x0e000e00u) |
                  ((signs << (3 - n)) & 0x80008000u);
    return u + 0x2e802e80u;
  }
  const U32 u = ((a >> 11) & 0x000f000fu) | ((b >> 7) & 0x00f000f0u) |
                ((c >> 3) & 0x07000700u) | ((c << 1) & 0x80008000u);
  return u + 0x36003600u;
}

template <bool wide>
__device__ __forceinline__ uint4 high4(const uint4* a, int n) {
  constexpr int parts = wide ? 4 : 3;
  uint4 u = a[n * parts], v = a[n * parts + 1], w = a[n * parts + 2], d = {},
        s = {};
  if constexpr (wide) {
    d = a[n * parts + 3];
    s = a[12];
  }
  return {high<wide>(u.x, v.x, w.x, d.x, s.x, n),
          high<wide>(u.y, v.y, w.y, d.y, s.y, n),
          high<wide>(u.z, v.z, w.z, d.z, s.z, n),
          high<wide>(u.w, v.w, w.w, d.w, s.w, n)};
}

__device__ __forceinline__ void consume(uint4 a, U32 b0, U32 b1,
                                        float (&z)[4]) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(z[0]), "+f"(z[1]), "+f"(z[2]), "+f"(z[3])
      : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
}

template <bool wide>
__device__ __forceinline__ int offset(int tile, int g, int j, int nw) {
  // Consecutive K steps occupy one aligned 32-byte pair per lane.
  if (j == 12) return (12 * kTiles * 16 + tile * 16 + g) * 32;
  return (((j / 2) * kGroups + g) * kTiles + tile) * 64 + j % 2;
}

__device__ __forceinline__ void read_pair(const uint4* p, uint4& a, uint4& b) {
  asm volatile("ld.global.L1::no_allocate.L2::evict_first.v8.b32 "
               "{%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
               : "=r"(a.x), "=r"(a.y), "=r"(a.z), "=r"(a.w),
                 "=r"(b.x), "=r"(b.y), "=r"(b.z), "=r"(b.w)
               : "l"(p));
}

template <bool wide>
__device__ __forceinline__ void project(int tile, int nw, const uint4* w,
                                        const U32* b, float (&z)[4]) {
  constexpr int planes = wide ? 13 : 12;
  uint4 a[planes];
  const uint4* pairs = w + threadIdx.x % 32;
#pragma unroll
  for (int j = 0; j < 12; j += 2)
    read_pair(pairs + offset<wide>(tile, 0, j, nw), a[j], a[j + 1]);
  if constexpr (wide) a[12] = read_weight(w + offset<wide>(tile, 0, 12, nw));
  asm volatile("griddepcontrol.wait;" ::: "memory");
#pragma unroll 1
  for (int g = 0; g < kGroups; ++g) {
    const int lane = threadIdx.x % 32;
    // Load each group of 256 BF16 activations once per warp. At a given
    // K step lanes 4*r..4*r+3 source the same four pairs for all eight rows.
    U32 cached[2][2];
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
      int k = (g * 2 + i) * 64 + (lane / 4) * 8;
      cached[i][0] = b[k];
      cached[i][1] = b[k + 4];
    }
    uint4 extra[16 - planes];
#pragma unroll
    for (int j = 0; j < 16 - planes; ++j) extra[j] = high4<wide>(a, j);
#pragma unroll
    for (int j = 0; j < planes; ++j) {
      uint4 v = a[j];
      if (g + 1 < kGroups) {
        // Only after consuming the second fragment may we reuse both registers.
        if (j & 1)
          read_pair(pairs + offset<wide>(tile, g + 1, j - 1, nw), a[j - 1], a[j]);
        if (j == 12) a[j] = read_weight(w + offset<wide>(tile, g + 1, j, nw));
      }
      const int step = j;
      const int src = (step % 8) * 4 + lane % 4;
      const U32 b0 = __shfl_sync(0xffffffffu, cached[step / 8][0], src);
      const U32 b1 = __shfl_sync(0xffffffffu, cached[step / 8][1], src);
      consume({decode<wide>(v.x), decode<wide>(v.y), decode<wide>(v.z),
               decode<wide>(v.w)},
              b0, b1, z);
    }
#pragma unroll
    for (int j = 0; j < 16 - planes; ++j) {
      const int step = planes + j;
      const int src = (step % 8) * 4 + lane % 4;
      const U32 b0 = __shfl_sync(0xffffffffu, cached[step / 8][0], src);
      const U32 b1 = __shfl_sync(0xffffffffu, cached[step / 8][1], src);
      consume(extra[j], b0, b1, z);
    }
  }
}

extern "C" __global__ void __launch_bounds__(HEAD_WARPS * 32)
    glm_draft_mixed_v8ev1(const uint4* __restrict__ packed,
                      const U32* __restrict__ x, unsigned short* out,
                      const int* order, int nw) {
  int lane = threadIdx.x % 32;
  int tile = blockIdx.x * kWarps + threadIdx.x / 32;
  const uint4* w = packed + lane;
  const U32* b = x + ((lane / 4) % BATCH) * 2048 + lane % 4;
  float z[4] = {};
  if (tile < nw)
    project<true>(tile, nw, w, b, z);
  else
    project<false>(tile, nw, w, b, z);

  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#pragma unroll
  for (int t = 0; t < 2; ++t) {
    const int column = 2 * (lane % 4) + t;
    if (column >= BATCH) continue;
    int row = tile * 16 + lane / 4;
    U32 pair;
    asm("cvt.rn.bf16x2.f32 %0,%1,%2;" : "=r"(pair) : "f"(z[2 + t]), "f"(z[t]));
    out[column * 38720 + order[row]] = pair;
    out[column * 38720 + order[row + 8]] = pair >> 16;
  }
}
