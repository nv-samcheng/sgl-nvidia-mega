// SPDX-License-Identifier: Apache-2.0
#if GLM53_C1_TP >= 8
// GLM-5.3 Flash TP4. One warp per 16 output rows. Restore all BF16 bits
// in registers before each HMMA step. K order is the same as TGV tactic 1.
// The caller supplies the ordinary draft logits to H98 or the TP4 selector.
#else
// BF16 SM103 TP4 draft head. An HMMA warp consumes 16 vocabulary rows,
// with 12 or 13 packed weight loads per 16 HMMA steps. K order is unchanged.
#endif  // GLM53_C1_TP
using U32 = unsigned;
constexpr int kGroups = 16;
constexpr int kTiles = 38720 / 16;
#ifndef HEAD_WARPS
#define HEAD_WARPS 4
#endif
#if GLM53_C1_TP <= 4
#ifndef TILE_GROUP
#define TILE_GROUP 1
#endif
#ifndef BATCH
#define BATCH 1
#endif
#endif  // GLM53_C1_TP
constexpr int kWarps = HEAD_WARPS;
#if GLM53_C1_TP == 4
static_assert(kTiles % kWarps == 0);
static_assert(BATCH == 1);
#elif GLM53_C1_TP == 0
static_assert(kTiles % kWarps == 0);
static_assert(BATCH >= 1 && BATCH <= 8);
#else
static_assert((38720 / 16) % kWarps == 0);
#endif  // GLM53_C1_TP

__device__ __forceinline__ uint4 read_weight(const uint4* ptr) {
  uint4 a;
  asm volatile("ld.global.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
#if GLM53_C1_TP >= 8
               : "=r"(a.x), "=r"(a.y), "=r"(a.z), "=r"(a.w) : "l"(ptr));
#else
               : "=r"(a.x), "=r"(a.y), "=r"(a.z), "=r"(a.w)
               : "l"(ptr));
#endif  // GLM53_C1_TP
  return a;
}

#if GLM53_C1_TP <= 4
template <bool wide>
#endif  // GLM53_C1_TP
__device__ __forceinline__ U32 decode(U32 pair) {
#if GLM53_C1_TP >= 8
  return (pair & 0x8fff8fffu) + 0x2e802e80u;
#else
  constexpr U32 mask = wide ? 0x8fff8fffu : 0x87ff87ffu;
  constexpr U32 bias = wide ? 0x2e802e80u : 0x36003600u;
  return (pair & mask) + bias;
#endif  // GLM53_C1_TP
}

#if GLM53_C1_TP >= 8
// Each fragment of the extra 3 steps takes 3 bits each from four steps
// and both sign bits from a fifth source. The two BF16s in a word never
// carry bits into one another.
__device__ __forceinline__ U32 high(U32 a, U32 b, U32 c, U32 d, U32 signs, int n) {
  const U32 u = ((a >> 12) & 0x00070007u) | ((b >> 9) & 0x00380038u)
              | ((c >> 6) & 0x01c001c0u) | ((d >> 3) & 0x0e000e00u)
              | ((signs << (3 - n)) & 0x80008000u);
  return u + 0x2e802e80u;
#else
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
#endif  // GLM53_C1_TP
}

#if GLM53_C1_TP >= 8
__device__ __forceinline__ uint4 high4(uint4 a, uint4 b, uint4 c, uint4 d, uint4 signs, int n) {
  return {high(a.x,b.x,c.x,d.x,signs.x,n), high(a.y,b.y,c.y,d.y,signs.y,n),
          high(a.z,b.z,c.z,d.z,signs.z,n), high(a.w,b.w,c.w,d.w,signs.w,n)};
#else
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
#endif  // GLM53_C1_TP
}

#if GLM53_C1_TP >= 8
__device__ __forceinline__ void consume(uint4 a, U32 b0, U32 b1, float (&z)[4]) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
               "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(z[0]), "+f"(z[1]), "+f"(z[2]), "+f"(z[3])
               : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
#else
__device__ __forceinline__ void consume(uint4 a, U32 b0, U32 b1,
                                        float (&z)[4]) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(z[0]), "+f"(z[1]), "+f"(z[2]), "+f"(z[3])
      : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
#endif  // GLM53_C1_TP
}

#if GLM53_C1_TP == 4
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
#elif GLM53_C1_TP == 0
template <bool wide>
__device__ __forceinline__ int offset(int tile, int g, int j, int nw) {
  // All 12 base planes are cached equally. Tail only serves wide tiles.
  if (j == 12) return (12 * kTiles * 16 + tile * 16 + g) * 32;
  int count = kTiles, base = 0;

  return (base + (j * count + tile / TILE_GROUP * TILE_GROUP) * 16 +
          g * TILE_GROUP + tile % TILE_GROUP) *
         32;
}

template <bool wide>
__device__ __forceinline__ void project(int tile, int nw, const uint4* w,
                                        const U32* b, float (&z)[4]) {
  constexpr int planes = wide ? 13 : 12;
  uint4 a[planes];
#pragma unroll
  for (int i = 0; i < planes; ++i)
    a[i] = read_weight(w + offset<wide>(tile, 0, i, nw));
  asm volatile("griddepcontrol.wait;" ::: "memory");
#pragma unroll 1
  for (int g = 0; g < kGroups; ++g) {
    uint4 extra[16 - planes];
#pragma unroll
    for (int j = 0; j < 16 - planes; ++j) extra[j] = high4<wide>(a, j);
#pragma unroll
    for (int j = 0; j < planes; ++j) {
      uint4 v = a[j];
      if (g + 1 < kGroups)
        a[j] = read_weight(w + offset<wide>(tile, g + 1, j, nw));
      const int k = (g * 16 + j) * 8;
      consume({decode<wide>(v.x), decode<wide>(v.y), decode<wide>(v.z),
               decode<wide>(v.w)},
              b[k], b[k + 4], z);
    }
#pragma unroll
    for (int j = 0; j < 16 - planes; ++j) {
      const int k = (g * 16 + planes + j) * 8;
      consume(extra[j], b[k], b[k + 4], z);
    }
  }
#else
__device__ __forceinline__ int offset(int tile, int g, int j) {
  // Walk adjacent vocabulary tiles in each of the first 12 planes.
  // Plane 12 is accessed in tile-major order to supply the sign bits.
  if (j == 12) return (12 * kTiles * kGroups + tile * kGroups + g) * 32;
  return ((j * kGroups + g) * kTiles + tile) * 32;
#endif  // GLM53_C1_TP
}

extern "C" __global__ void __launch_bounds__(HEAD_WARPS * 32)
#if GLM53_C1_TP == 4
    glm_draft_mixed_v8ev1(const uint4* __restrict__ packed,
                      const U32* __restrict__ x, unsigned short* out,
                      const int* order, int nw) {
#elif GLM53_C1_TP == 0
    glm_draft_compact(const uint4* __restrict__ packed,
                      const U32* __restrict__ x, unsigned short* out,
                      const int* order, int nw) {
#else
glm_draft_shuffle(const uint4* __restrict__ packed, const U32* __restrict__ x, unsigned short* out) {
#endif  // GLM53_C1_TP
  int lane = threadIdx.x % 32;
  int tile = blockIdx.x * kWarps + threadIdx.x / 32;
  const uint4* w = packed + lane;
#if GLM53_C1_TP >= 8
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
#else
  const U32* b = x + ((lane / 4) % BATCH) * 2048 + lane % 4;
  float z[4] = {};
  if (tile < nw)
    project<true>(tile, nw, w, b, z);
  else
    project<false>(tile, nw, w, b, z);

#endif  // GLM53_C1_TP
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#if GLM53_C1_TP >= 8
  if ((lane % 4) == 0) {
    const int row = tile * 16 + lane/4;
    U32 pair;
    asm("cvt.rn.bf16x2.f32 %0,%1,%2;" : "=r"(pair) : "f"(z[2]), "f"(z[0]));
    out[row] = pair;
    out[row+8] = pair >> 16;
#else
#pragma unroll
  for (int t = 0; t < 2; ++t) {
    const int column = 2 * (lane % 4) + t;
    if (column >= BATCH) continue;
    int row = tile * 16 + lane / 4;
    U32 pair;
    asm("cvt.rn.bf16x2.f32 %0,%1,%2;" : "=r"(pair) : "f"(z[2 + t]), "f"(z[t]));
    out[column * 38720 + order[row]] = pair;
    out[column * 38720 + order[row + 8]] = pair >> 16;
#endif  // GLM53_C1_TP
  }
}
