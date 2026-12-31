// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
//
// H54: GLM-5.3-Flash MoE router GEMM + top-8 routing in one launch (one 16-CTA cluster), bit for bit
// the outputs of SGLang's tiny_gemm_bf16 (tensor-core tiny_mma_kernel, FP32 logits) followed by
// MoeRouteTop8_Flash (routing.py: sigmoid + correction bias, one group, top-8, normalized weights x
// routed scale, BF16-rounded).
//
// Logits. SGLang's schedule for the [288, 4096] router (_mma_schedule, read and checked at build):
// 4 warps x cluster 8 per 16-expert tile, 18 tiles, 32 K splits of 2 chunks of 64. A token's logit
// (expert e in tile T) is  sum_{r=0..7} ( ((p[r,0] + p[r,1]) + p[r,2]) + p[r,3] )  in rank order, where
// p[r,w] = chunk(2s) + chunk(2s + 1), s = 4r + w, and chunk(c) is one m16n8k16 accumulation over the 4
// k-steps of chunk c from zero (adapted from mma.cuh: tiny_mma_kernel and mma_chunk, Apache-2.0,
// SGLang Team). Here CTA c = (rank r = c & 7, tile half h = c >> 3) holds rank r's K range for tiles
// 9h..9h+8; warp j owns tile 9h + j/2 and splits 4r + 2(j&1) + {0, 1}: the same MMAs on the same
// registers (Blackwell 32-byte lane groups), the same FP32 adds in the same order, so the logits
// equal tiny_gemm's bitwise (checked at build against tiny_gemm_bf16).
//   * the weight slice (147 KB per CTA, 64 registers per thread) is loaded before griddepcontrol.wait;
//   * after the wait the CTA stages its x slice (M rows x 512 elements) in shared memory once;
//   * warps with splits {2,3} hand p[r,2], p[r,3] to their partner through shared memory; the partner
//     forms S[r] = ((p0 + p1) + p2) + p3 and the CTA st.async-pushes S[r] (FP32) of every real token n
//     into CTA n's inbox [rank][288] (one mbarrier per owner, 9216 bytes);
//   * owner CTA n (n < M <= 16) sums the 8 rank partials in rank order (tiny_gemm's cluster sum) and
//     warp 0 routes row n with routing.py's top8_rows_288 and PTX (sigmoid, key, weight), writing
//     ids [n, 8] (int32) and weights [n, 8] (FP32), and optionally the FP32 logits.
//
// PDL: dependents (the pre-routed MoE engine) are released right after this grid's own
// griddepcontrol.wait (the producer of x has completed), as MoeRouteTop8_Flash(trigger_after_wait):
// an engine that reads x before its own wait (H43 XPRE) stays correct; it reads ids/weights only
// after its wait (this grid complete).

#if GLM53_C1_TP != 0
// RR_GATE_WARP is an opt-in TP4 SM103 verification path. Each of nine
// warps keeps two partner warps' weights and all four of their FP32 splits.
// All other shapes keep the original 18-warp schedule.
#if RR_SHARED_ENABLE
#if GLM53_C1_TP == 8
#define RR_SHARED_PREFETCH 2
#define RR_SHARED_TILE 128
#define RR_SHARED_STRIDE 1
#else
#define RR_SHARED_PREFETCH 3
#define RR_SHARED_TILE 65536
#define RR_SHARED_STRIDE 1
#endif  // GLM53_C1_TP
#else
#define RR_SHARED_PREFETCH 0
#endif
#ifndef RR_GATE_V8
// 1 uses 32-byte loads and defers the cluster wait. 2 also releases PDL
// dependents immediately after the producer wait.
#define RR_GATE_V8 0
#endif
#ifndef RR_GATE_WARP
#define RR_GATE_WARP 0
#endif
#endif  // GLM53_C1_TP
#ifndef RR_MTILES
#define RR_MTILES 1
#endif
// RR_PROF (bench only): %globaltimer stamps per CTA into prof[cta * 8 + k] (thread 0; owner warp 0 for 6, 7)
#ifndef RR_PROF
#define RR_PROF 0
#endif
// RR_FAST_TOPK (default 1): the owner CTA folds the 8 rank partials, sigmoid and key on 9 warps (one 32-expert
// stripe each), then warp 0 selects with each lane's 9 keys pre-sorted (stable: key desc, stripe asc), so a round
// reads the lane's head instead of scanning 9; same winners in the same order as top8_rows_288.
#ifndef RR_FAST_TOPK
#define RR_FAST_TOPK 1
#endif
// TP4 verification only. The H54 runtime checks every served shape
// against the corresponding SGLang tiny_mma + route before graph capture.
#ifndef RR_VERIFY
#define RR_VERIFY 0
#endif
#if RR_PROF
#define RR_STAMP(k)                                                          \
  do {                                                                       \
    unsigned long long _t;                                                   \
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(_t));                   \
    if (prof != nullptr) prof[ClusterRank() * 8 + (k)] = _t;                 \
  } while (0)
#else
#define RR_STAMP(k) \
  do {              \
  } while (0)
#endif

namespace {

constexpr unsigned int kN = 288;
constexpr unsigned int kK = 4096;
constexpr unsigned int kTopK = 8;
constexpr unsigned int kWarpThreads = 32;
constexpr unsigned int kStockWarps = 4;
constexpr unsigned int kStockCluster = 8;
constexpr unsigned int kTileN = 16;
constexpr unsigned int kTiles = kN / kTileN;  // 18
constexpr unsigned int kChunkK = 64;
constexpr unsigned int kNumChunks = kK / kChunkK;                    // 64
constexpr unsigned int kNumSplits = kStockWarps * kStockCluster;     // 32
constexpr unsigned int kChunksPerSplit = kNumChunks / kNumSplits;    // 2
constexpr unsigned int kCtas = 16;                                   // cluster size
constexpr unsigned int kTilesPerCta = kTiles / 2;                    // 9
#if GLM53_C1_TP == 0
constexpr unsigned int kWarps = kTilesPerCta * 2;                    // 18
constexpr unsigned int kThreads = kWarps * kWarpThreads;             // 576
#else
constexpr unsigned int kWarps = kTilesPerCta * (RR_GATE_WARP ? 1 : 2);
constexpr unsigned int kThreads = kWarps * kWarpThreads;
#endif  // GLM53_C1_TP
constexpr unsigned int kMTiles = RR_MTILES;
constexpr unsigned int kTokens = kMTiles * 8;
constexpr unsigned int kSliceK = kK / kStockCluster;                 // 512 elements per rank
constexpr unsigned int kXStride = kSliceK + 8;                       // bf16 elements; +16 B per row
constexpr unsigned int kPerLane = kN / 32;                           // 9
constexpr unsigned int kInboxBytes = kStockCluster * kN * 4;         // 9216
constexpr unsigned int kHalfN = kTilesPerCta * kTileN;               // 144
constexpr unsigned int kVecPerToken = kHalfN / 4;                    // 36 float4 pushes per token

static_assert(kN % kTileN == 0 && kK % kChunkK == 0);
static_assert(kChunksPerSplit == 2, "SGLang's [288, 4096] schedule: 2 chunks per split");

// dynamic shared memory layout (bytes)
constexpr unsigned int kOffX = 0;
constexpr unsigned int kSizeX = kTokens * kXStride * 2;
constexpr unsigned int kOffP = (kOffX + kSizeX + 15) / 16 * 16;
constexpr unsigned int kSizeP = kTilesPerCta * 2 * kMTiles * 32 * 4 * 4;  // p2, p3 of the odd warps
constexpr unsigned int kOffS = kOffP + kSizeP;
#if GLM53_C1_TP != 0
#if RR_ROUTE_PRELOAD
// The partner barrier retires every s_x read before the CTA writes s_s.
// Four extra floats move each of the four adjacent token pairs eight banks apart.
constexpr unsigned int kStageStride = kHalfN + 4;
static_assert(kTokens * kStageStride * 4 <= kSizeX);
constexpr unsigned int kStage = kOffX;
#else
constexpr unsigned int kStageStride = kHalfN;
constexpr unsigned int kStage = kOffS;
#endif
#endif  // GLM53_C1_TP
constexpr unsigned int kSizeS = kTokens * kHalfN * 4;                     // S[r] per token, local tiles
constexpr unsigned int kOffIn = kOffS + kSizeS;
constexpr unsigned int kOffK = kOffIn + kInboxBytes;  // keys, then scores, [288] each (RR_FAST_TOPK)
constexpr unsigned int kSmemBytes = kOffK + 2 * kN * 4;

struct Words {
  unsigned int w[8];
};

__device__ __forceinline__ void LoadWords(Words& r, const unsigned short* p) {
  const uint4* q = reinterpret_cast<const uint4*>(p);
  const uint4 a = q[0];
  const uint4 b = q[1];
  r.w[0] = a.x, r.w[1] = a.y, r.w[2] = a.z, r.w[3] = a.w;
  r.w[4] = b.x, r.w[5] = b.y, r.w[6] = b.z, r.w[7] = b.w;
}
#if GLM53_C1_TP != 0

#if RR_ROUTE_PRELOAD
// Keep these reads of immutable router weights ahead of the producer wait.
// In the stock build ptxas can sink ordinary read-only loads past ACQBULK.
#if RR_GATE_WARP && RR_GATE_V8
__device__ __forceinline__ void PreloadAlignedWeights(Words& r, const unsigned short* p) {
  asm volatile("ld.global.v8.u32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
               : "=r"(r.w[0]), "=r"(r.w[1]), "=r"(r.w[2]), "=r"(r.w[3]),
                 "=r"(r.w[4]), "=r"(r.w[5]), "=r"(r.w[6]), "=r"(r.w[7])
               : "l"(p) : "memory");
}
#endif
__device__ __forceinline__ void PreloadWeights(Words& r, const unsigned short* p) {
  asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(r.w[0]), "=r"(r.w[1]), "=r"(r.w[2]), "=r"(r.w[3]) : "l"(p) : "memory");
  asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4+16];"
               : "=r"(r.w[4]), "=r"(r.w[5]), "=r"(r.w[6]), "=r"(r.w[7]) : "l"(p) : "memory");
}
#endif
#endif  // GLM53_C1_TP

__device__ __forceinline__ void Mma(float (&d)[4], const unsigned int (&a)[4], const unsigned int (&b)[2]) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
      "{%0, %1, %2, %3};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

// SGLang's mma_chunk for one token tile: sums += x . w over one 64-element chunk
__device__ __forceinline__ void MmaChunk(float (&sums)[4], const Words (&w)[2], const Words& x) {
#pragma unroll
  for (unsigned int s = 0; s < 4; ++s) {
    const unsigned int a[4] = {w[0].w[2 * s], w[1].w[2 * s], w[0].w[2 * s + 1], w[1].w[2 * s + 1]};
    const unsigned int b[2] = {x.w[2 * s], x.w[2 * s + 1]};
    Mma(sums, a, b);
  }
}

__device__ __forceinline__ unsigned int ToShared(const void* p) {
  return static_cast<unsigned int>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ unsigned int Mapa(unsigned int address, unsigned int rank) {
  unsigned int r;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(address), "r"(rank));
  return r;
}

__device__ __forceinline__ unsigned int ClusterRank() {
  unsigned int r;
  asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));
  return r;
}

// routing.py / ptx_helpers.py PTX, verbatim
__device__ __forceinline__ float RoutingSigmoid(float x) {
  float y;
  asm("{ .reg .f32 h,t; mul.ftz.f32 h,%1,0f3F000000; tanh.approx.f32 t,h; "
      "fma.rn.ftz.f32 %0,t,0f3F000000,0f3F000000; }"
      : "=f"(y)
      : "f"(x));
  return y;
}

__device__ __forceinline__ float RoutingAdd(float a, float b) {
  float y;
  asm("add.ftz.f32 %0,%1,%2;" : "=f"(y) : "f"(a), "f"(b));
  return y;
}

__device__ __forceinline__ unsigned int RoutingKey(float score, float bias) {
  unsigned int y;
  asm("{ .reg .f32 s,t; .reg .b32 u,nu,pu; .reg .pred pn,pz,ps; "
      "add.ftz.f32 s,%1,%2; setp.nan.f32 pn,s,s; selp.f32 t,0fFF800000,s,pn; "
      "setp.eq.f32 pz,t,0f00000000; selp.b32 u,0,t,pz; not.b32 nu,u; "
      "or.b32 pu,u,0x80000000; setp.lt.s32 ps,u,0; selp.b32 %0,nu,pu,ps; }"
      : "=r"(y)
      : "f"(score), "f"(bias));
  return y;
}

__device__ __forceinline__ float RoutingWeight(float scale, float score, float total) {
  float y;
  asm("{ .reg .f32 n,d,q; .reg .b16 h; mul.ftz.f32 n,%1,%2; "
      "add.ftz.f32 d,%3,0f1E3CE508; "
      "div.approx.ftz.f32 q,n,d; cvt.rn.bf16.f32 h,q; cvt.f32.bf16 %0,h; }"
      : "=f"(y)
      : "f"(scale), "f"(score), "f"(total));
  return y;
}

#if GLM53_C1_TP != 0
// SPDX-License-Identifier: Apache-2.0
#if GLM53_C1_TP == 4
// A TP4 M6 shared FFN shard is 8 MiB gate/up and 4 MiB down. The
#elif GLM53_C1_TP == 8
// A TP8 M6 shared FFN shard is 4 MiB gate/up and 2 MiB down. The
#else
// A TP16 M6 shared FFN shard is 2 MiB gate/up and 1 MiB down. The
#endif  // GLM53_C1_TP
// request carries no dependencies. The two shared GEMMs still read the
// canonical weights on their existing stream after the producer event.
#if RR_SHARED_PREFETCH
template <unsigned int Bytes>
__device__ __forceinline__ void WarmProjection(const unsigned char* p, unsigned int cta) {
#if RR_SHARED_TILE == 128
  constexpr unsigned int workers = kThreads;
  const unsigned int worker = threadIdx.x;
#else
  // One bulk operation per issuer warp avoids a 32-trip divergent
  // address loop in Blackwell SASS. Other warps keep their own K slice.
  constexpr unsigned int workers = kWarps;
  const unsigned int worker = threadIdx.x / kWarpThreads;
  if (threadIdx.x % kWarpThreads != 0) return;
#endif
  constexpr unsigned int step = RR_SHARED_TILE;
  static_assert(step >= 128 && step <= 65536 && step % 128 == 0);
  constexpr unsigned int stride = step * RR_SHARED_STRIDE;
  constexpr unsigned int n = Bytes / (kCtas * stride);
  static_assert(n > 0 && n * kCtas * stride == Bytes);
#pragma unroll
  for (unsigned int j = 0; j < n; j += workers) {
    const unsigned int line = j + worker;
    if (line < n) {
      const unsigned char* src = p + (line * kCtas + cta) * stride;
#if RR_SHARED_TILE == 128
      asm volatile("prefetch.global.L2 [%0];" :: "l"(src) : "memory");
#else
      asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(src), "r"(step) : "memory");
#endif
    }
  }
}

__device__ __forceinline__ void WarmShared(
    const unsigned char* up, const unsigned char* down, unsigned int cta) {
#if (RR_SHARED_PREFETCH & 1)
#if GLM53_C1_TP == 4
  WarmProjection<(8u << 20)>(up, cta);
#elif GLM53_C1_TP == 8
  WarmProjection<(4u << 20)>(up, cta);
#else
  WarmProjection<(2u << 20)>(up, cta);
#endif  // GLM53_C1_TP
#endif
#if (RR_SHARED_PREFETCH & 2)
#if GLM53_C1_TP == 4
  WarmProjection<(4u << 20)>(down, cta);
#elif GLM53_C1_TP == 8
  WarmProjection<(2u << 20)>(down, cta);
#else
  WarmProjection<(1u << 20)>(down, cta);
#endif  // GLM53_C1_TP
#endif
}
#endif

#endif  // GLM53_C1_TP
}  // namespace

extern "C" __global__ __launch_bounds__(kThreads, 1) void glm5_router_route(
    const unsigned short* __restrict__ x, const unsigned short* __restrict__ w, const float* __restrict__ bias,
    float scale, int* __restrict__ ids_out, float* __restrict__ weights_out, float* __restrict__ logits_out,
#if GLM53_C1_TP == 0
    long long stride_x, unsigned int num_tokens, unsigned long long* __restrict__ prof) {
#else
    long long stride_x, unsigned int num_tokens, unsigned long long* __restrict__ prof
#if RR_SHARED_PREFETCH
    , const unsigned char* __restrict__ shared_up, const unsigned char* __restrict__ shared_down
#endif
) {
#endif  // GLM53_C1_TP
  extern __shared__ __align__(16) unsigned char smem[];
  __shared__ __align__(8) unsigned long long s_bar;
  unsigned short* const s_x = reinterpret_cast<unsigned short*>(smem + kOffX);
  float* const s_p = reinterpret_cast<float*>(smem + kOffP);
#if GLM53_C1_TP == 0
  float* const s_s = reinterpret_cast<float*>(smem + kOffS);
#else
  float* const s_s = reinterpret_cast<float*>(smem + kStage);
#endif  // GLM53_C1_TP
  float* const s_in = reinterpret_cast<float*>(smem + kOffIn);

  const unsigned int warp_id = threadIdx.x / kWarpThreads;
  const unsigned int lane_id = threadIdx.x % kWarpThreads;
  const unsigned int g = lane_id / 4;
  const unsigned int t = lane_id % 4;
  const unsigned int cta = ClusterRank();
  const unsigned int rank = cta & 7;      // SGLang cluster rank: K range [512 rank, 512 rank + 512)
  const unsigned int half = cta >> 3;     // tiles 9 half .. 9 half + 8
#if GLM53_C1_TP == 0
  const unsigned int tl = warp_id >> 1;   // local tile
  const unsigned int tile = half * kTilesPerCta + tl;
  const unsigned int q = warp_id & 1;     // SGLang warps 2q, 2q + 1 of this rank
  const unsigned int chunk0 = rank * (kSliceK / kChunkK) + q * 4;  // 4 chunks: splits 4r+2q, 4r+2q+1
  const bool owner = cta < num_tokens;
  if (threadIdx.x == 0) RR_STAMP(0);

  // the weight does not depend on the producer: all of it before the wait
  const unsigned short* w_row = w + static_cast<unsigned long long>(tile * kTileN + g) * kK + chunk0 * kChunkK + t * 16;
  Words w_reg[4][2];
#pragma unroll
  for (unsigned int c = 0; c < 4; ++c) {
#pragma unroll
    for (unsigned int hh = 0; hh < 2; ++hh) LoadWords(w_reg[c][hh], w_row + hh * 8 * kK + c * kChunkK);
  }
#if RR_FAST_TOPK
  const float bvs = warp_id < kPerLane ? __ldg(bias + 32 * warp_id + lane_id) : 0.f;
#else
  float bv[kPerLane];
  if (warp_id == 0) {
#pragma unroll
    for (unsigned int j = 0; j < kPerLane; ++j) bv[j] = __ldg(bias + 32 * j + lane_id);
  }
#endif

  if (threadIdx.x == 0) {
    const unsigned int bar = ToShared(&s_bar);
    asm volatile("mbarrier.init.shared.b64 [%0], 1;" ::"r"(bar) : "memory");
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    if (owner) {
      asm volatile("mbarrier.arrive.expect_tx.shared.b64 _, [%0], %1;" ::"r"(bar), "r"(kInboxBytes) : "memory");
    }
  }
  asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");

  asm volatile("griddepcontrol.wait;" ::: "memory");
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  if (threadIdx.x == 0) RR_STAMP(1);

  // x slice -> shared memory (rows past num_tokens repeat the last row, as tiny_mma clamps)
  {
    constexpr unsigned int kVecs = kTokens * (kSliceK / 8);  // 16-byte vectors
#pragma unroll
    for (unsigned int v = threadIdx.x; v < kVecs; v += kThreads) {
      const unsigned int row = v / (kSliceK / 8);
      const unsigned int col = v % (kSliceK / 8) * 8;
      const unsigned int m = min(row, num_tokens - 1);
      const uint4 val = *reinterpret_cast<const uint4*>(x + static_cast<long long>(m) * stride_x + rank * kSliceK + col);
      *reinterpret_cast<uint4*>(s_x + row * kXStride + col) = val;
    }
  }
  __syncthreads();
  if (threadIdx.x == 0) RR_STAMP(2);

  // p[u] for the warp's two splits u = 0, 1 (chunks 2u, 2u + 1 of the warp's 4), per token tile
  float p[2][kMTiles][4];
#pragma unroll
  for (unsigned int i = 0; i < kMTiles; ++i) {
    const unsigned short* xr = s_x + (i * 8 + g) * kXStride + q * 4 * kChunkK + t * 16;
#pragma unroll
    for (unsigned int u = 0; u < 2; ++u) {
#pragma unroll
      for (unsigned int c = 0; c < 2; ++c) {
        Words xw;
        LoadWords(xw, xr + (2 * u + c) * kChunkK);
        // the tensor cores truncate while accumulating: their sums stay one chunk, added in FP32
        float chunk_acc[4] = {0.f, 0.f, 0.f, 0.f};
        MmaChunk(chunk_acc, w_reg[2 * u + c], xw);
#pragma unroll
        for (unsigned int r = 0; r < 4; ++r) p[u][i][r] = c == 0 ? chunk_acc[r] : p[u][i][r] + chunk_acc[r];
      }
    }
  }

  // warps q = 1 hand p[r,2], p[r,3] to their q = 0 partner
  float* const pbuf = s_p + tl * (2 * kMTiles * 128);
  if (q == 1) {
#pragma unroll
    for (unsigned int u = 0; u < 2; ++u) {
#pragma unroll
      for (unsigned int i = 0; i < kMTiles; ++i) {
        *reinterpret_cast<float4*>(pbuf + (u * kMTiles + i) * 128 + lane_id * 4) =
            make_float4(p[u][i][0], p[u][i][1], p[u][i][2], p[u][i][3]);
      }
    }
  }
  __syncthreads();
  if (q == 0) {
#pragma unroll
    for (unsigned int i = 0; i < kMTiles; ++i) {
      const float4 p2 = *reinterpret_cast<const float4*>(pbuf + (0 * kMTiles + i) * 128 + lane_id * 4);
      const float4 p3 = *reinterpret_cast<const float4*>(pbuf + (1 * kMTiles + i) * 128 + lane_id * 4);
      const float a2[4] = {p2.x, p2.y, p2.z, p2.w};
      const float a3[4] = {p3.x, p3.y, p3.z, p3.w};
#if RR_VERIFY
      float sums[4];
#endif
#pragma unroll
      for (unsigned int r = 0; r < 4; ++r) {
        // tiny_mma cta_sum: s_partial[0] + s_partial[1] + s_partial[2] + s_partial[3], in warp order
        float sum = p[0][i][r];
        sum += p[1][i][r];
        sum += a2[r];
        sum += a3[r];
        // acc[r] = (row g, token 2t), (g, 2t + 1), (g + 8, 2t), (g + 8, 2t + 1)
#if RR_VERIFY
        sums[r] = sum;
      }
#pragma unroll
      for (unsigned int r = 0; r < 4; ++r) {
        const unsigned int token = i * 8 + t * 2 + (r & 1);
        const unsigned int row = g + (r >> 1) * 8;
        s_s[token * kHalfN + tl * kTileN + row] = sums[r];
      }
#else
        const unsigned int token = i * 8 + t * 2 + (r & 1);
        const unsigned int row = g + (r >> 1) * 8;
        s_s[token * kHalfN + tl * kTileN + row] = sum;
      }
#endif
    }
  }
  __syncthreads();

  // push S[rank] of every real token n into CTA n's inbox[rank][144 half + e]
  if (threadIdx.x == 0) RR_STAMP(3);
  asm volatile("barrier.cluster.wait.aligned;" ::: "memory");  // the owners' mbarriers are initialized
  if (threadIdx.x == 0) RR_STAMP(4);
  {
    const unsigned int bar = ToShared(&s_bar);
    const unsigned int inbox = ToShared(s_in) + (rank * kN + half * kHalfN) * 4u;
    const unsigned int pushes = min(num_tokens, kTokens) * kVecPerToken;
    for (unsigned int v = threadIdx.x; v < pushes; v += kThreads) {
      const unsigned int n = v / kVecPerToken;
      const unsigned int e4 = v % kVecPerToken * 4;
      const float4 val = *reinterpret_cast<const float4*>(s_s + n * kHalfN + e4);
      asm volatile(
          "st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];" ::"r"(
              Mapa(inbox + e4 * 4u, n)),
          "f"(val.x), "f"(val.y), "f"(val.z), "f"(val.w), "r"(Mapa(bar, n))
          : "memory");
    }
  }

#else
#if RR_GATE_WARP
// SPDX-License-Identifier: Apache-2.0
// One warp keeps all four splits of this tile and K rank. Keeping their
// intermediate values in registers removes the partner exchange and its
// CTA barrier. Use the SGLang FP32 reduction tree without reassociation.
  static_assert(kMTiles == 1 && kThreads == 288 && RR_FAST_TOPK && RR_VERIFY);
  if (threadIdx.x == 0) RR_STAMP(0);
  const unsigned int tl = warp_id;
  const unsigned int tile = half * kTilesPerCta + tl;
  const bool owner = cta < num_tokens;
  const unsigned int bar = ToShared(&s_bar);
  const unsigned short* const w_row =
      w + static_cast<unsigned long long>(tile * kTileN + g) * kK + rank * kSliceK + t * 16;
  const float bvs = __ldg(bias + threadIdx.x);
  Words w_reg[8][2];
#if RR_GATE_V8
  // Each lane reads 16 BF16s. Every offset from w is a multiple of 32 bytes.
  // Keep the 16-byte load path for admissible sliced weights.
  if ((reinterpret_cast<unsigned long long>(w) & 31ull) == 0) {
#pragma unroll
    for (unsigned int c = 0; c < 8; ++c) {
#pragma unroll
      for (unsigned int hh = 0; hh < 2; ++hh)
        PreloadAlignedWeights(w_reg[c][hh], w_row + hh * 8 * kK + c * kChunkK);
    }
  } else
#endif
  {
#pragma unroll
    for (unsigned int c = 0; c < 8; ++c) {
#pragma unroll
      for (unsigned int hh = 0; hh < 2; ++hh)
        PreloadWeights(w_reg[c][hh], w_row + hh * 8 * kK + c * kChunkK);
    }
  }
#if RR_SHARED_PREFETCH
  if (num_tokens == 6 && shared_up != nullptr && shared_down != nullptr) {
    WarmShared(shared_up, shared_down, cta);
  }
#endif
  if (threadIdx.x == 0) {
    asm volatile("mbarrier.init.shared.b64 [%0], 1;" :: "r"(bar) : "memory");
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    if (owner) {
      asm volatile("mbarrier.arrive.expect_tx.shared.b64 _, [%0], %1;"
                   :: "r"(bar), "r"(kInboxBytes) : "memory");
    }
  }
  asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
#if !RR_GATE_V8
  asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
#endif
  asm volatile("griddepcontrol.wait;" ::: "memory");
  if (threadIdx.x == 0) RR_STAMP(1);
#if RR_GATE_V8 == 2
  // X is available after the wait. The dependent can stage X now, and
  // waits for router completion before consuming expert IDs or weights.
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
  // One global read per vector and CTA. Eight rows, each 512 values.
  constexpr unsigned int kVecs = kTokens * (kSliceK / 8);
#pragma unroll
  for (unsigned int v = threadIdx.x; v < kVecs; v += kThreads) {
    const unsigned int row = v / (kSliceK / 8);
    const unsigned int col = v % (kSliceK / 8) * 8;
    const unsigned int m = min(row, num_tokens - 1);
    const unsigned short* const src = x + static_cast<long long>(m) * stride_x + rank * kSliceK + col;
    unsigned short* const dst = s_x + row * kXStride + col;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
                 :: "r"(ToShared(dst)), "l"(src) : "memory");
  }
  asm volatile("cp.async.commit_group; cp.async.wait_group 0;" ::: "memory");
  __syncthreads();
  const unsigned short* const xr = s_x + g * kXStride + t * 16;
  if (threadIdx.x == 0) RR_STAMP(2);
#if RR_GATE_V8 != 2
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
  float sums[4] = {};
#pragma unroll
  for (unsigned int u = 0; u < 4; ++u) {
    float part[2][4] = {};
#pragma unroll
    for (unsigned int c = 0; c < 2; ++c) {
      Words xw;
      LoadWords(xw, xr + (2 * u + c) * kChunkK);
      MmaChunk(part[c], w_reg[2 * u + c], xw);
    }
#pragma unroll
    for (unsigned int r = 0; r < 4; ++r) {
      const float split = part[0][r] + part[1][r];
      sums[r] = u == 0 ? split : sums[r] + split;
    }
  }
  if (threadIdx.x == 0) RR_STAMP(3);
#if RR_GATE_V8
  // Everything between arrive and wait is CTA-local. Synchronize the
  // mbarrier initialization before the first remote store.
  asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
#endif
  const unsigned int inbox = ToShared(s_in) + (rank * kN + half * kHalfN) * 4u;
  // Each lane writes expert g and g+8 as a pair. The recipient inverts
  // this permutation within its 16-expert tile before the ordered fold.
  const unsigned int dst = inbox + (tl * kTileN + 2 * g) * 4u;
#pragma unroll
  for (unsigned int token = 0; token < 2; ++token) {
    const unsigned int n = 2 * t + token;
    if (n < num_tokens) {
      asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 "
                   "[%0], {%1, %2}, [%3];"
                   :: "r"(Mapa(dst, n)), "f"(sums[token]), "f"(sums[2 + token]),
                      "r"(Mapa(bar, n)) : "memory");
    }
  }
  if (threadIdx.x == 0) RR_STAMP(4);
#else
#if RR_ROUTE_PRELOAD
  const unsigned int q = warp_id >= kTilesPerCta;
  const unsigned int tl = warp_id - q * kTilesPerCta;
  const unsigned int tile = half * kTilesPerCta + tl;
#else
  const unsigned int tl = warp_id >> 1;   // local tile
  const unsigned int tile = half * kTilesPerCta + tl;
  const unsigned int q = warp_id & 1;     // SGLang warps 2q, 2q + 1 of this rank
#endif
  const unsigned int chunk0 = rank * (kSliceK / kChunkK) + q * 4;  // 4 chunks: splits 4r+2q, 4r+2q+1
  const bool owner = cta < num_tokens;
  if (threadIdx.x == 0) RR_STAMP(0);

  // the weight does not depend on the producer: all of it before the wait
  const unsigned short* w_row = w + static_cast<unsigned long long>(tile * kTileN + g) * kK + chunk0 * kChunkK + t * 16;
  Words w_reg[4][2];
#pragma unroll
  for (unsigned int c = 0; c < 4; ++c) {
#pragma unroll
#if RR_ROUTE_PRELOAD
    for (unsigned int hh = 0; hh < 2; ++hh) PreloadWeights(w_reg[c][hh], w_row + hh * 8 * kK + c * kChunkK);
#else
    for (unsigned int hh = 0; hh < 2; ++hh) LoadWords(w_reg[c][hh], w_row + hh * 8 * kK + c * kChunkK);
#endif
  }
#if RR_FAST_TOPK
  const float bvs = warp_id < kPerLane ? __ldg(bias + 32 * warp_id + lane_id) : 0.f;
#else
  float bv[kPerLane];
  if (warp_id == 0) {
#pragma unroll
    for (unsigned int j = 0; j < kPerLane; ++j) bv[j] = __ldg(bias + 32 * j + lane_id);
  }
#endif

  if (threadIdx.x == 0) {
    const unsigned int bar = ToShared(&s_bar);
    asm volatile("mbarrier.init.shared.b64 [%0], 1;" ::"r"(bar) : "memory");
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    if (owner) {
      asm volatile("mbarrier.arrive.expect_tx.shared.b64 _, [%0], %1;" ::"r"(bar), "r"(kInboxBytes) : "memory");
    }
  }
  asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
#if RR_ROUTE_PRELOAD
  // All producer CTAs are resident. Retire cluster initialization before
  // waiting on X, leaving the shared-memory exchange free of cluster barriers.
  asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
#endif

  asm volatile("griddepcontrol.wait;" ::: "memory");
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  if (threadIdx.x == 0) RR_STAMP(1);

  // x slice -> shared memory (rows past num_tokens repeat the last row, as tiny_mma clamps)
  {
    constexpr unsigned int kVecs = kTokens * (kSliceK / 8);  // 16-byte vectors
#pragma unroll
    for (unsigned int v = threadIdx.x; v < kVecs; v += kThreads) {
      const unsigned int row = v / (kSliceK / 8);
      const unsigned int col = v % (kSliceK / 8) * 8;
      const unsigned int m = min(row, num_tokens - 1);
      const uint4 val = *reinterpret_cast<const uint4*>(x + static_cast<long long>(m) * stride_x + rank * kSliceK + col);
      *reinterpret_cast<uint4*>(s_x + row * kXStride + col) = val;
    }
  }
  __syncthreads();
  if (threadIdx.x == 0) RR_STAMP(2);

  // p[u] for the warp's two splits u = 0, 1 (chunks 2u, 2u + 1 of the warp's 4), per token tile
  float p[2][kMTiles][4];
#pragma unroll
  for (unsigned int i = 0; i < kMTiles; ++i) {
    const unsigned short* xr = s_x + (i * 8 + g) * kXStride + q * 4 * kChunkK + t * 16;
#pragma unroll
    for (unsigned int u = 0; u < 2; ++u) {
#pragma unroll
      for (unsigned int c = 0; c < 2; ++c) {
        Words xw;
        LoadWords(xw, xr + (2 * u + c) * kChunkK);
        // the tensor cores truncate while accumulating: their sums stay one chunk, added in FP32
        float chunk_acc[4] = {0.f, 0.f, 0.f, 0.f};
        MmaChunk(chunk_acc, w_reg[2 * u + c], xw);
#pragma unroll
        for (unsigned int r = 0; r < 4; ++r) p[u][i][r] = c == 0 ? chunk_acc[r] : p[u][i][r] + chunk_acc[r];
      }
    }
  }

  // warps q = 1 hand p[r,2], p[r,3] to their q = 0 partner
  float* const pbuf = s_p + tl * (2 * kMTiles * 128);
  if (q == 1) {
#pragma unroll
    for (unsigned int u = 0; u < 2; ++u) {
#pragma unroll
      for (unsigned int i = 0; i < kMTiles; ++i) {
        *reinterpret_cast<float4*>(pbuf + (u * kMTiles + i) * 128 + lane_id * 4) =
            make_float4(p[u][i][0], p[u][i][1], p[u][i][2], p[u][i][3]);
      }
    }
  }
  __syncthreads();
#if RR_ROUTE_PRELOAD
  // Producers 0..8 hold all nine tiles and participate in routing.
  // Partners 9..17 have published their only contribution.
  if (q != 0) return;
#endif
  if (q == 0) {
#pragma unroll
    for (unsigned int i = 0; i < kMTiles; ++i) {
      const float4 p2 = *reinterpret_cast<const float4*>(pbuf + (0 * kMTiles + i) * 128 + lane_id * 4);
      const float4 p3 = *reinterpret_cast<const float4*>(pbuf + (1 * kMTiles + i) * 128 + lane_id * 4);
      const float a2[4] = {p2.x, p2.y, p2.z, p2.w};
      const float a3[4] = {p3.x, p3.y, p3.z, p3.w};
#if RR_VERIFY
      float sums[4];
#endif
#pragma unroll
      for (unsigned int r = 0; r < 4; ++r) {
        // tiny_mma cta_sum: s_partial[0] + s_partial[1] + s_partial[2] + s_partial[3], in warp order
        float sum = p[0][i][r];
        sum += p[1][i][r];
        sum += a2[r];
        sum += a3[r];
        // acc[r] = (row g, token 2t), (g, 2t + 1), (g + 8, 2t), (g + 8, 2t + 1)
#if RR_VERIFY
        sums[r] = sum;
      }
#pragma unroll
      for (unsigned int r = 0; r < 4; ++r) {
        const unsigned int token = i * 8 + t * 2 + (r & 1);
        const unsigned int row = g + (r >> 1) * 8;
        s_s[token * kStageStride + tl * kTileN + row] = sums[r];
      }
#else
        const unsigned int token = i * 8 + t * 2 + (r & 1);
        const unsigned int row = g + (r >> 1) * 8;
        s_s[token * kStageStride + tl * kTileN + row] = sum;
      }
#endif
    }
  }
#if RR_ROUTE_PRELOAD
  static_assert(kTokens * kVecPerToken == kTilesPerCta * kWarpThreads);
  asm volatile("bar.sync 2, %0;" :: "n"(kTilesPerCta * kWarpThreads) : "memory");
#else
  __syncthreads();
#endif

  // push S[rank] of every real token n into CTA n's inbox[rank][144 half + e]
  if (threadIdx.x == 0) RR_STAMP(3);
#if !RR_ROUTE_PRELOAD
  asm volatile("barrier.cluster.wait.aligned;" ::: "memory");  // the owners' mbarriers are initialized
#endif
  if (threadIdx.x == 0) RR_STAMP(4);
  {
    const unsigned int bar = ToShared(&s_bar);
    const unsigned int inbox = ToShared(s_in) + (rank * kN + half * kHalfN) * 4u;
    const unsigned int pushes = min(num_tokens, kTokens) * kVecPerToken;
    for (unsigned int v = threadIdx.x; v < pushes; v += kThreads) {
      const unsigned int n = v / kVecPerToken;
      const unsigned int e4 = v % kVecPerToken * 4;
      const float4 val = *reinterpret_cast<const float4*>(s_s + n * kStageStride + e4);
      asm volatile(
          "st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];" ::"r"(
              Mapa(inbox + e4 * 4u, n)),
          "f"(val.x), "f"(val.y), "f"(val.z), "f"(val.w), "r"(Mapa(bar, n))
          : "memory");
    }
  }

#endif
#endif  // GLM53_C1_TP
  if (threadIdx.x == 0) RR_STAMP(5);
#if RR_FAST_TOPK
  if (!owner || warp_id >= kPerLane) return;
  {
    const unsigned int bar = ToShared(&s_bar);
    asm volatile(
        "{\n\t.reg .pred p;\n\t"
        "WAIT_%=: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], 0;\n\t"
        "@!p bra WAIT_%=;\n\t}\n" ::"r"(bar)
        : "memory");
  }
  if (lane_id == 0 && warp_id == 0) RR_STAMP(6);
  const unsigned int n = cta;
  const unsigned int lane = lane_id;
  unsigned int* const s_key = reinterpret_cast<unsigned int*>(smem + kOffK);
  float* const s_sc = reinterpret_cast<float*>(smem + kOffK + kN * 4);
  {
    const unsigned int idx = 32 * warp_id + lane;
    // tiny_mma cluster sum: s_inbox[0] + ... + s_inbox[7], in rank order
#if GLM53_C1_TP == 0
    float lv = s_in[idx];
#pragma unroll
    for (unsigned int r = 1; r < kStockCluster; ++r) lv += s_in[r * kN + idx];
#else
#if RR_GATE_WARP
    const unsigned int pos = (idx & ~15u) | ((idx & 7u) << 1) | ((idx >> 3) & 1u);
    float lv = s_in[pos];
#pragma unroll
    for (unsigned int r = 1; r < kStockCluster; ++r) lv += s_in[r * kN + pos];
#else
    float lv = s_in[idx];
#pragma unroll
    for (unsigned int r = 1; r < kStockCluster; ++r) lv += s_in[r * kN + idx];
#endif
#endif  // GLM53_C1_TP
    if (logits_out != nullptr) logits_out[n * kN + idx] = lv;
    const float sg = RoutingSigmoid(lv);
    s_sc[idx] = sg;
    s_key[idx] = RoutingKey(sg, bvs);
  }
  asm volatile("bar.sync 1, %0;" ::"n"(kPerLane * 32) : "memory");
  if (warp_id != 0) return;
#if !RR_VERIFY
  float scores[kPerLane];
#endif
  unsigned int keys[kPerLane];
#pragma unroll
  for (unsigned int j = 0; j < kPerLane; ++j) {
#if !RR_VERIFY
    scores[j] = s_sc[32 * j + lane];
#endif
    keys[j] = s_key[32 * j + lane];
  }
#if RR_VERIFY
  // Only pack a key if its exact distance from the maximum fits in 23
  // bits. 9 bits encode the expert ID, resolving exact ties to the lowest
  // ID. Packed zero is reserved (expert indices end at 287). A nonzero
  // eighth winner proves all eight precede every key outside the window.
  unsigned int best = keys[0];
#pragma unroll
  for (unsigned int j = 1; j < kPerLane; ++j) best = max(best, keys[j]);
  const unsigned int peak = __reduce_max_sync(0xffffffffu, best);
  static_assert(kN < 511u && kPerLane == 9);
  unsigned int window[kPerLane];
#pragma unroll
  for (unsigned int j = 0; j < kPerLane; ++j) {
    const unsigned int d = peak - keys[j];
    window[j] = d < (1u << 23) ? ~((d << 9) | (32 * j + lane)) : 0u;
  }
  // Sort 8 in descending order and insert the ninth. Drop the ninth
  // after insertion since no more than 8 can be selected per lane.
#define RR_PAIR(i, j)                        \
  do {                                       \
    const unsigned a = window[i], b = window[j];       \
    window[i] = max(a, b);                        \
    window[j] = min(a, b);                        \
  } while (0)
  RR_PAIR(0, 1); RR_PAIR(2, 3); RR_PAIR(4, 5); RR_PAIR(6, 7);
  RR_PAIR(0, 2); RR_PAIR(1, 3); RR_PAIR(4, 6); RR_PAIR(5, 7);
  RR_PAIR(1, 2); RR_PAIR(5, 6); RR_PAIR(0, 4); RR_PAIR(3, 7);
  RR_PAIR(1, 5); RR_PAIR(2, 6);
  RR_PAIR(2, 4); RR_PAIR(3, 5);
  RR_PAIR(1, 2); RR_PAIR(3, 4); RR_PAIR(5, 6);
  // Merge the isolated element without a linear dependency chain:
  // each output is max(window[i], min(window[i-1], window[8])) independently.
#pragma unroll
  for (int j = 7; j > 0; --j) window[j] = max(window[j], min(window[j - 1], window[8]));
  window[0] = max(window[0], window[8]);
#undef RR_PAIR
  int chosen = 0;
  unsigned int win;
#pragma unroll
  for (unsigned int rnd = 0; rnd < kTopK; ++rnd) {
    const unsigned int head = window[0];
    win = __reduce_max_sync(0xffffffffu, head);
#pragma unroll
    for (unsigned int i = 0; i + 1 < kTopK - rnd; ++i) {
      if (head == win) window[i] = window[i + 1];
    }
    if (lane == rnd) chosen = static_cast<int>((~win) & 511u);
  }
  if (win == 0u) {
    // An unusually wide range, including infinities or extreme bias.
    // Reselect from the full ordered FP32 keys; this branch is warp uniform.
#pragma unroll 1
    for (unsigned int rnd = 0; rnd < kTopK; ++rnd) {
      unsigned int v = keys[0];
#pragma unroll
      for (unsigned int j = 1; j < kPerLane; ++j) v = max(v, keys[j]);
      const unsigned int top = __reduce_max_sync(0xffffffffu, v);
      unsigned int offer = kN;
#pragma unroll
      for (int j = kPerLane - 1; j >= 0; --j) {
        if (keys[j] == top) offer = 32u * j + lane;
      }
      const unsigned int winner = __reduce_min_sync(0xffffffffu, offer);
      if (lane == rnd) chosen = static_cast<int>(winner);
#pragma unroll
      for (unsigned int j = 0; j < kPerLane; ++j) {
        if (winner == 32u * j + lane) keys[j] = 0u;
      }
    }
  }
#else
  // stable odd-even transposition sort of (key desc), carrying the stripe j: equal keys keep j ascending,
  // so the head is top8_rows_288's per-lane pick (max untaken key, lowest j on ties)
  unsigned int sk[kPerLane];
  int sj[kPerLane];
#pragma unroll
  for (unsigned int j = 0; j < kPerLane; ++j) sk[j] = keys[j], sj[j] = static_cast<int>(j);
#pragma unroll
  for (unsigned int pass = 0; pass < kPerLane; ++pass) {
#pragma unroll
    for (unsigned int i = pass & 1u; i + 1 < kPerLane; i += 2) {
      const bool sw = sk[i + 1] > sk[i];
      const unsigned int ka = sk[i], kb = sk[i + 1];
      const int ja = sj[i], jb = sj[i + 1];
      sk[i] = sw ? kb : ka;
      sk[i + 1] = sw ? ka : kb;
      sj[i] = sw ? jb : ja;
      sj[i + 1] = sw ? ja : jb;
    }
  }
  unsigned int cnt = 0;
  int chosen = 0;
#pragma unroll
  for (unsigned int rnd = 0; rnd < kTopK; ++rnd) {
    const bool has = cnt < kPerLane;
    const unsigned int best = has ? sk[0] : 0u;
    const unsigned int top = __reduce_max_sync(0xFFFFFFFFu, best);
    unsigned int candidate = 0xFFFFFFFFu;
    if (has & (best == top)) candidate = 32u * static_cast<unsigned int>(sj[0]) + lane;
    const int winner = static_cast<int>(__reduce_min_sync(0xFFFFFFFFu, candidate));
    if (lane == static_cast<unsigned int>(winner & 31)) {
#pragma unroll
      for (unsigned int i = 0; i + 1 < kPerLane; ++i) sk[i] = sk[i + 1], sj[i] = sj[i + 1];
      ++cnt;
    }
    if (lane == rnd) chosen = winner;
  }
#endif
#else
  if (!owner || warp_id != 0) return;
  {
    const unsigned int bar = ToShared(&s_bar);
    asm volatile(
        "{\n\t.reg .pred p;\n\t"
        "WAIT_%=: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], 0;\n\t"
        "@!p bra WAIT_%=;\n\t}\n" ::"r"(bar)
        : "memory");
  }
  if (lane_id == 0) RR_STAMP(6);
  const unsigned int n = cta;
  const unsigned int lane = lane_id;
  float scores[kPerLane];
  unsigned int keys[kPerLane];
#pragma unroll
  for (unsigned int j = 0; j < kPerLane; ++j) {
    const unsigned int idx = 32 * j + lane;
    // tiny_mma cluster sum: s_inbox[0] + ... + s_inbox[7], in rank order
    float lv = s_in[idx];
#pragma unroll
    for (unsigned int r = 1; r < kStockCluster; ++r) lv += s_in[r * kN + idx];
    if (logits_out != nullptr) logits_out[n * kN + idx] = lv;
    const float s = RoutingSigmoid(lv);
    scores[j] = s;
    keys[j] = RoutingKey(s, bv[j]);
  }

  // routing.top8_rows_288
  unsigned int taken = 0;
  int chosen = 0;
#pragma unroll 1
  for (unsigned int rnd = 0; rnd < kTopK; ++rnd) {
    unsigned int best = 0;
    int best_j = 0;
#pragma unroll
    for (int j = kPerLane - 1; j >= 0; --j) {
      if ((((taken >> j) & 1u) == 0u) & (keys[j] >= best)) {
        best = keys[j];
        best_j = j;
      }
    }
    const bool has = (taken & 0x1FFu) != 0x1FFu;
    const unsigned int offer = has ? best : 0u;
    const unsigned int top = __reduce_max_sync(0xFFFFFFFFu, offer);
    unsigned int candidate = 0xFFFFFFFFu;
    if (has & (best == top)) candidate = 32u * static_cast<unsigned int>(best_j) + lane;
    const int winner = static_cast<int>(__reduce_min_sync(0xFFFFFFFFu, candidate));
    if (lane == static_cast<unsigned int>(winner & 31)) taken |= 1u << static_cast<unsigned int>(winner >> 5);
    if (lane == rnd) chosen = winner;
  }
#endif
#if RR_FAST_TOPK && RR_VERIFY
  float mine = lane < kTopK ? s_sc[chosen] : 0.f;
#else
  const int source = chosen & 31;
  float mine = 0.f;
#pragma unroll
  for (int j = 0; j < static_cast<int>(kPerLane); ++j) {
    const float value = __shfl_sync(0xFFFFFFFFu, scores[j], source);
    if ((chosen >> 5) == j) mine = value;
  }
  if (lane >= kTopK) mine = 0.f;
#endif
  float total = mine;
#pragma unroll
#if GLM53_C1_TP == 0
  for (int offset = 16; offset >= 1; offset >>= 1) total = RoutingAdd(total, __shfl_xor_sync(0xFFFFFFFFu, total, offset));
#else
#if RR_ROUTE_PRELOAD
  // Exactly eight valid scores. The first two XOR partners of lanes
  // 0..7 are padding zeros. The sigmoid has no subnormal finite outputs.
  for (int offset = 4; offset >= 1; offset >>= 1) total = RoutingAdd(total, __shfl_xor_sync(0xFFFFFFFFu, total, offset));
#else
  for (int offset = 16; offset >= 1; offset >>= 1) total = RoutingAdd(total, __shfl_xor_sync(0xFFFFFFFFu, total, offset));
#endif
#endif  // GLM53_C1_TP
  if (lane < kTopK) {
    ids_out[n * kTopK + lane] = chosen;
    weights_out[n * kTopK + lane] = RoutingWeight(scale, mine, total);
  }
  if (lane_id == 0) RR_STAMP(7);
}

// H54 measurement only (SGLANG_NVIDIA_MEGAKERNEL_ROUTER_FUSED_CHECK=1): compare the fused outputs (a) with the stock path's (b) on
// the device, CUDA-graph safe; counters live in mapped host memory: [0] calls, [1] calls that differ, [2 + m] calls
// at m rows.
extern "C" __global__ void glm5_router_route_cmp(const int* __restrict__ ids_a, const float* __restrict__ w_a,
                                                 const int* __restrict__ ids_b, const float* __restrict__ w_b,
                                                 unsigned int rows, unsigned int* __restrict__ counters) {
  asm volatile("griddepcontrol.wait;" ::: "memory");
  bool bad = false;
  for (unsigned int i = threadIdx.x; i < rows * kTopK; i += blockDim.x) {
    bad |= ids_a[i] != ids_b[i];
    bad |= __float_as_uint(w_a[i]) != __float_as_uint(w_b[i]);
  }
  bad = __syncthreads_or(bad);
  if (threadIdx.x == 0) {
    atomicAdd_system(counters, 1u);
    if (bad) atomicAdd_system(counters + 1, 1u);
    if (rows < 30) atomicAdd_system(counters + 2 + rows, 1u);
  }
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}
