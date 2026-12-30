// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
//
// Fused projection, top-eight and NVFP4 activation quantization.
// Exactly twelve contiguous BF16 rows with SGLang's tiny GEMM schedule.
// All three outputs use the same rounding and ordering as the unfused path.
// RR_PROF (bench only): %globaltimer stamps per CTA into prof[cta * 8 + k] (thread 0; owner warp 0 for 6, 7)
// RR_FAST_TOPK (default 1): the owner CTA folds the 8 rank partials, sigmoid and key on 9 warps (one 32-expert
// stripe each), then warp 0 selects with each lane's 9 keys pre-sorted (stable: key desc, stripe asc), so a round
// reads the lane's head instead of scanning 9; same winners in the same order as top8_rows_288.
// TP4 verification only. The H54 runtime checks every served shape
// against the corresponding SGLang tiny_mma + route before graph capture.
namespace {
constexpr unsigned int kN = 288;
constexpr unsigned int kK = 4096;
constexpr unsigned int kTopK = 8;
constexpr unsigned int kWarpThreads = 32;
constexpr unsigned int kStockWarps = 4;
constexpr unsigned int kStockCluster = 8;
constexpr unsigned int kTileN = 16;
constexpr unsigned int kTiles = kN / kTileN; // 18
constexpr unsigned int kChunkK = 64;
constexpr unsigned int kNumChunks = kK / kChunkK; // 64
constexpr unsigned int kNumSplits = kStockWarps * kStockCluster; // 32
constexpr unsigned int kChunksPerSplit = kNumChunks / kNumSplits; // 2
constexpr unsigned int kCtas = 16; // cluster size
constexpr unsigned int kTilesPerCta = kTiles / 2; // 9
constexpr unsigned int kWarps = kTilesPerCta * 2; // 18
constexpr unsigned int kThreads = kWarps * kWarpThreads; // 576
constexpr unsigned int kMTiles = 1;
constexpr unsigned int kTokens = kMTiles * 8;
constexpr unsigned int kSliceK = kK / kStockCluster; // 512 elements per rank
constexpr unsigned int kXStride = kSliceK + 8; // bf16 elements; +16 B per row
constexpr unsigned int kPerLane = kN / 32; // 9
constexpr unsigned int kInboxBytes = kStockCluster * kN * 4; // 9216
constexpr unsigned int kHalfN = kTilesPerCta * kTileN; // 144
constexpr unsigned int kVecPerToken = kHalfN / 4; // 36 float4 pushes per token
static_assert(kN % kTileN == 0 && kK % kChunkK == 0);
static_assert(kChunksPerSplit == 2, "SGLang's [288, 4096] schedule: 2 chunks per split");
// dynamic shared memory layout (bytes)
constexpr unsigned int kOffX = 0;
constexpr unsigned int kSizeX = kTokens * kXStride * 2;
constexpr unsigned int kOffP = (kOffX + kSizeX + 15) / 16 * 16;
constexpr unsigned int kSizeP = kTilesPerCta * 2 * kMTiles * 32 * 4 * 4; // p2, p3 of the odd warps
constexpr unsigned int kOffS = kOffP + kSizeP;
// The paired warps continue to read X for activation quantization
// while the producers write their local reductions to separate storage.
constexpr unsigned int kStageStride = kHalfN;
constexpr unsigned int kStage = kOffS;
constexpr unsigned int kSizeS = kTokens * kHalfN * 4; // S[r] per token, local tiles
constexpr unsigned int kOffIn = kOffS + kSizeS;
constexpr unsigned int kOffK = kOffIn + kInboxBytes; // keys, then scores, [288] each (RR_FAST_TOPK)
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
// Keep these reads of immutable router weights ahead of the producer wait.
// In the stock build ptxas can sink ordinary read-only loads past ACQBULK.
__device__ __forceinline__ void PreloadWeights(Words& r, const unsigned short* p) {
  asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(r.w[0]), "=r"(r.w[1]), "=r"(r.w[2]), "=r"(r.w[3]) : "l"(p) : "memory");
  asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4+16];"
               : "=r"(r.w[4]), "=r"(r.w[5]), "=r"(r.w[6]), "=r"(r.w[7]) : "l"(p) : "memory");
}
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
// Each warp handles one 512-element K slice. Lane t encodes a 16-element
// block in the same linear layout as the standard FlashInfer quantizer.
// Preconditions are finite BF16 data and the standard fast-math recipe.
__device__ __forceinline__ unsigned int MaxAbsPair(unsigned int x, unsigned int y) {
  unsigned int z;
  asm("{.reg .b32 a,b; and.b32 a,%1,0x7fff7fff; and.b32 b,%2,0x7fff7fff; "
      "max.bf16x2 %0,a,b;}" : "=r"(z) : "r"(x), "r"(y));
  return z;
}
__device__ __forceinline__ unsigned int PackFP4(float const* v) {
  unsigned int out;
  asm("{.reg .b8 b0,b1,b2,b3; "
      "cvt.rn.satfinite.e2m1x2.f32 b0,%2,%1; cvt.rn.satfinite.e2m1x2.f32 b1,%4,%3; "
      "cvt.rn.satfinite.e2m1x2.f32 b2,%6,%5; cvt.rn.satfinite.e2m1x2.f32 b3,%8,%7; "
      "mov.b32 %0,{b0,b1,b2,b3};}"
      : "=r"(out) : "f"(v[0]), "f"(v[1]), "f"(v[2]), "f"(v[3]),
                    "f"(v[4]), "f"(v[5]), "f"(v[6]), "f"(v[7]));
  return out;
}
__device__ __forceinline__ void Quantize16(unsigned short const* ptr, float gs, uint2* bits, unsigned char* sf) {
  Words vec;
  LoadWords(vec, ptr);
  unsigned int const* v = vec.w;
  unsigned int a = MaxAbsPair(MaxAbsPair(v[0],v[1]),MaxAbsPair(v[2],v[3]));
  unsigned int b = MaxAbsPair(MaxAbsPair(v[4],v[5]),MaxAbsPair(v[6],v[7]));
  float osc;
  unsigned int code;
  // Match the two approximate reciprocals and the intermediate E4M3
  // rounding of ptx_helpers.nvfp4_block_scale, including an all-zero block.
  asm("{.reg .f32 lo,hi,mx,r6,a,s,f,rg,q; .reg .b16 t,u; .reg .b32 h; .reg .pred z; "
      "mov.b32 {t,u}, %2; cvt.f32.bf16 lo,t; cvt.f32.bf16 hi,u; max.f32 mx,lo,hi; "
      "mov.f32 r6,0f40C00000; rcp.approx.ftz.f32 r6,r6; mul.f32 a,mx,r6; mul.f32 s,%3,a; "
      "cvt.rn.satfinite.e4m3x2.f32 t,s,s; and.b16 u,t,255; "
      "cvt.rn.f16x2.e4m3x2 h,u; cvt.u16.u32 t,h; cvt.f32.f16 f,t; "
      "setp.eq.f32 z,f,0f00000000; rcp.approx.ftz.f32 rg,%3; mul.f32 q,f,rg; "
      "rcp.approx.ftz.f32 q,q; selp.f32 %0,0f00000000,q,z; cvt.u32.u16 %1,u;}"
      : "=f"(osc), "=r"(code) : "r"(MaxAbsPair(a,b)), "f"(gs));
  *sf = static_cast<unsigned char>(code);
  float vals[16];
#pragma unroll
  for (unsigned int j=0; j<8; ++j) {
    asm("{.reg .b16 a,b; .reg .f32 l,h; mov.b32 {a,b},%2; cvt.f32.bf16 l,a; "
        "cvt.f32.bf16 h,b; mul.f32 %0,l,%3; mul.f32 %1,h,%3;}"
        : "=f"(vals[2*j]), "=f"(vals[2*j+1]) : "r"(v[j]), "f"(osc));
  }
  *bits = make_uint2(PackFP4(vals),PackFP4(vals + 8));
}
} // namespace
extern "C" __global__ __launch_bounds__(kThreads, 1) void glm53_gate_quant_12(
    const unsigned short* __restrict__ x, const unsigned short* __restrict__ w, const float* __restrict__ bias,
    float scale, int* __restrict__ ids_out, float* __restrict__ weights_out, float* __restrict__ logits_out,
    const float* __restrict__ gs, uint2* __restrict__ fp4, unsigned char* __restrict__ sf) {
  constexpr unsigned int num_tokens = 6 * kMTiles;
  constexpr unsigned int stride_x = kK;
  const unsigned int first = blockIdx.x / kCtas * num_tokens;
  x += first * kK;
  ids_out += first * kTopK;
  weights_out += first * kTopK;
  if (logits_out) logits_out += first * kN;
  const float alpha = *gs;
  extern __shared__ __align__(16) unsigned char smem[];
  __shared__ __align__(8) unsigned long long s_bar;
  unsigned short* const s_x = reinterpret_cast<unsigned short*>(smem + kOffX);
  float* const s_p = reinterpret_cast<float*>(smem + kOffP);
  float* const s_s = reinterpret_cast<float*>(smem + kStage);
  float* const s_in = reinterpret_cast<float*>(smem + kOffIn);
  const unsigned int warp_id = threadIdx.x / kWarpThreads;
  const unsigned int lane_id = threadIdx.x % kWarpThreads;
  const unsigned int g = lane_id / 4;
  const unsigned int t = lane_id % 4;
  const unsigned int cta = ClusterRank();
  const unsigned int rank = cta & 7; // SGLang cluster rank: K range [512 rank, 512 rank + 512)
  const unsigned int half = cta >> 3; // tiles 9 half .. 9 half + 8
  const unsigned int q = warp_id >= kTilesPerCta;
  const unsigned int tl = warp_id - q * kTilesPerCta;
  const unsigned int tile = half * kTilesPerCta + tl;
  const unsigned int chunk0 = rank * (kSliceK / kChunkK) + q * 4; // 4 chunks: splits 4r+2q, 4r+2q+1
  const bool owner = cta < num_tokens;
  // the weight does not depend on the producer: all of it before the wait
  const unsigned short* w_row = w + static_cast<unsigned long long>(tile * kTileN + g) * kK + chunk0 * kChunkK + t * 16;
  Words w_reg[4][2];
#pragma unroll
  for (unsigned int c = 0; c < 4; ++c) {
#pragma unroll
    for (unsigned int hh = 0; hh < 2; ++hh) PreloadWeights(w_reg[c][hh], w_row + hh * 8 * kK + c * kChunkK);
  }
  const float bvs = warp_id < kPerLane ? __ldg(bias + 32 * warp_id + lane_id) : 0.f;
  if (threadIdx.x == 0) {
    const unsigned int bar = ToShared(&s_bar);
    asm volatile("mbarrier.init.shared.b64 [%0], 1;" ::"r"(bar) : "memory");
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    if (owner) {
      asm volatile("mbarrier.arrive.expect_tx.shared.b64 _, [%0], %1;" ::"r"(bar), "r"(kInboxBytes) : "memory");
    }
  }
  asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  // All producer CTAs are resident. Retire cluster initialization before
  // waiting on X, leaving the shared-memory exchange free of cluster barriers.
  asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
  asm volatile("griddepcontrol.wait;" ::: "memory");
  // x slice -> shared memory (rows past num_tokens repeat the last row, as tiny_mma clamps)
  {
    constexpr unsigned int kVecs = kTokens * (kSliceK / 8); // 16-byte vectors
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
  // Producers 0..8 hold all nine tiles and participate in routing.
  // Partners 9..17 have published their only contribution.
  if (q != 0) {
    const unsigned int row = 2 * tl + half;
    if (row < num_tokens) {
      const unsigned int col = rank * (kSliceK / 16) + lane_id;
      const unsigned int dst = (first + row) * (kK / 16) + col;
      Quantize16(s_x + row * kXStride + lane_id * 16, alpha, fp4 + dst, sf + dst);
    }
    return;
  }
  if (q == 0) {
#pragma unroll
    for (unsigned int i = 0; i < kMTiles; ++i) {
      const float4 p2 = *reinterpret_cast<const float4*>(pbuf + (0 * kMTiles + i) * 128 + lane_id * 4);
      const float4 p3 = *reinterpret_cast<const float4*>(pbuf + (1 * kMTiles + i) * 128 + lane_id * 4);
      const float a2[4] = {p2.x, p2.y, p2.z, p2.w};
      const float a3[4] = {p3.x, p3.y, p3.z, p3.w};
      float sums[4];
#pragma unroll
      for (unsigned int r = 0; r < 4; ++r) {
        // tiny_mma cta_sum: s_partial[0] + s_partial[1] + s_partial[2] + s_partial[3], in warp order
        float sum = p[0][i][r];
        sum += p[1][i][r];
        sum += a2[r];
        sum += a3[r];
        // acc[r] = (row g, token 2t), (g, 2t + 1), (g + 8, 2t), (g + 8, 2t + 1)
        sums[r] = sum;
      }
#pragma unroll
      for (unsigned int r = 0; r < 4; ++r) {
        const unsigned int token = i * 8 + t * 2 + (r & 1);
        const unsigned int row = g + (r >> 1) * 8;
        s_s[token * kStageStride + tl * kTileN + row] = sums[r];
      }
    }
  }
  static_assert(kTokens * kVecPerToken == kMTiles * kTilesPerCta * kWarpThreads);
  asm volatile("bar.sync 2, %0;" :: "n"(kTilesPerCta * kWarpThreads) : "memory");
  // push S[rank] of every real token n into CTA n's inbox[rank][144 half + e]
  {
    const unsigned int bar = ToShared(&s_bar);
    const unsigned int inbox = ToShared(s_in) + (rank * kN + half * kHalfN) * 4u;
    const unsigned int pushes = min(num_tokens, kTokens) * kVecPerToken;
    for (unsigned int v = threadIdx.x; v < pushes; v += kTilesPerCta * kWarpThreads) {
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
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  if (!owner || warp_id >= kPerLane) return;
  {
    const unsigned int bar = ToShared(&s_bar);
    asm volatile(
        "{\n\t.reg .pred p;\n\t"
        "WAIT_%=: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], 0;\n\t"
        "@!p bra WAIT_%=;\n\t}\n" ::"r"(bar)
        : "memory");
  }
  const unsigned int n = cta;
  const unsigned int lane = lane_id;
  unsigned int* const s_key = reinterpret_cast<unsigned int*>(smem + kOffK);
  float* const s_sc = reinterpret_cast<float*>(smem + kOffK + kN * 4);
  {
    const unsigned int idx = 32 * warp_id + lane;
    // tiny_mma cluster sum: s_inbox[0] + ... + s_inbox[7], in rank order
    float lv = s_in[idx];
#pragma unroll
    for (unsigned int r = 1; r < kStockCluster; ++r) lv += s_in[r * kN + idx];
    if (logits_out != nullptr) logits_out[n * kN + idx] = lv;
    const float sg = RoutingSigmoid(lv);
    s_sc[idx] = sg;
    s_key[idx] = RoutingKey(sg, bvs);
  }
  asm volatile("bar.sync 1, %0;" ::"n"(kPerLane * 32) : "memory");
  if (warp_id != 0) return;
  unsigned int keys[kPerLane];
#pragma unroll
  for (unsigned int j = 0; j < kPerLane; ++j) {
    keys[j] = s_key[32 * j + lane];
  }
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
  do { const unsigned a = window[0], b = window[1]; window[0] = max(a, b); window[1] = min(a, b); } while (0); do { const unsigned a = window[2], b = window[3]; window[2] = max(a, b); window[3] = min(a, b); } while (0); do { const unsigned a = window[4], b = window[5]; window[4] = max(a, b); window[5] = min(a, b); } while (0); do { const unsigned a = window[6], b = window[7]; window[6] = max(a, b); window[7] = min(a, b); } while (0);
  do { const unsigned a = window[0], b = window[2]; window[0] = max(a, b); window[2] = min(a, b); } while (0); do { const unsigned a = window[1], b = window[3]; window[1] = max(a, b); window[3] = min(a, b); } while (0); do { const unsigned a = window[4], b = window[6]; window[4] = max(a, b); window[6] = min(a, b); } while (0); do { const unsigned a = window[5], b = window[7]; window[5] = max(a, b); window[7] = min(a, b); } while (0);
  do { const unsigned a = window[1], b = window[2]; window[1] = max(a, b); window[2] = min(a, b); } while (0); do { const unsigned a = window[5], b = window[6]; window[5] = max(a, b); window[6] = min(a, b); } while (0); do { const unsigned a = window[0], b = window[4]; window[0] = max(a, b); window[4] = min(a, b); } while (0); do { const unsigned a = window[3], b = window[7]; window[3] = max(a, b); window[7] = min(a, b); } while (0);
  do { const unsigned a = window[1], b = window[5]; window[1] = max(a, b); window[5] = min(a, b); } while (0); do { const unsigned a = window[2], b = window[6]; window[2] = max(a, b); window[6] = min(a, b); } while (0);
  do { const unsigned a = window[2], b = window[4]; window[2] = max(a, b); window[4] = min(a, b); } while (0); do { const unsigned a = window[3], b = window[5]; window[3] = max(a, b); window[5] = min(a, b); } while (0);
  do { const unsigned a = window[1], b = window[2]; window[1] = max(a, b); window[2] = min(a, b); } while (0); do { const unsigned a = window[3], b = window[4]; window[3] = max(a, b); window[4] = min(a, b); } while (0); do { const unsigned a = window[5], b = window[6]; window[5] = max(a, b); window[6] = min(a, b); } while (0);
  // Merge the isolated element without a linear dependency chain:
  // each output is max(window[i], min(window[i-1], window[8])) independently.
#pragma unroll
  for (int j = 7; j > 0; --j) window[j] = max(window[j], min(window[j - 1], window[8]));
  window[0] = max(window[0], window[8]);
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
  float mine = lane < kTopK ? s_sc[chosen] : 0.f;
  float total = mine;
#pragma unroll
  // Exactly eight valid scores. The first two XOR partners of lanes
  // 0..7 are padding zeros. The sigmoid has no subnormal finite outputs.
  for (int offset = 4; offset >= 1; offset >>= 1) total = RoutingAdd(total, __shfl_xor_sync(0xFFFFFFFFu, total, offset));
  if (lane < kTopK) {
    ids_out[n * kTopK + lane] = chosen;
    weights_out[n * kTopK + lane] = RoutingWeight(scale, mine, total);
  }
}
