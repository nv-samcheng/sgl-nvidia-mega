// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// Adapted from DeepGEMM (https://github.com/deepseek-ai/DeepGEMM), sm100_mqa_logits.cuh (sm100_paged_mqa_logits),
// via sgl_nvidia_mega glm5_next/sm103/attention/paged_logits_q6_fp8.cu (H87). DeepGEMM is MIT licensed,
// Copyright (c) 2025 DeepSeek; the full notice is in paged_logits_q6_fp8.cu.
//
// H109 v3: GLM-5.3 kpool indexer paged FP8 MQA logits for ONE request of n verify rows (n in 5..7, the TP8 B1
// verify / draft extend), latency- and placement-structured:
//  - 128-key tiles (pages 2f, 2f+1). Each CTA takes tiles c and c + grid statically (their block-table entries
//    load with the context length), then grabs pairs of tiles from a global counter, one grab ahead, so a CTA
//    placed late (its SM held by a co-running kernel) takes less work instead of holding it. The CTA whose
//    producer finishes last resets the counters (every CTA's last grab precedes its done-increment).
//  - The producer publishes each tile id in shared memory with the tile's TMA barrier; a sentinel ends the list.
//  - Two TMEM accumulator stages, each drained by its own pair of math warpgroups (rows split between the pair),
//    TMEM loads double-buffered against the reduction.
//  - Optional: context length / block table / static tiles' index K read before griddepcontrol.wait (prewait);
//    griddepcontrol.launch_dependents at entry.
// Every logit is the same UMMA output column (same descriptors, same K order, M = 128 keys, N = n * 32
// row-heads) reduced by one thread with q6's exact fp32 FMA sequence: bit-identical to q6 / DeepGEMM.
#include <deep_gemm/legacy/impls/sm100_mqa_logits.cuh>

#if !defined(H109_ROWS) || !defined(H109_KV_STAGES)
#error "define H109_ROWS and H109_KV_STAGES"
#endif

namespace h109b1 {
using namespace deep_gemm;
using Barrier = cutlass::arch::ClusterTransactionBarrier;

constexpr uint32_t kRows = H109_ROWS;
constexpr uint32_t kHeads = 32;
constexpr uint32_t kHeadDim = 128;
constexpr uint32_t kPage = 64;
constexpr uint32_t kTileKeys = 128;
constexpr uint32_t kKVStages = H109_KV_STAGES;
constexpr uint32_t kMathThreads = 512;
constexpr uint32_t UMMA_M = 128, UMMA_K = 32;
constexpr uint32_t UMMA_N = kRows * kHeads;
constexpr uint32_t kRowsLo = (kRows + 1) / 2;
constexpr uint32_t kTmemCols = 512;
constexpr uint32_t kQBytes = UMMA_N * kHeadDim;
constexpr uint32_t kKVBytes = kTileKeys * kHeadDim;
constexpr uint32_t kWBytes = ((kRows * kHeads * 4) + 127) / 128 * 128;
constexpr uint32_t kSentinel = 0xffffffffu;
DG_STATIC_ASSERT(UMMA_N % 16 == 0 and UMMA_N <= 256, "UMMA N");
DG_STATIC_ASSERT(2 * UMMA_N <= kTmemCols, "two TMEM stages");
DG_STATIC_ASSERT(kKVStages >= 4, "stages");

struct Smem {
    alignas(1024) uint8_t q[kQBytes];
    alignas(1024) uint8_t kv[kKVStages][kKVBytes];
    alignas(128) float sf[kKVStages][kTileKeys];
    alignas(128) float w[kWBytes / 4];
    uint32_t tile[kKVStages];
    Barrier full_q;
    Barrier full_kv[kKVStages], empty_kv[kKVStages];
    Barrier full_tmem[2], empty_tmem[2];
    uint32_t tmem_ptr;
#if GLM53_C1_TP == 0
#if defined(SGL_GLM_VERIFY_BATCH)
    uint4 batch;
#endif
#endif  // GLM53_C1_TP
};

CUTLASS_DEVICE uint64_t gtimer() {
    uint64_t t;
    asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t));
    return t;
}

template <bool kHas2>
CUTLASS_DEVICE void issue_kv(Smem& smem, uint32_t s, uint32_t c0, uint32_t c1,
                             const cute::TmaDescriptor* tensor_map_kv, const cute::TmaDescriptor* tensor_map_sf_kv) {
    auto* dst = smem.kv[s];
    tma::copy<kHeadDim, kPage, 0, cutlass::float_e4m3_t, true>(
        tensor_map_kv, &smem.full_kv[s], reinterpret_cast<cutlass::float_e4m3_t*>(dst), 0, 0, 1, c0);
    tma::copy<kPage, 1, 0>(tensor_map_sf_kv, &smem.full_kv[s], smem.sf[s], 0, c0);
    if constexpr (kHas2) {
        tma::copy<kHeadDim, kPage, 0, cutlass::float_e4m3_t, true>(
            tensor_map_kv, &smem.full_kv[s], reinterpret_cast<cutlass::float_e4m3_t*>(dst + kPage * kHeadDim), 0, 0, 1, c1);
        tma::copy<kPage, 1, 0>(tensor_map_sf_kv, &smem.full_kv[s], smem.sf[s] + kPage, 0, c1);
        smem.full_kv[s].arrive_and_expect_tx(kKVBytes + kTileKeys * 4);
    } else {
        smem.full_kv[s].arrive_and_expect_tx(kKVBytes / 2 + kPage * 4);
    }
}

// pin 16 registers after a tcgen05.wait::ld (the compiler must not read them earlier)
#define H109_PIN16(a, o) asm volatile("" : "+f"(a[o+0]), "+f"(a[o+1]), "+f"(a[o+2]), "+f"(a[o+3]), "+f"(a[o+4]), \
    "+f"(a[o+5]), "+f"(a[o+6]), "+f"(a[o+7]), "+f"(a[o+8]), "+f"(a[o+9]), "+f"(a[o+10]), "+f"(a[o+11]), \
    "+f"(a[o+12]), "+f"(a[o+13]), "+f"(a[o+14]), "+f"(a[o+15]) :: "memory")

CUTLASS_DEVICE void wait_ld(float (&a)[kHeads]) {
    cutlass::arch::fence_view_async_tmem_load();
    H109_PIN16(a, 0);
    H109_PIN16(a, 16);
}

CUTLASS_DEVICE float reduce_row(const float (&accum)[kHeads], const float* w_row, float scale_kv) {
    auto sum_0 = make_float2(0, 0);
    auto sum_1 = make_float2(0, 0);
    #pragma unroll
    for (uint32_t j = 0; j < kHeads; j += 4) {
        const float4 wv = ptx::ld_shared(reinterpret_cast<const float4*>(w_row + j));
        {
            auto a_0 = make_float2(accum[j], accum[j + 1]);
            auto a_1 = make_float2(fabsf(accum[j]), fabsf(accum[j + 1]));
            sum_0 = __ffma2_rn(__fadd2_rn(a_0, a_1), make_float2(wv.x, wv.y), sum_0);
        }
        {
            auto a_0 = make_float2(accum[j + 2], accum[j + 3]);
            auto a_1 = make_float2(fabsf(accum[j + 2]), fabsf(accum[j + 3]));
            sum_1 = __ffma2_rn(__fadd2_rn(a_0, a_1), make_float2(wv.z, wv.w), sum_1);
        }
    }
    auto sum = __fadd2_rn(sum_0, sum_1);
    const float reduced = (sum.x + sum.y) / 2;
    return reduced * scale_kv;
}

// rows [LO, HI) of the tile in TMEM stage ts: double-buffered TMEM loads; releases the stage after the last load
#ifndef H109_WARP_ARRIVE
#define H109_WARP_ARRIVE 0
#endif
constexpr uint32_t kConsumerArrivals = H109_WARP_ARRIVE ? 8 : 256;   // per math pair

CUTLASS_DEVICE void consumer_arrive(Barrier& bar) {
    if constexpr (H109_WARP_ARRIVE) {
        __syncwarp();
        if (ptx::get_lane_idx() == 0) bar.arrive();
    } else {
        bar.arrive();
    }
}

// rows [LO, HI) of the tile in TMEM stage ts: double-buffered TMEM loads; releases the stage after the last load.
// probe: 32 = no TMEM loads (synthetic accumulators), 64 = TMEM loads only (no reduction)
#ifndef H109_PROBE_MODE
#define H109_PROBE_MODE 0
#endif
template <uint32_t LO, uint32_t HI>
CUTLASS_DEVICE void drain_rows(Smem& smem, uint32_t ts, const float* w_base, float scale_kv, bool valid,
                               float* out_col, uint32_t logits_stride) {
    float acc[2][kHeads];
    constexpr bool no_ld = H109_PROBE_MODE & 32u, ld_only = H109_PROBE_MODE & 64u;
    if constexpr (no_ld) {
        #pragma unroll
        for (uint32_t j = 0; j < kHeads; ++ j) { acc[0][j] = scale_kv * j; acc[1][j] = scale_kv + j; }
    } else {
        ptx::tmem_load_32dp32b<kHeads>(ts * UMMA_N + LO * kHeads, reinterpret_cast<uint32_t*>(acc[0]));
        wait_ld(acc[0]);
    }
    #pragma unroll
    for (uint32_t i = LO; i < HI; ++ i) {
        const uint32_t cur = (i - LO) & 1;
        if (i + 1 < HI) {
            if (not no_ld)
                ptx::tmem_load_32dp32b<kHeads>(ts * UMMA_N + (i + 1) * kHeads, reinterpret_cast<uint32_t*>(acc[cur ^ 1]));
        } else {
            ptx::tcgen05_before_thread_sync();
            consumer_arrive(smem.empty_tmem[ts]);
        }
        const float v = ld_only ? acc[cur][i] : reduce_row(acc[cur], w_base + i * kHeads, scale_kv);
        if (valid) out_col[static_cast<uint64_t>(i) * logits_stride] = v;
        if (i + 1 < HI and not no_ld) wait_ld(acc[cur ^ 1]);
    }
}

}  // namespace h109b1

extern "C" __device__ const uint32_t h109_paged_logits_b1_smem = sizeof(h109b1::Smem);

// sched: [0] grab counter (tiles past 2 * grid), [1] producers done; both 0 at launch, 0 again at exit.
// flags: bit 0 prewait (context length / block table / static tiles before griddepcontrol.wait; only when they
// are complete at launch), bit 1 launch_dependents at entry, bit 2 no dynamic grabs (static strided tiles only).
extern "C" __global__ __launch_bounds__(640, 1)
void h109_paged_logits_b1(const uint32_t logits_stride, const uint32_t block_table_width,
                          const uint32_t* context_lens, float* logits, const uint32_t* block_table,
                          uint32_t* sched, const uint32_t flags, unsigned long long* stamps,
                          const __grid_constant__ cute::TmaDescriptor tensor_map_q,
                          const __grid_constant__ cute::TmaDescriptor tensor_map_kv,
                          const __grid_constant__ cute::TmaDescriptor tensor_map_sf_kv,
                          const __grid_constant__ cute::TmaDescriptor tensor_map_weights) {
    using namespace h109b1;
    extern __shared__ __align__(1024) uint8_t smem_buffer[];
    auto& smem = *reinterpret_cast<Smem*>(smem_buffer);
    const uint32_t warp_idx = cutlass::canonical_warp_idx_sync();
    const uint32_t lane = ptx::get_lane_idx();
#if GLM53_C1_TP == 0
    uint32_t cta = blockIdx.x, grid = gridDim.x;
#else
    const uint32_t cta = blockIdx.x, grid = gridDim.x;
#endif  // GLM53_C1_TP
    const bool prewait = flags & 1u;
#ifdef SGL_GLM_VERIFY_STRIPED
    // 1M real tokens / 4 tokens per pool / 128 keys per tile <= 2048
    // tiles. On a full GB300 at most 16 tiles belong to each CTA.
    constexpr bool dynamic = false;
#else
    const bool dynamic = not (flags & 4u);
#endif
    const bool skip_epi = flags & 8u, skip_mma = flags & 16u;
    unsigned long long* st = stamps ? stamps + cta * 8 : nullptr;
    if (st and threadIdx.x == 0) st[0] = gtimer();
    if (flags & 2u)
        cudaTriggerProgrammaticLaunchCompletion();

    constexpr uint32_t kProd = 16, kMma = 17, kAlloc = 18;
    if (warp_idx == kProd and cute::elect_one_sync()) {
        cute::prefetch_tma_descriptor(&tensor_map_kv);
        cute::prefetch_tma_descriptor(&tensor_map_sf_kv);
        cute::prefetch_tma_descriptor(&tensor_map_q);
        cute::prefetch_tma_descriptor(&tensor_map_weights);
    }
    if (warp_idx == kMma and cute::elect_one_sync()) {
        smem.full_q.init(1);
        #pragma unroll
        for (uint32_t i = 0; i < kKVStages; ++ i) {
            smem.full_kv[i].init(1);
            smem.empty_kv[i].init(kConsumerArrivals);
        }
        #pragma unroll
        for (uint32_t i = 0; i < 2; ++ i) {
            smem.full_tmem[i].init(1);
            smem.empty_tmem[i].init(kConsumerArrivals);
        }
        cutlass::arch::fence_barrier_init();
    }
    if (warp_idx == kAlloc)
        cute::TMEM::Allocator1Sm().allocate(kTmemCols, &smem.tmem_ptr);
#if GLM53_C1_TP == 0
#if defined(SGL_GLM_VERIFY_BATCH)
    // The last warp shares the preexisting setup barrier with the MMA and
    // TMA producers. Reserve at least one CTA per request, including an
    // empty padded request. The rest follow a prefix sum of 128-key tiles.
    // A full warp can read all pooled lengths for five requests of MTP5.
    if (warp_idx == 19) {
        static_assert(kRows == 6);
        cudaGridDependencySynchronize();
        constexpr uint32_t mask = 0xffffffffu;
        const uint32_t bs = flags >> 8;
        const uint32_t len = lane < bs * kRows ? context_lens[lane] : 0u;
        const uint32_t first = lane < bs ? lane * kRows : 0u;
        uint32_t max_len = 0u;
        #pragma unroll
        for (uint32_t i = 0; i < kRows; ++i)
            max_len = max(max_len, __shfl_sync(mask, len, first + i));
        uint32_t prefix = lane < bs ? (max_len + kTileKeys - 1) / kTileKeys : 0u;
        #pragma unroll
        for (uint32_t i = 1; i <= 4; i <<= 1) {
            const uint32_t part = __shfl_up_sync(mask, prefix, i);
            if (lane >= i) prefix += part;
        }
        const uint32_t total = __shfl_sync(mask, prefix, bs - 1);
        const uint32_t end = (total == 0u || SGL_GLM_VERIFY_BATCH == 1)
            ? (lane + 1) * gridDim.x / bs
            : lane + 1 + (gridDim.x - bs) * prefix / total;
        const uint32_t b = __popc(__ballot_sync(mask, lane < bs && blockIdx.x >= end));
        const uint32_t lo = __shfl_sync(mask, end, b > 0 ? b - 1 : 0);
        const uint32_t hi = __shfl_sync(mask, end, b);
        const uint32_t base = b > 0 ? lo : 0u;
        const uint32_t n = __shfl_sync(mask, max_len, b);
        if (lane == 0) smem.batch = make_uint4(b, blockIdx.x - base, hi - base, n);
    }
#endif
    __syncthreads();
#if defined(SGL_GLM_VERIFY_BATCH)
    const uint4 group = smem.batch;
    cta = group.y;
    grid = group.z;
    const uint32_t start_row = group.x * kRows;
    block_table += static_cast<uint64_t>(start_row) * block_table_width;
    logits += static_cast<uint64_t>(start_row) * logits_stride;
#else
    constexpr uint32_t start_row = 0;
#endif
#else
    __syncthreads();
#endif  // GLM53_C1_TP
    if (st and threadIdx.x == 0) st[1] = gtimer();

    constexpr uint32_t kSpecRegs = 56, kMathRegs = 104;

    if (warp_idx >= kProd) {
        cutlass::arch::warpgroup_reg_dealloc<kSpecRegs>();
        if (warp_idx == kProd) {
            // ---------------- producer ----------------
            if (not prewait) cudaGridDependencySynchronize();
            // lanes 0..3: pages of the static tiles c, c + grid; lane 0: the first grab; all: the length
#ifdef SGL_GLM_VERIFY_STRIPED
            // Each lane reads one of this CTA's first 32 page IDs. The
            // tail loop below also covers grids smaller than 128 SMs.
            const uint32_t sp = 2 * (cta + (lane >> 1) * grid) + (lane & 1);
#if GLM53_C1_TP == 0
#if defined(SGL_GLM_VERIFY_BATCH)
            const uint32_t len = group.w;
#else
            const uint32_t len = __ldg(context_lens + (kRows - 1));
#endif
#else
            const uint32_t len = __ldg(context_lens + (kRows - 1));
#endif  // GLM53_C1_TP
            const uint32_t spec = sp < block_table_width ? __ldg(block_table + sp) : 0u;
#else
            const uint32_t sp = lane < 2 ? 2 * cta + lane : 2 * (cta + grid) + (lane - 2);
            const uint32_t len = __ldg(context_lens + (kRows - 1));
            const uint32_t spec = (lane < 4 and sp < block_table_width) ? __ldg(block_table + sp) : 0u;
#endif
            uint32_t grab = 0;
            if (dynamic and lane == 0) grab = atomicAdd(sched, 2u);
            const uint32_t np = (len + kPage - 1) / kPage;
            const uint32_t T = (len + kTileKeys - 1) / kTileKeys;
            if (st and lane == 0) st[2] = gtimer();
            uint32_t k = 0;
            auto put = [&](uint32_t f, uint32_t c0, uint32_t c1, bool wait_empty) {
                const uint32_t s = k % kKVStages, ph = (k / kKVStages) & 1;
                if (cute::elect_one_sync()) {
                    if (wait_empty) smem.empty_kv[s].wait(ph ^ 1);
                    smem.tile[s] = f;
                    if (2 * f + 1 < np) issue_kv<true>(smem, s, c0, c1, &tensor_map_kv, &tensor_map_sf_kv);
                    else issue_kv<false>(smem, s, c0, c1, &tensor_map_kv, &tensor_map_sf_kv);
                }
                __syncwarp();
                ++ k;
            };
            auto load_q = [&]() {
                if (cute::elect_one_sync()) {
                    tma::copy<kHeadDim, UMMA_N, 0>(&tensor_map_q, &smem.full_q,
#if GLM53_C1_TP == 0
                                                    reinterpret_cast<cutlass::float_e4m3_t*>(smem.q), 0, start_row * kHeads);
                    tma::copy<kHeads, kRows, 0>(&tensor_map_weights, &smem.full_q, smem.w, 0, start_row);
#else
                                                    reinterpret_cast<cutlass::float_e4m3_t*>(smem.q), 0, 0);
                    tma::copy<kHeads, kRows, 0>(&tensor_map_weights, &smem.full_q, smem.w, 0, 0);
#endif  // GLM53_C1_TP
                    smem.full_q.arrive_and_expect_tx(kQBytes + kRows * kHeads * 4);
                }
                __syncwarp();
            };
            if (not prewait) load_q();
            // static tiles (first ring pass: no empty waits)
            #pragma unroll
            for (uint32_t j = 0; j < 2; ++ j) {
                const uint32_t f = cta + j * grid;
                const uint32_t c0 = __shfl_sync(0xffffffffu, spec, 2 * j);
                const uint32_t c1 = __shfl_sync(0xffffffffu, spec, 2 * j + 1);
                if (f < T) put(f, c0, 2 * f + 1 < np ? c1 : 0u, false);
            }
            if (prewait) { cudaGridDependencySynchronize(); load_q(); }
            if (st and lane == 0) st[3] = gtimer();
            // dynamic tiles, grabbed in pairs, one grab ahead
            if (dynamic) {
                uint32_t base = __shfl_sync(0xffffffffu, grab, 0);
                while (2 * grid + base < T) {
                    const uint32_t f0 = 2 * grid + base;
                    uint32_t nxt = 0;
                    if (lane == 0) nxt = atomicAdd(sched, 2u);
                    // lanes 0..3: pages 2f0 .. 2f0 + 3
                    const uint32_t pg = 2 * f0 + lane;
                    const uint32_t cc = (lane < 4 and pg < np) ? __ldg(block_table + pg) : 0u;
                    #pragma unroll
                    for (uint32_t j = 0; j < 2; ++ j) {
                        const uint32_t f = f0 + j;
                        const uint32_t c0 = __shfl_sync(0xffffffffu, cc, 2 * j);
                        const uint32_t c1 = __shfl_sync(0xffffffffu, cc, 2 * j + 1);
                        if (f < T) put(f, c0, c1, true);
                    }
                    base = __shfl_sync(0xffffffffu, nxt, 0);
                }
            } else {
#ifdef SGL_GLM_VERIFY_STRIPED
                // No scheduler atomics and no page-table dependencies within
                // the main issue loop. Keep the first two tiles before the
                // optional grid dependency wait, as in the original kernel.
                for (uint32_t j = 2; j < 16; ++j) {
                    const uint32_t f = cta + j * grid;
                    if (f >= T) break;
                    const uint32_t c0 = __shfl_sync(0xffffffffu, spec, 2 * j);
                    const uint32_t c1 = __shfl_sync(0xffffffffu, spec, 2 * j + 1);
                    put(f, c0, c1, j >= kKVStages);
                }
                for (uint32_t f = cta + 16 * grid; f < T; f += grid) {
#else
                for (uint32_t f = cta + 2 * grid; f < T; f += grid) {
#endif
                    const uint32_t pg = 2 * f + lane;
                    const uint32_t cc = (lane < 2 and pg < np) ? __ldg(block_table + pg) : 0u;
                    put(f, __shfl_sync(0xffffffffu, cc, 0), __shfl_sync(0xffffffffu, cc, 1), true);
                }
            }
            // two sentinels (one per math pair; the MMA warp stops at the first)
            #pragma unroll
            for (uint32_t j = 0; j < 2; ++ j) {
                const uint32_t s = k % kKVStages, ph = (k / kKVStages) & 1;
                if (cute::elect_one_sync()) {
                    if (k >= kKVStages) smem.empty_kv[s].wait(ph ^ 1);
                    smem.tile[s] = kSentinel;
                    smem.full_kv[s].arrive();
                }
                __syncwarp();
                ++ k;
            }
            if (dynamic and lane == 0) {
                __threadfence();
                if (atomicAdd(sched + 1, 1u) == grid - 1) {
                    atomicExch(sched, 0u);
                    atomicExch(sched + 1, 0u);
                }
            }
            if (st and lane == 0) st[4] = gtimer();
        } else if (warp_idx == kMma) {
            // ---------------- MMA issuer ----------------
            cudaGridDependencySynchronize();
            const auto instr_desc = cute::UMMA::make_instr_desc<cutlass::float_e4m3_t, cutlass::float_e4m3_t, float,
                                                                 UMMA_M, UMMA_N, cute::UMMA::Major::K, cute::UMMA::Major::K>();
            const auto runtime_instr_desc = cute::UMMA::make_runtime_instr_desc(instr_desc);
            bool have_q = false;
            uint32_t n = 0;
            for (uint32_t k = 0; ; ++ k) {
                const uint32_t s = k % kKVStages, ph = (k / kKVStages) & 1;
                smem.full_kv[s].wait(ph);
                if (smem.tile[s] == kSentinel) break;
                if (not have_q) { smem.full_q.wait(0); have_q = true; }
                const uint32_t ts = k & 1, tph = (k >> 1) & 1;
                smem.empty_tmem[ts].wait(tph ^ 1);
                ptx::tcgen05_after_thread_sync();
                if (cute::elect_one_sync()) {
                    if (not skip_mma)
                    #pragma unroll
                    for (uint32_t kk = 0; kk < kHeadDim / UMMA_K; ++ kk) {
                        auto a_desc = mma::sm100::make_umma_desc<cute::UMMA::Major::K, 0, kHeadDim, kHeadDim>(
                            reinterpret_cast<cutlass::float_e4m3_t*>(smem.kv[s]), 0, kk * UMMA_K);
                        auto b_desc = mma::sm100::make_umma_desc<cute::UMMA::Major::K, 0, kHeadDim, kHeadDim>(
                            reinterpret_cast<cutlass::float_e4m3_t*>(smem.q), 0, kk * UMMA_K);
                        ptx::SM100_MMA_F8F6F4_SS::fma(a_desc, b_desc, ts * UMMA_N, kk, runtime_instr_desc);
                    }
                    ptx::umma_arrive_no_elect(smem.full_tmem[ts]);
                }
                __syncwarp();
                ++ n;
            }
            if (st and lane == 0) { st[5] = gtimer(); st[7] = n; }
        }
    } else {
        // ---------------- math: pair p drains TMEM stage p (tiles k = p, p + 2, ...), half h takes rows ----------------
        cutlass::arch::warpgroup_reg_alloc<kMathRegs>();
        const uint32_t wg = warp_idx / 4, pair = wg / 2, half = wg % 2;
        const uint32_t key = (warp_idx % 4) * 32 + lane;
        cudaGridDependencySynchronize();
#if GLM53_C1_TP == 0
#if defined(SGL_GLM_VERIFY_BATCH)
        const uint32_t len = group.w;
#else
        const uint32_t len = __ldg(context_lens + (kRows - 1));
#endif
#else
        const uint32_t len = __ldg(context_lens + (kRows - 1));
#endif  // GLM53_C1_TP
        const uint32_t np = (len + kPage - 1) / kPage;
        bool have_q = false;
        for (uint32_t k = pair; ; k += 2) {
            const uint32_t s = k % kKVStages, ph = (k / kKVStages) & 1;
            smem.full_kv[s].wait(ph);
            const uint32_t f = smem.tile[s];
            if (f == kSentinel) break;
            if (not have_q) { smem.full_q.wait(0); have_q = true; }
            const uint32_t ts = pair, tph = (k >> 1) & 1;
            smem.full_tmem[ts].wait(tph);
            ptx::tcgen05_after_thread_sync();
            const float scale_kv = ptx::ld_shared(smem.sf[s] + key);
            cutlass::arch::fence_view_async_shared();
            consumer_arrive(smem.empty_kv[s]);
            if (skip_epi) {
                ptx::tcgen05_before_thread_sync();
                consumer_arrive(smem.empty_tmem[ts]);
                continue;
            }
            const bool valid = key < kPage or 2 * f + 1 < np;
            float* out_col = logits + static_cast<uint64_t>(f) * kTileKeys + key;
            if (half == 0)
                drain_rows<0, kRowsLo>(smem, ts, smem.w, scale_kv, valid, out_col, logits_stride);
            else
                drain_rows<kRowsLo, kRows>(smem, ts, smem.w, scale_kv, valid, out_col, logits_stride);
        }
        cutlass::arch::NamedBarrier(kMathThreads, 0).sync();
        if (st and threadIdx.x == 0) st[6] = gtimer();
        if (warp_idx == 0)
            cute::TMEM::Allocator1Sm().free(0, kTmemCols);
    }
}
