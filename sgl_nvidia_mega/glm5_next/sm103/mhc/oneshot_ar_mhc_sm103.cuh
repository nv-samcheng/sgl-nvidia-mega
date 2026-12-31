// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// Fused Intra-Tray NVLink 1-Shot Rotating-Sentinel AllReduce + Single-Pass mHC Boundary
// AND Fused AR + RMSNorm(4096) for GB300 SM103.
//
// Targets GLM-5.3-Flash NVFP4 low-concurrency (TP2 & TP4, M = 1..32):
//   H = 4096, hc_mult = 4 (K = 16384), MIX = 24, sinkhorn_iters = 20, BF16 IO.
//
// Key optimizations:
//   1. Zero standalone AR launch: eliminates 90x standalone custom AR launches/step.
//   2. Zero x_reduced HBM round-trip: partial reduction stays in registers and
//      feeds exact FP32 hc_post directly (rounded to BF16 first for bit-exact
//      parity with standalone custom BF16 all-reduce + single-pass mHC).
//   3. Latency hiding: NVLink 1-shot flight (~1.5-2.0 us) overlaps with
//      quiescent-slot re-arm, hc_fn prefetch, prev_post/prev_comb loads, and
//      4-stream R_in[0..3] loads.
//   4. 100% CUDA-graph safe across dynamic M bucket switches: monotonic per-row
//      step counter `row_steps[t]` read by all kSplitsK CTAs of row t and
//      advanced once by the winning CTA after the acq_rel ticket barrier.

#pragma once
#include <utility>

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <vector>

namespace oneshot_ar_mhc {

constexpr int kHidden = 4096;
constexpr int kHcMult = 4;
constexpr int kDimK = kHidden * kHcMult;  // 16384
constexpr int kMix = 24;
constexpr int kChannels = 25;
constexpr int kPartStride = 32;
constexpr int kRowVecs = kHidden / 8;     // 512 uint4s per row
constexpr uint32_t kSentU16 = 0x8000u;    // -0.0bf16 sentinel
constexpr uint32_t kSentU32 = 0x80008000u;
constexpr uint32_t kPollTimerStride = 16;
#if GLM53_C1_TP == 8 && defined(ARMHC_TP8_SLOT_POLL)
// The TP8 multicast relay maps four slots, each with one lane per sender.
// init_mnnvl8_ring checks this geometry before any graph captures the buffers.
constexpr int kMc8Rows = 32;
constexpr int64_t kMc8Lane = kMc8Rows * kRowVecs;
constexpr int64_t kMc8Slot = 8 * kMc8Lane;
#endif

#ifdef ARMHC_TP16_SLOT_POLL

#if GLM53_C1_TP == 16
// _init_tp16 maps four slots, each with one eight-row lane per sender.
// init_mnnvl16_ring checks the row capacity before the first launch.
constexpr int kMc16Rows = 8;
constexpr int64_t kMc16Lane = kMc16Rows * kRowVecs;
constexpr int64_t kMc16Slot = 16 * kMc16Lane;
#endif
#endif

// ============================================================================
// PTX primitives
// ============================================================================

__device__ __forceinline__ float div_full(float a, float b) {
    float r;
    asm("div.full.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
    return r;
}

__device__ __forceinline__ float sqrt_approx_ftz(float a) {
    float r;
    asm("sqrt.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(a));
    return r;
}

__device__ __forceinline__ float ex2_approx(float a) {
    float r;
    asm("ex2.approx.f32 %0, %1;" : "=f"(r) : "f"(a));
    return r;
}

__device__ __forceinline__ float fma_rn(float a, float b, float c) {
    float r;
    asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(r) : "f"(a), "f"(b), "f"(c));
    return r;
}

__device__ __forceinline__ float add_f32(float a, float b) {
    float r;
    asm("add.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
    return r;
}

__device__ __forceinline__ float sub_f32(float a, float b) {
    float r;
    asm("sub.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
    return r;
}

__device__ __forceinline__ float mul_f32(float a, float b) {
    float r;
    asm("mul.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
    return r;
}

__device__ __forceinline__ float max_f32(float a, float b) {
    float r;
    asm("max.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
    return r;
}

__device__ __forceinline__ float bfly(float v, int mask) {
    return __shfl_xor_sync(0xffffffffu, v, mask, 32);
}

__device__ __forceinline__ float ld_global_cg_f1(const float* ptr) {
    float v;
    asm("ld.global.cg.f32 %0, [%1];" : "=f"(v) : "l"(ptr));
    return v;
}

__device__ __forceinline__ uint4 ld_global_cg_u4(const void* ptr) {
    uint4 v;
    asm("ld.global.cg.v4.u32 {%0, %1, %2, %3}, [%4];"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(ptr));
    return v;
}

__device__ __forceinline__ float4 ld_global_cg_f4(const float4* ptr) {
    float4 v;
    asm("ld.global.cg.v4.f32 {%0, %1, %2, %3}, [%4];"
        : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
        : "l"(ptr));
    return v;
}

__device__ __forceinline__ float4 ld_global_nc_f4(const float* ptr) {
    float4 v;
    asm("ld.global.nc.v4.f32 {%0, %1, %2, %3}, [%4];"
        : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
        : "l"(ptr));
    return v;
}

__device__ __forceinline__ uint32_t atomic_add_acq_rel_gpu(uint32_t* addr, uint32_t val) {
    uint32_t old;
    asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], %2;"
                 : "=r"(old)
                 : "l"(addr), "r"(val)
                 : "memory");
    return old;
}

__device__ __forceinline__ void st_release_gpu_u32(uint32_t* addr, uint32_t val) {
    asm volatile("st.release.gpu.global.u32 [%0], %1;" ::"l"(addr), "r"(val) : "memory");
}

__device__ __forceinline__ uint32_t ld_acquire_gpu_u32(const uint32_t* addr) {
    uint32_t v;
    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(addr) : "memory");
    return v;
}

__device__ __forceinline__ void pdl_wait() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}

__device__ __forceinline__ void pdl_trigger() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

__device__ __forceinline__ unsigned long long global_timer_ns() {
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)::"memory");
    return t;
}

// ---- opt/ar-mhc phase profiler (compile-time, -DARMHC_PROF; zero cost when off).
// Row 0 / CTA 0 / thread 0 (cluster kernel) or the last CTA's thread 0 (KERNEL 1) records
// %globaltimer and clock64 at phase points; written at g_armhc_prof[step & 63][0..15 | 16..31].
#ifdef ARMHC_PROF
__device__ unsigned long long g_armhc_prof[64][32];
#define ARMHC_PROF_DECL(cond) const bool prof_on_ = (cond); unsigned long long pg_[16] = {0}, pc_[16] = {0}
#define ARMHC_TS(i) do { if (prof_on_) { pg_[i] = global_timer_ns(); pc_[i] = clock64(); } } while (0)
#define ARMHC_PROF_FLUSH(cond, stepv) do { if (prof_on_ && (cond)) { _Pragma("unroll") for (int i_ = 0; i_ < 16; ++i_) { \
    g_armhc_prof[(stepv) & 63u][i_] = pg_[i_]; g_armhc_prof[(stepv) & 63u][16 + i_] = pc_[i_]; } } } while (0)
#else
#define ARMHC_PROF_DECL(cond) do {} while (0)
#define ARMHC_TS(i) do {} while (0)
#define ARMHC_PROF_FLUSH(cond, stepv) do {} while (0)
#endif

struct PollDeadline {
    unsigned long long start = 0;
    uint32_t iters = 0;
    __device__ __forceinline__ bool expired(unsigned long long limit_ns) {
        if ((++iters & (kPollTimerStride - 1)) != 0) return false;
        const unsigned long long now = global_timer_ns();
        if (start == 0) {
            start = now;
            return false;
        }
        return (now - start) > limit_ns;
    }
};

// Rotating-sentinel P2P helpers (system scope)
__device__ __forceinline__ uint32_t canon_bf16x2(uint32_t x) {
    uint32_t lo = x & 0x0000FFFFu;
    uint32_t hi = x & 0xFFFF0000u;
    lo = (lo == 0x00008000u) ? 0u : lo;
    hi = (hi == 0x80000000u) ? 0u : hi;
    return lo | hi;
}

__device__ __forceinline__ uint4 canon_u4(uint4 v) {
    return make_uint4(
        canon_bf16x2(v.x), canon_bf16x2(v.y), canon_bf16x2(v.z), canon_bf16x2(v.w));
}

__device__ __forceinline__ bool has_sentinel_u32(uint32_t x) {
    return ((x & 0x0000FFFFu) == kSentU16) || ((x >> 16) == kSentU16);
}

__device__ __forceinline__ bool has_sentinel_u4(uint4 v) {
    return has_sentinel_u32(v.x) || has_sentinel_u32(v.y) ||
           has_sentinel_u32(v.z) || has_sentinel_u32(v.w);
}

__device__ __forceinline__ void st_sys_u4(uint4* addr, uint4 val) {
    asm volatile("st.relaxed.sys.global.v4.b32 [%4], {%0, %1, %2, %3};"
                 :
                 : "r"(val.x), "r"(val.y), "r"(val.z), "r"(val.w), "l"(addr)
                 : "memory");
}

__device__ __forceinline__ uint4 ld_sys_u4(const uint4* addr) {
    uint4 val;
    asm volatile("ld.relaxed.sys.global.v4.b32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(val.x), "=r"(val.y), "=r"(val.z), "=r"(val.w)
                 : "l"(addr)
                 : "memory");
    return val;
}

// H123 PPOLL2 (-DARMHC_PPOLL2): parallel lane poll as "check every pending lane, then reload every lane still
// holding the sentinel", instead of reloading each lane right after its own check. Same loads, same final
// (first non-sentinel) values, same rank-order sum afterwards: bit-identical outputs. Measured on the 2-tray
// W8 96-CTA exchange (kb-h123i lat8g xchg7): store -> seen one-way 2.95 -> 1.74 us, poll 3.46 -> 2.3 us.
template <int kN>
__device__ __forceinline__ void ppoll2_wait(uint4 (&rq)[kN], const uint4* base, int64_t lane_stride_u4,
                                            uint32_t need, unsigned long long deadline_ns) {
    PollDeadline dl;
    while (true) {
        #pragma unroll
        for (int r = 0; r < kN; ++r) {
            if (((need >> r) & 1u) && !has_sentinel_u4(rq[r])) need &= ~(1u << r);
        }
        if (need == 0u) break;
        if (dl.expired(deadline_ns)) __trap();
        #pragma unroll
        for (int r = 0; r < kN; ++r) {
            if ((need >> r) & 1u) rq[r] = ld_sys_u4(base + static_cast<int64_t>(r) * lane_stride_u4);
        }
    }
}

__device__ __forceinline__ void multimem_st_sys_u4(uint4* mc_addr, uint4 val) {
    asm volatile("multimem.st.relaxed.sys.global.v4.bf16x2 [%0], {%1, %2, %3, %4};"
                 :
                 : "l"(mc_addr), "r"(val.x), "r"(val.y), "r"(val.z), "r"(val.w)
                 : "memory");
}

__device__ __forceinline__ void acc_u4_fp32(float acc[8], uint4 v) {
    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&v);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 f = __bfloat1622float2(b2[i]);
        acc[2 * i + 0] += f.x;
        acc[2 * i + 1] += f.y;
    }
}

__device__ __forceinline__ uint4 pack_fp32_to_u4(const float acc[8]) {
    uint4 out;
    __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&out);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        o2[i] = __float22bfloat162_rn(make_float2(acc[2 * i + 0], acc[2 * i + 1]));
    }
    return out;
}

// ============================================================================
// Exact Sinkhorn-20 (16-lane half-warp)
// ============================================================================

template <int kSinkhornIters>
__device__ __forceinline__ float sinkhorn_16lane_core(
    int l16,
    const float* __restrict__ mix_row,
    const float* __restrict__ hc_scale,
    const float* __restrict__ hc_base,
    int global_row,
    bool valid,
    float* __restrict__ next_post_out,
    float* __restrict__ next_comb_out,
    float rms_eps,
    float hc_eps,
    float hc_post_mult) {
    const int k = l16 & 3;
    const int j = l16 >> 2;

    const float sq     = mix_row[24];
    const float a_pre  = mix_row[k];
    const float a_post = mix_row[4 + k];
    const float a_comb = mix_row[8 + j * 4 + k];

    constexpr float kInvK = 1.0f / static_cast<float>(kDimK);
    constexpr float kNegLog2e = -1.44269502162933349609375f;
    constexpr float kLog2e    =  1.44269502162933349609375f;

    const float rsqrt_s = div_full(1.0f, sqrt_approx_ftz(fma_rn(kInvK, sq, rms_eps)));
    const float s0 = __ldg(hc_scale + 0);
    const float s1 = __ldg(hc_scale + 1);
    const float s2 = __ldg(hc_scale + 2);

    float x_pre = fma_rn(mul_f32(a_pre, rsqrt_s), s0, __ldg(hc_base + k));
    const float pre = add_f32(div_full(1.0f, add_f32(ex2_approx(mul_f32(x_pre, kNegLog2e)), 1.0f)), hc_eps);

    float x_post = fma_rn(mul_f32(a_post, rsqrt_s), s1, __ldg(hc_base + 4 + k));
    float post = div_full(1.0f, add_f32(ex2_approx(mul_f32(x_post, kNegLog2e)), 1.0f));
    post = mul_f32(post, hc_post_mult);

    float c = fma_rn(mul_f32(a_comb, rsqrt_s), s2, __ldg(hc_base + 8 + j * 4 + k));

    float m = max_f32(c, bfly(c, 2));
    m = max_f32(m, bfly(m, 1));
    c = ex2_approx(mul_f32(sub_f32(c, m), kLog2e));

    float t = add_f32(c, bfly(c, 2));
    t = add_f32(t, bfly(t, 1));
    c = add_f32(div_full(c, t), hc_eps);

    t = add_f32(c, bfly(c, 8));
    t = add_f32(t, bfly(t, 4));
    c = div_full(c, add_f32(t, hc_eps));

    #pragma unroll 1
    for (int it = 1; it < kSinkhornIters; ++it) {
        t = add_f32(c, bfly(c, 2));
        t = add_f32(t, bfly(t, 1));
        c = div_full(c, add_f32(t, hc_eps));

        t = add_f32(c, bfly(c, 8));
        t = add_f32(t, bfly(t, 4));
        c = div_full(c, add_f32(t, hc_eps));
    }

    if (valid) {
        if (l16 < 4) {
            next_post_out[static_cast<int64_t>(global_row) * 4 + k] = post;
        }
        next_comb_out[static_cast<int64_t>(global_row) * 16 + j * 4 + k] = c;
    }
    return pre;
}

// ============================================================================
// KERNEL 1: Fused 1-Shot Rotating-Sentinel AR + Single-Pass mHC Boundary
// ============================================================================

struct OneshotArMhcParams {
    const __nv_bfloat16* x_local;      // [M, 4096] local partial (kDeferredMode == 0)
    const __nv_bfloat16* moe_routed;   // [num_permuted, 4096] BF16 (kDeferredMode == 1)
    const void* moe_weights;           // [M, top_k] BF16 or FP32
    const int32_t* moe_perm_idx;       // [M, top_k] int32 (<0 skipped)
    float* moe_fp32;                   // [M, 4096] FP32 atomic buffer (kDeferredMode == 2, zeroed in-place!)
    const __nv_bfloat16* moe_shared;   // [M, 4096] BF16 or nullptr
    int moe_top_k;
    int moe_weights_fp32;
    int moe_weights_row_stride;
    int moe_perm_row_stride;
    const __nv_bfloat16* residual;     // [M, 4, 4096]
    const float* prev_post;            // [M, 4]
    const float* prev_comb;            // [M, 4, 4]
    const float* hc_fn;                // [24, 16384]
    const float* hc_scale;             // [3]
    const float* hc_base;              // [24]
    const __nv_bfloat16* norm_weight;  // [4096]
    __nv_bfloat16* residual_out;       // [M, 4, 4096]
    __nv_bfloat16* x_normed;           // [M, 4096]
    float* next_post;                  // [M, 4]
    float* next_comb;                  // [M, 4, 4]
    float* part_ws;                    // [M * S_K * 32]
    uint32_t* tickets;                 // [M]
    // Symmetric IPC rotating-sentinel ring buffers:
    //   TP2: [4, MAX_M, 512] uint4 -> slot_stride_u4 = MAX_M * 512, lane_stride_u4 = 0
    //   TP4: [4, 3, MAX_M, 512] uint4 -> lane_stride_u4 = MAX_M * 512, slot_stride_u4 = 3 * MAX_M * 512
    uint4* my_buf;
    uint4* peer_buf[3];                // cyclic send order: peer_buf[d-1] = (rank + d) % W
    uint32_t* row_steps;               // [MAX_M] monotonic per-row step counter
    int64_t slot_stride_u4;
    int64_t lane_stride_u4;
    int M;
    unsigned long long deadline_ns;
    float rms_eps;
    float hc_eps;
    float norm_eps;
    float hc_post_mult;
    // opt/ar-mhc deferred Sinkhorn (cluster kernel only; KERNEL 1 requires both 0):
    //   comb_in_raw:  prev_comb holds the 16 pre-softmax comb logits written by a producer with
    //                 comb_out_raw; this kernel runs softmax + Sinkhorn on them (in every CTA,
    //                 overlapped with the AR) before hc_post.
    //   comb_out_raw: write the 16 comb logits to next_comb instead of the Sinkhorn result
    //                 (the consumer finishes it; finalize_raw_comb() for any other reader).
    int comb_in_raw;
    int comb_out_raw;
    // H80 TP8 cluster ring (kWorldSize == 8 only): MNNVL fabric ring [4][8][MAX_M][512] uint4, lane = sender rank.
    uint4* mc_buf;                     // NVSwitch multicast mapping of the ring (nullptr: 7 unicast stores)
    uint4* peer8[8];                   // unicast mapping of every rank's ring (peer8[rank] == my_buf)
    int rank;
};

#if GLM53_C1_TP == 0
// Reuse the TP4 snapshot and coefficient helpers for the eight-split path.
__device__ __forceinline__ uint4 tp4_canon(uint4 v);
__device__ __forceinline__ void tp4_poll(float acc[8], const uint4* ptr, int64_t stride,
                                        unsigned long long deadline_ns);
template <int kSinkhornIters>
__device__ __forceinline__ float tp4_sinkhorn(float c, float hc_eps);
template <int kSinkhornIters>
__device__ __forceinline__ float sinkhorn_tail_16lane(float c, float hc_eps);
__device__ __forceinline__ float mhc_head_16lane(
    int l16, const float* __restrict__ mix_row, const float* __restrict__ hc_scale,
    const float* __restrict__ hc_base, float rms_eps, float hc_eps, float hc_post_mult,
    float& post_out, float& c_out);

template <int kWorldSize, int kSplitsK, int kSinkhornIters = 20, bool kUsePDL = true, int kDeferredMode = 0, int kWide = 0>
#else
template <int kWorldSize, int kSplitsK, int kSinkhornIters = 20, bool kUsePDL = true, int kDeferredMode = 0>
#endif  // GLM53_C1_TP
__global__ __launch_bounds__(128) void oneshot_ar_mhc_kernel(
    const __grid_constant__ OneshotArMhcParams p) {
    static_assert(kWorldSize == 2 || kWorldSize == 4);
    static_assert(kHidden % kSplitsK == 0 && (kHidden / kSplitsK) % 128 == 0);
    constexpr int kHSlice = kHidden / kSplitsK;     // 128, 256, 512, or 1024
    constexpr int kArThr = kHSlice / 8;             // 16, 32, 64, or 128 uint4 threads
    constexpr int kDotIters = kHSlice / 128;        // 1, 2, 4, or 8

    const int tid = threadIdx.x;   // 0..127
    const int warp = tid >> 5;     // 0..3
    const int lane = tid & 31;     // 0..31
    const int s = blockIdx.x;      // 0..kSplitsK-1
    const int t = blockIdx.y;      // 0..M-1
    const int h_base = s * kHSlice;

    __shared__ __align__(128) __nv_bfloat16 smem_r[4][kHSlice];
    __shared__ float smem_sq[4];
    __shared__ float smem_mix[32];
    __shared__ float smem_pre[4];
    __shared__ int is_last_cta;
#if GLM53_C1_TP == 0
    static_assert(!kWide || (kUsePDL && kWorldSize == 4 && kSplitsK == 8 && kArThr == 64));
    constexpr int kLookAhead = kWide > 1 ? kWide : 1;
    __shared__ float wide_comb[kWide ? 16 : 1];
#endif  // GLM53_C1_TP
    ARMHC_PROF_DECL(t == 0 && tid == 0);
    ARMHC_TS(0);

    // 4 warps -> 6 channels/warp
    const float* fn[6];
    #pragma unroll
    for (int c = 0; c < 6; ++c) {
        fn[c] = p.hc_fn + static_cast<int64_t>(warp + c * 4) * kDimK;
    }

    // Prefetch st=0, it=0 hc_fn weights BEFORE PDL wait!
    float4 w_cur[6];
    #pragma unroll
    for (int c = 0; c < 6; ++c) {
        w_cur[c] = ld_global_nc_f4(fn[c] + h_base + lane * 4);
    }

#if GLM53_C1_TP == 0
    float4 stages[kLookAhead][6];
    if constexpr (kLookAhead > 1) {
        #pragma unroll
        for (int q = 1; q < kLookAhead; ++q) {
            const int off = (q / kDotIters) * kHidden + h_base + (q % kDotIters) * 128 + lane * 4;
            #pragma unroll
            for (int c = 0; c < 6; ++c) stages[q][c] = ld_global_nc_f4(fn[c]+off);
        }
    }
#endif  // GLM53_C1_TP
    if constexpr (kUsePDL) {
        pdl_wait();
#if GLM53_C1_TP == 0
        if constexpr (kWide) pdl_trigger();
    }
    // The two exchange warps read the previous head after the producer has
    // applied Sinkhorn. Only warp 2 computes the coefficients.
    if (kWide && p.comb_in_raw && warp == 2) {
        const float raw = p.prev_comb[static_cast<int64_t>(t) * 16 + (lane & 15)];
        const float done = (p.hc_eps >= 1.e-6f && p.hc_eps <= 1.e-3f) ?
            tp4_sinkhorn<kSinkhornIters>(raw, p.hc_eps) :
            sinkhorn_tail_16lane<kSinkhornIters>(raw, p.hc_eps);
        if (lane < 16) wide_comb[lane] = done;
        asm volatile("barrier.cta.arrive 1, 96;" ::: "memory");
#endif  // GLM53_C1_TP
    }
    ARMHC_TS(1);

    // Monotonic per-row step counter (acquire-read after PDL wait, release-updated by winning CTA)
    const uint32_t step = ld_acquire_gpu_u32(p.row_steps + t);
    const uint32_t slot = step & 3u;
    const uint32_t clear_slot = (step + 2u) & 3u;

    // Phase 0 + 1a: Fused 1-Shot Sentinel AR + exact hc_post (overlapped with R_in loads)
    float sq_local = 0.0f;
    if (tid < kArThr) {
        const int h_off = h_base + tid * 8;
        const int64_t vec_off = static_cast<int64_t>(t) * kRowVecs + (h_off >> 3);

        // 1. Load local partial (or fold deferred MoE finalize / FP32 zero + shared add!) and IMMEDIATELY fire NVLink P2P writes to peers
        uint4 local_u4;
        if constexpr (kDeferredMode == 2) {
            float4* fp32_ptr = reinterpret_cast<float4*>(
                p.moe_fp32 + static_cast<int64_t>(t) * kHidden + h_off);
            float4 f0 = ld_global_cg_f4(fp32_ptr + 0);
            float4 f1 = ld_global_cg_f4(fp32_ptr + 1);
            const float4 z4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            fp32_ptr[0] = z4;
            fp32_ptr[1] = z4;
            float local_acc[8] = {f0.x, f0.y, f0.z, f0.w, f1.x, f1.y, f1.z, f1.w};
            if (p.moe_shared != nullptr) {
                const uint4 sh_u4 = reinterpret_cast<const uint4*>(p.moe_shared)[vec_off];
                const __nv_bfloat162* s2 = reinterpret_cast<const __nv_bfloat162*>(&sh_u4);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    float2 sf = __bfloat1622float2(s2[i]);
                    local_acc[2 * i + 0] = add_f32(local_acc[2 * i + 0], sf.x);
                    local_acc[2 * i + 1] = add_f32(local_acc[2 * i + 1], sf.y);
                }
            }
            local_u4 = pack_fp32_to_u4(local_acc);
        } else if constexpr (kDeferredMode == 1) {
            float local_acc[8];
            if (p.moe_shared != nullptr) {
                const uint4 sh_u4 = reinterpret_cast<const uint4*>(p.moe_shared)[vec_off];
                const __nv_bfloat162* s2 = reinterpret_cast<const __nv_bfloat162*>(&sh_u4);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    float2 f = __bfloat1622float2(s2[i]);
                    local_acc[2 * i + 0] = f.x;
                    local_acc[2 * i + 1] = f.y;
                }
            } else {
                #pragma unroll
                for (int i = 0; i < 8; ++i) local_acc[i] = 0.0f;
            }
            const int row_w = t * p.moe_weights_row_stride;
            const int row_p = t * p.moe_perm_row_stride;
            const int h_vec = h_off >> 3;
            if (p.moe_top_k == 8) {
                int pidx[8];
                float ew[8];
                #pragma unroll
                for (int e = 0; e < 8; ++e) {
                    pidx[e] = __ldg(p.moe_perm_idx + row_p + e);
                    ew[e] = p.moe_weights_fp32
                        ? __ldg(reinterpret_cast<const float*>(p.moe_weights) + row_w + e)
                        : __bfloat162float(__ldg(reinterpret_cast<const __nv_bfloat16*>(p.moe_weights) + row_w + e));
                }
                uint4 r_u4[8];
                #pragma unroll
                for (int e = 0; e < 8; ++e) {
                    if (pidx[e] >= 0) {
                        const int64_t r_vec_off = static_cast<int64_t>(pidx[e]) * kRowVecs + h_vec;
                        r_u4[e] = reinterpret_cast<const uint4*>(p.moe_routed)[r_vec_off];
                    }
                }
                #pragma unroll
                for (int e = 0; e < 8; ++e) {
                    if (pidx[e] < 0) continue;
                    const float w = ew[e];
                    const __nv_bfloat162* r2 = reinterpret_cast<const __nv_bfloat162*>(&r_u4[e]);
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        float2 f = __bfloat1622float2(r2[i]);
                        local_acc[2 * i + 0] = __fmaf_rn(f.x, w, local_acc[2 * i + 0]);
                        local_acc[2 * i + 1] = __fmaf_rn(f.y, w, local_acc[2 * i + 1]);
                    }
                }
            } else {
                for (int e = 0; e < p.moe_top_k; ++e) {
                    const int perm_idx = __ldg(p.moe_perm_idx + row_p + e);
                    if (perm_idx < 0) continue;
                    const float w = p.moe_weights_fp32
                        ? __ldg(reinterpret_cast<const float*>(p.moe_weights) + row_w + e)
                        : __bfloat162float(__ldg(reinterpret_cast<const __nv_bfloat16*>(p.moe_weights) + row_w + e));
                    const int64_t r_vec_off = static_cast<int64_t>(perm_idx) * kRowVecs + h_vec;
                    const uint4 r_u4 = reinterpret_cast<const uint4*>(p.moe_routed)[r_vec_off];
                    const __nv_bfloat162* r2 = reinterpret_cast<const __nv_bfloat162*>(&r_u4);
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        float2 f = __bfloat1622float2(r2[i]);
                        local_acc[2 * i + 0] = __fmaf_rn(f.x, w, local_acc[2 * i + 0]);
                        local_acc[2 * i + 1] = __fmaf_rn(f.y, w, local_acc[2 * i + 1]);
                    }
                }
            }
            local_u4 = pack_fp32_to_u4(local_acc);
        } else {
            local_u4 = reinterpret_cast<const uint4*>(p.x_local)[vec_off];
        }
#if GLM53_C1_TP == 0
        const uint4 send_u4 = kWide ? tp4_canon(local_u4) : canon_u4(local_u4);
#else
        const uint4 send_u4 = canon_u4(local_u4);
#endif  // GLM53_C1_TP

        if constexpr (kWorldSize == 2) {
            st_sys_u4(p.peer_buf[0] + static_cast<int64_t>(slot) * p.slot_stride_u4 + vec_off, send_u4);
        } else {
            // Cyclic zero-incast: peer (r+1) lane 0, (r+2) lane 1, (r+3) lane 2
            const int64_t base_off = static_cast<int64_t>(slot) * p.slot_stride_u4 + vec_off;
            st_sys_u4(p.peer_buf[0] + base_off + 0 * p.lane_stride_u4, send_u4);
            st_sys_u4(p.peer_buf[1] + base_off + 1 * p.lane_stride_u4, send_u4);
            st_sys_u4(p.peer_buf[2] + base_off + 2 * p.lane_stride_u4, send_u4);
        }

        // 2. OVERLAPPED WITH NVLINK FLIGHT (~1.5-2.0 us):
        //    (a) Re-arm quiescent slot (step + 2) & 3
        const uint4 sent_u4 = make_uint4(kSentU32, kSentU32, kSentU32, kSentU32);
        if constexpr (kWorldSize == 2) {
            st_sys_u4(p.my_buf + static_cast<int64_t>(clear_slot) * p.slot_stride_u4 + vec_off, sent_u4);
        } else {
            const int64_t clr_base = static_cast<int64_t>(clear_slot) * p.slot_stride_u4 + vec_off;
            st_sys_u4(p.my_buf + clr_base + 0 * p.lane_stride_u4, sent_u4);
            st_sys_u4(p.my_buf + clr_base + 1 * p.lane_stride_u4, sent_u4);
            st_sys_u4(p.my_buf + clr_base + 2 * p.lane_stride_u4, sent_u4);
        }

        //    (b) Load prev_post, prev_comb, and 4-stream R_in[0..3] while packets fly!
        float post[4], comb[16];
        #pragma unroll
        for (int i = 0; i < 4; ++i) post[i] = __ldg(p.prev_post + static_cast<int64_t>(t) * 4 + i);
#if GLM53_C1_TP == 0
        if (!kWide || !p.comb_in_raw) {
            #pragma unroll
            for (int i = 0; i < 16; ++i) comb[i] = __ldg(p.prev_comb + static_cast<int64_t>(t) * 16 + i);
        }
#else
        #pragma unroll
        for (int i = 0; i < 16; ++i) comb[i] = __ldg(p.prev_comb + static_cast<int64_t>(t) * 16 + i);
#endif  // GLM53_C1_TP

        const __nv_bfloat16* r_in_row = p.residual + static_cast<int64_t>(t) * kDimK;
        uint4 rv[4];
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            rv[r] = *reinterpret_cast<const uint4*>(r_in_row + r * kHidden + h_off);
        }

        //    (c) Unpack local partial into FP32 accumulators
        float acc_x[8];
        const __nv_bfloat162* lb2 = reinterpret_cast<const __nv_bfloat162*>(&local_u4);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 f = __bfloat1622float2(lb2[i]);
            acc_x[2 * i + 0] = f.x;
            acc_x[2 * i + 1] = f.y;
        }

        // 3. Lock-free poll on my_buf[slot] (fail-stop on %globaltimer deadline)
        if constexpr (kWorldSize == 2) {
            const uint4* poll_ptr = p.my_buf + static_cast<int64_t>(slot) * p.slot_stride_u4 + vec_off;
            uint4 r0 = ld_sys_u4(poll_ptr);
            PollDeadline dl;
            while (has_sentinel_u4(r0)) {
                if (dl.expired(p.deadline_ns)) __trap();
                r0 = ld_sys_u4(poll_ptr);
            }
            acc_u4_fp32(acc_x, r0);
#if GLM53_C1_TP == 0
        } else if constexpr (kWide) {
            const int64_t off = static_cast<int64_t>(slot) * p.slot_stride_u4 + vec_off;
            tp4_poll(acc_x, p.my_buf + off, p.lane_stride_u4, p.deadline_ns);
#endif  // GLM53_C1_TP
        } else {
            const int64_t recv_base = static_cast<int64_t>(slot) * p.slot_stride_u4 + vec_off;
            #pragma unroll
            for (int lane_id = 0; lane_id < 3; ++lane_id) {
                const uint4* poll_ptr = p.my_buf + recv_base + lane_id * p.lane_stride_u4;
                uint4 rp = ld_sys_u4(poll_ptr);
                PollDeadline dl;
                while (has_sentinel_u4(rp)) {
                    if (dl.expired(p.deadline_ns)) __trap();
                    rp = ld_sys_u4(poll_ptr);
                }
                acc_u4_fp32(acc_x, rp);
            }
        }

#if GLM53_C1_TP == 0
        if (kWide && p.comb_in_raw) {
            asm volatile("barrier.cta.sync 1, 96;" ::: "memory");
            #pragma unroll
            for (int i = 0; i < 16; ++i) comb[i] = wide_comb[i];
        }
#endif  // GLM53_C1_TP
        // Round reduced x to BF16 to match standalone BF16 all-reduce bit-for-bit.
        const uint4 xv = pack_fp32_to_u4(acc_x);
        const __nv_bfloat162* xp  = reinterpret_cast<const __nv_bfloat162*>(&xv);
        const __nv_bfloat162* rp0 = reinterpret_cast<const __nv_bfloat162*>(&rv[0]);
        const __nv_bfloat162* rp1 = reinterpret_cast<const __nv_bfloat162*>(&rv[1]);
        const __nv_bfloat162* rp2 = reinterpret_cast<const __nv_bfloat162*>(&rv[2]);
        const __nv_bfloat162* rp3 = reinterpret_cast<const __nv_bfloat162*>(&rv[3]);

        // 4. Exact FP32 hc_post + R_new global & SMEM store + sum_sq
        __nv_bfloat16* r_out_row = p.residual_out + static_cast<int64_t>(t) * kDimK;
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            uint4 out_u;
            __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&out_u);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float2 xx = __bfloat1622float2(xp[k]);
                const float2 r0 = __bfloat1622float2(rp0[k]);
                const float2 r1 = __bfloat1622float2(rp1[k]);
                const float2 r2 = __bfloat1622float2(rp2[k]);
                const float2 r3 = __bfloat1622float2(rp3[k]);

                float ax = __fmaf_rn(post[c], xx.x, __fmul_rn(comb[0 * 4 + c], r0.x));
                float ay = __fmaf_rn(post[c], xx.y, __fmul_rn(comb[0 * 4 + c], r0.y));
                ax = __fmaf_rn(comb[1 * 4 + c], r1.x, ax);
                ay = __fmaf_rn(comb[1 * 4 + c], r1.y, ay);
                ax = __fmaf_rn(comb[2 * 4 + c], r2.x, ax);
                ay = __fmaf_rn(comb[2 * 4 + c], r2.y, ay);
                ax = __fmaf_rn(comb[3 * 4 + c], r3.x, ax);
                ay = __fmaf_rn(comb[3 * 4 + c], r3.y, ay);

                op[k] = __floats2bfloat162_rn(ax, ay);
                const float2 rf = __bfloat1622float2(op[k]);
                sq_local = __fmaf_rn(rf.x, rf.x, sq_local);
                sq_local = __fmaf_rn(rf.y, rf.y, sq_local);
            }
            *reinterpret_cast<uint4*>(r_out_row + c * kHidden + h_off) = out_u;
            *reinterpret_cast<uint4*>(&smem_r[c][tid * 8]) = out_u;
        }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sq_local = __fadd_rn(sq_local, __shfl_xor_sync(0xffffffffu, sq_local, off));
    }
    if (lane == 0) smem_sq[warp] = sq_local;
    __syncthreads();

    // Phase 1b: Software-pipelined exact FP32 hc_fn dot (6 channels/warp!)
    float acc[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    constexpr int kTotalSteps = 4 * kDotIters;
    #pragma unroll
    for (int step_it = 0; step_it < kTotalSteps; ++step_it) {
        const int st = step_it / kDotIters;
        const int it = step_it - st * kDotIters;
        const int h_loc = it * 128 + lane * 4;
        const uint2 ru = *reinterpret_cast<const uint2*>(&smem_r[st][h_loc]);

        float4 w_nxt[6];
#if GLM53_C1_TP == 0
        if (step_it + kLookAhead < kTotalSteps) {
            const int n_st = (step_it + kLookAhead) / kDotIters;
            const int n_it = (step_it + kLookAhead) - n_st * kDotIters;
#else
        if (step_it + 1 < kTotalSteps) {
            const int n_st = (step_it + 1) / kDotIters;
            const int n_it = (step_it + 1) - n_st * kDotIters;
#endif  // GLM53_C1_TP
            const int n_off = n_st * kHidden + h_base + n_it * 128 + lane * 4;
            #pragma unroll
            for (int c = 0; c < 6; ++c) w_nxt[c] = ld_global_nc_f4(fn[c] + n_off);
        }

        const __nv_bfloat162* rp = reinterpret_cast<const __nv_bfloat162*>(&ru);
        const float2 f0 = __bfloat1622float2(rp[0]);
        const float2 f1 = __bfloat1622float2(rp[1]);
        #pragma unroll
        for (int c = 0; c < 6; ++c) {
            acc[c] = __fmaf_rn(w_cur[c].x, f0.x,
                     __fmaf_rn(w_cur[c].y, f0.y,
                     __fmaf_rn(w_cur[c].z, f1.x,
                     __fmaf_rn(w_cur[c].w, f1.y, acc[c]))));
        }

        if (step_it + 1 < kTotalSteps) {
            #pragma unroll
#if GLM53_C1_TP == 0
            for (int c = 0; c < 6; ++c) {
                if constexpr (kLookAhead == 1) {
                    w_cur[c] = w_nxt[c];
                } else {
                    w_cur[c] = stages[(step_it + 1) % kLookAhead][c];
                    if (step_it + kLookAhead < kTotalSteps) stages[step_it % kLookAhead][c] = w_nxt[c];
                }
            }
#else
            for (int c = 0; c < 6; ++c) w_cur[c] = w_nxt[c];
#endif  // GLM53_C1_TP
        }
    }

    #pragma unroll
    for (int c = 0; c < 6; ++c) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            acc[c] = __fadd_rn(acc[c], __shfl_xor_sync(0xffffffffu, acc[c], off));
        }
    }

    float* my_part = p.part_ws + (static_cast<int64_t>(t) * kSplitsK + s) * kPartStride;
    if (lane == 0) {
        #pragma unroll
        for (int c = 0; c < 6; ++c) my_part[warp + c * 4] = acc[c];
        if (warp == 0) {
            my_part[24] = __fadd_rn(__fadd_rn(smem_sq[0], smem_sq[1]), __fadd_rn(smem_sq[2], smem_sq[3]));
        }
    }

    __syncthreads();
    if (tid == 0) {
        is_last_cta = (atomic_add_acq_rel_gpu(p.tickets + t, 1u) == static_cast<uint32_t>(kSplitsK - 1)) ? 1 : 0;
    }
    ARMHC_TS(5);
    __syncthreads();
    ARMHC_TS(6);
    if (!is_last_cta) {
        return;
    }
    ARMHC_TS(7);

    // Phase 2: 128 threads -> 4 uint4/thread (all 512 uint4s = 4096 BF16)
    const __nv_bfloat16* r_row = p.residual_out + static_cast<int64_t>(t) * kDimK;
    uint4 r0[4], r1[4], r2[4], r3[4], nw[4];

    if (warp != 0) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int vid = tid + j * 128;
            r0[j] = ld_global_cg_u4(r_row + 0 * kHidden + vid * 8);
            r1[j] = ld_global_cg_u4(r_row + 1 * kHidden + vid * 8);
            r2[j] = ld_global_cg_u4(r_row + 2 * kHidden + vid * 8);
            r3[j] = ld_global_cg_u4(r_row + 3 * kHidden + vid * 8);
            nw[j] = *reinterpret_cast<const uint4*>(p.norm_weight + vid * 8);
        }
    } else {
        const int ch = (lane < kChannels) ? lane : 0;
        const float* base_p = p.part_ws + static_cast<int64_t>(t) * kSplitsK * kPartStride + ch;
        float sum_v = 0.0f;
        if constexpr (kSplitsK <= 16) {
            float v[kSplitsK];
            #pragma unroll
            for (int sp = 0; sp < kSplitsK; ++sp) v[sp] = ld_global_cg_f1(base_p + sp * kPartStride);
            #pragma unroll
            for (int sp = 0; sp < kSplitsK; ++sp) sum_v = __fadd_rn(sum_v, v[sp]);
        } else {
            #pragma unroll
            for (int sp0 = 0; sp0 < kSplitsK; sp0 += 16) {
                float v[16];
                #pragma unroll
                for (int u = 0; u < 16; ++u) v[u] = ld_global_cg_f1(base_p + (sp0 + u) * kPartStride);
                #pragma unroll
                for (int u = 0; u < 16; ++u) sum_v = __fadd_rn(sum_v, v[u]);
            }
        }
        smem_mix[lane] = sum_v;
        __syncwarp();
        ARMHC_TS(8);

        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int vid = tid + j * 128;
            r0[j] = ld_global_cg_u4(r_row + 0 * kHidden + vid * 8);
            r1[j] = ld_global_cg_u4(r_row + 1 * kHidden + vid * 8);
            r2[j] = ld_global_cg_u4(r_row + 2 * kHidden + vid * 8);
            r3[j] = ld_global_cg_u4(r_row + 3 * kHidden + vid * 8);
            nw[j] = *reinterpret_cast<const uint4*>(p.norm_weight + vid * 8);
        }

#if GLM53_C1_TP == 0
        float pre;
        if (kWide && p.comb_out_raw) {
            float post, raw;
            pre = mhc_head_16lane(lane & 15, smem_mix, p.hc_scale, p.hc_base, p.rms_eps,
                                  p.hc_eps, p.hc_post_mult, post, raw);
            if (lane < 4) p.next_post[static_cast<int64_t>(t) * 4 + lane] = post;
            if (lane < 16) p.next_comb[static_cast<int64_t>(t) * 16 + lane] = raw;
        } else {
            pre = sinkhorn_16lane_core<kSinkhornIters>(
                lane & 15, smem_mix, p.hc_scale, p.hc_base,
                t, (lane < 16), p.next_post, p.next_comb,
                p.rms_eps, p.hc_eps, p.hc_post_mult);
        }
#else
        const float pre = sinkhorn_16lane_core<kSinkhornIters>(
            lane & 15, smem_mix, p.hc_scale, p.hc_base,
            t, (lane < 16), p.next_post, p.next_comb,
            p.rms_eps, p.hc_eps, p.hc_post_mult);
#endif  // GLM53_C1_TP
        if (lane < 4) smem_pre[lane] = pre;
        ARMHC_TS(9);
    }
    __syncthreads();
    ARMHC_TS(10);

    const float p0 = smem_pre[0], p1 = smem_pre[1], p2 = smem_pre[2], p3 = smem_pre[3];
    float val[4][8];
    float sum_sq = 0.0f;

    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const __nv_bfloat162* b0 = reinterpret_cast<const __nv_bfloat162*>(&r0[j]);
        const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(&r1[j]);
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&r2[j]);
        const __nv_bfloat162* b3 = reinterpret_cast<const __nv_bfloat162*>(&r3[j]);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float2 f0 = __bfloat1622float2(b0[k]);
            const float2 f1 = __bfloat1622float2(b1[k]);
            const float2 f2 = __bfloat1622float2(b2[k]);
            const float2 f3 = __bfloat1622float2(b3[k]);

            float cx = __fmaf_rn(p3, f3.x, __fmaf_rn(p2, f2.x, __fmaf_rn(p1, f1.x, __fmul_rn(p0, f0.x))));
            float cy = __fmaf_rn(p3, f3.y, __fmaf_rn(p2, f2.y, __fmaf_rn(p1, f1.y, __fmul_rn(p0, f0.y))));
            const float2 cr = __bfloat1622float2(__floats2bfloat162_rn(cx, cy));
            val[j][2 * k]     = cr.x;
            val[j][2 * k + 1] = cr.y;
            sum_sq = __fmaf_rn(cr.x, cr.x, sum_sq);
            sum_sq = __fmaf_rn(cr.y, cr.y, sum_sq);
        }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sum_sq = __fadd_rn(sum_sq, __shfl_xor_sync(0xffffffffu, sum_sq, off));
    }
    if (lane == 0) smem_sq[warp] = sum_sq;
    __syncthreads();

    float total = __fadd_rn(__fadd_rn(smem_sq[0], smem_sq[1]), __fadd_rn(smem_sq[2], smem_sq[3]));
    float mean, inv_rms;
    asm("div.full.f32 %0, %1, %2;" : "=f"(mean) : "f"(total), "f"(4096.0f));
    asm("add.f32 %0, %1, %2;" : "=f"(mean) : "f"(mean), "f"(p.norm_eps));
    asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(inv_rms) : "f"(mean));

    __nv_bfloat16* y_row = p.x_normed + static_cast<int64_t>(t) * kHidden;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int vid = tid + j * 128;
        const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&nw[j]);
        uint4 out_u;
        __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&out_u);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float2 wf = __bfloat1622float2(wp[k]);
            op[k] = __floats2bfloat162_rn(
                __fmul_rn(__fmul_rn(val[j][2 * k],     inv_rms), wf.x),
                __fmul_rn(__fmul_rn(val[j][2 * k + 1], inv_rms), wf.y));
        }
        *reinterpret_cast<uint4*>(y_row + vid * 8) = out_u;
    }

    __syncthreads();
    if (tid == 0) {
        st_release_gpu_u32(p.tickets + t, 0u);
        st_release_gpu_u32(p.row_steps + t, step + 1u);
    }
    ARMHC_TS(14);
    ARMHC_PROF_FLUSH(true, step);
#if GLM53_C1_TP == 0
    if constexpr (kUsePDL && !kWide) {
#else
    if constexpr (kUsePDL) {
#endif  // GLM53_C1_TP
        pdl_trigger();
    }
}

// ============================================================================
// KERNEL 2: Fused 1-Shot Rotating-Sentinel AR + (Optional Residual) + RMSNorm(4096)
// For Row-Parallel eh_proj -> draft input_layernorm AND draft o_proj/mlp hops!
// Grid = (M,), 256 threads = 8 warps, 2 uint4s (16 BF16) per thread = 4096.
// ============================================================================

struct ArRmsNormParams {
    const __nv_bfloat16* x_local;      // [M, 4096]
    const __nv_bfloat16* residual_in;  // [M, 4096] or nullptr
    const __nv_bfloat16* norm_weight;  // [4096]
    __nv_bfloat16* x_normed;           // [M, 4096]
    __nv_bfloat16* residual_out;       // [M, 4096] or nullptr (when residual_in != nullptr)
    uint4* my_buf;
    uint4* peer_buf[3];
    uint32_t* row_steps;               // [MAX_M]
    int64_t slot_stride_u4;
    int64_t lane_stride_u4;
    unsigned long long deadline_ns;
    float norm_eps;
};

template <int kWorldSize, bool kHasResidual, bool kUsePDL = true>
__global__ __launch_bounds__(256) void oneshot_ar_rmsnorm_kernel(
    const __grid_constant__ ArRmsNormParams p) {
    static_assert(kWorldSize == 2 || kWorldSize == 4);
    const int tid = threadIdx.x;   // 0..255
    const int warp = tid >> 5;     // 0..7
    const int lane = tid & 31;     // 0..31
    const int t = blockIdx.x;      // 0..M-1

    __shared__ float smem_sq[8];

    // Prefetch norm_weight BEFORE PDL wait!
    uint4 nw0 = reinterpret_cast<const uint4*>(p.norm_weight)[tid];
    uint4 nw1 = reinterpret_cast<const uint4*>(p.norm_weight)[tid + 256];

    if constexpr (kUsePDL) {
        pdl_wait();
    }

    const uint32_t step = ld_acquire_gpu_u32(p.row_steps + t);
    const uint32_t slot = step & 3u;
    const uint32_t clear_slot = (step + 2u) & 3u;

    const int64_t row_base = static_cast<int64_t>(t) * kRowVecs;
    const int64_t v0 = row_base + tid;
    const int64_t v1 = row_base + tid + 256;

    // 1. Load local partial and IMMEDIATELY fire NVLink P2P writes
    const uint4 loc0 = reinterpret_cast<const uint4*>(p.x_local)[v0];
    const uint4 loc1 = reinterpret_cast<const uint4*>(p.x_local)[v1];
    const uint4 s0 = canon_u4(loc0);
    const uint4 s1 = canon_u4(loc1);

    if constexpr (kWorldSize == 2) {
        const int64_t s_off = static_cast<int64_t>(slot) * p.slot_stride_u4;
        st_sys_u4(p.peer_buf[0] + s_off + v0, s0);
        st_sys_u4(p.peer_buf[0] + s_off + v1, s1);
    } else {
        const int64_t s_off = static_cast<int64_t>(slot) * p.slot_stride_u4;
        st_sys_u4(p.peer_buf[0] + s_off + 0 * p.lane_stride_u4 + v0, s0);
        st_sys_u4(p.peer_buf[0] + s_off + 0 * p.lane_stride_u4 + v1, s1);
        st_sys_u4(p.peer_buf[1] + s_off + 1 * p.lane_stride_u4 + v0, s0);
        st_sys_u4(p.peer_buf[1] + s_off + 1 * p.lane_stride_u4 + v1, s1);
        st_sys_u4(p.peer_buf[2] + s_off + 2 * p.lane_stride_u4 + v0, s0);
        st_sys_u4(p.peer_buf[2] + s_off + 2 * p.lane_stride_u4 + v1, s1);
    }

    // 2. OVERLAPPED WITH NVLINK FLIGHT: re-arm quiescent slot + load residual
    const uint4 sent = make_uint4(kSentU32, kSentU32, kSentU32, kSentU32);
    if constexpr (kWorldSize == 2) {
        const int64_t c_off = static_cast<int64_t>(clear_slot) * p.slot_stride_u4;
        st_sys_u4(p.my_buf + c_off + v0, sent);
        st_sys_u4(p.my_buf + c_off + v1, sent);
    } else {
        const int64_t c_off = static_cast<int64_t>(clear_slot) * p.slot_stride_u4;
        #pragma unroll
        for (int l = 0; l < 3; ++l) {
            st_sys_u4(p.my_buf + c_off + l * p.lane_stride_u4 + v0, sent);
            st_sys_u4(p.my_buf + c_off + l * p.lane_stride_u4 + v1, sent);
        }
    }

    uint4 res0, res1;
    if constexpr (kHasResidual) {
        res0 = reinterpret_cast<const uint4*>(p.residual_in)[v0];
        res1 = reinterpret_cast<const uint4*>(p.residual_in)[v1];
    }

    float a0[8], a1[8];
    const __nv_bfloat162* b0 = reinterpret_cast<const __nv_bfloat162*>(&loc0);
    const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(&loc1);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 f0 = __bfloat1622float2(b0[i]);
        float2 f1 = __bfloat1622float2(b1[i]);
        a0[2 * i] = f0.x; a0[2 * i + 1] = f0.y;
        a1[2 * i] = f1.x; a1[2 * i + 1] = f1.y;
    }

    // 3. Poll peers and reduce (fail-stop on %globaltimer deadline)
    if constexpr (kWorldSize == 2) {
        const int64_t r_off = static_cast<int64_t>(slot) * p.slot_stride_u4;
        const uint4* ptr0 = p.my_buf + r_off + v0;
        uint4 p0 = ld_sys_u4(ptr0);
        PollDeadline dl0;
        while (has_sentinel_u4(p0)) {
            if (dl0.expired(p.deadline_ns)) __trap();
            p0 = ld_sys_u4(ptr0);
        }
        acc_u4_fp32(a0, p0);

        const uint4* ptr1 = p.my_buf + r_off + v1;
        uint4 p1 = ld_sys_u4(ptr1);
        PollDeadline dl1;
        while (has_sentinel_u4(p1)) {
            if (dl1.expired(p.deadline_ns)) __trap();
            p1 = ld_sys_u4(ptr1);
        }
        acc_u4_fp32(a1, p1);
    } else {
        const int64_t r_off = static_cast<int64_t>(slot) * p.slot_stride_u4;
        #pragma unroll
        for (int l = 0; l < 3; ++l) {
            const uint4* ptr0 = p.my_buf + r_off + l * p.lane_stride_u4 + v0;
            uint4 p0 = ld_sys_u4(ptr0);
            PollDeadline dl0;
            while (has_sentinel_u4(p0)) {
                if (dl0.expired(p.deadline_ns)) __trap();
                p0 = ld_sys_u4(ptr0);
            }
            acc_u4_fp32(a0, p0);

            const uint4* ptr1 = p.my_buf + r_off + l * p.lane_stride_u4 + v1;
            uint4 p1 = ld_sys_u4(ptr1);
            PollDeadline dl1;
            while (has_sentinel_u4(p1)) {
                if (dl1.expired(p.deadline_ns)) __trap();
                p1 = ld_sys_u4(ptr1);
            }
            acc_u4_fp32(a1, p1);
        }
    }

    // Round AR result to BF16 (matches standalone custom BF16 all-reduce semantics)
    uint4 red0 = pack_fp32_to_u4(a0);
    uint4 red1 = pack_fp32_to_u4(a1);

    if constexpr (kHasResidual) {
        // Add residual in FP32, round to BF16, write residual_out
        const __nv_bfloat162* x0p = reinterpret_cast<const __nv_bfloat162*>(&red0);
        const __nv_bfloat162* x1p = reinterpret_cast<const __nv_bfloat162*>(&red1);
        const __nv_bfloat162* r0p = reinterpret_cast<const __nv_bfloat162*>(&res0);
        const __nv_bfloat162* r1p = reinterpret_cast<const __nv_bfloat162*>(&res1);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 fx0 = __bfloat1622float2(x0p[i]);
            float2 fr0 = __bfloat1622float2(r0p[i]);
            a0[2 * i] = fx0.x + fr0.x; a0[2 * i + 1] = fx0.y + fr0.y;
            float2 fx1 = __bfloat1622float2(x1p[i]);
            float2 fr1 = __bfloat1622float2(r1p[i]);
            a1[2 * i] = fx1.x + fr1.x; a1[2 * i + 1] = fx1.y + fr1.y;
        }
        red0 = pack_fp32_to_u4(a0);
        red1 = pack_fp32_to_u4(a1);
        reinterpret_cast<uint4*>(p.residual_out)[v0] = red0;
        reinterpret_cast<uint4*>(p.residual_out)[v1] = red1;
    }

    // RMSNorm(4096)
    float sq = 0.0f;
    const __nv_bfloat162* c0 = reinterpret_cast<const __nv_bfloat162*>(&red0);
    const __nv_bfloat162* c1 = reinterpret_cast<const __nv_bfloat162*>(&red1);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 f0 = __bfloat1622float2(c0[i]);
        float2 f1 = __bfloat1622float2(c1[i]);
        a0[2 * i] = f0.x; a0[2 * i + 1] = f0.y;
        a1[2 * i] = f1.x; a1[2 * i + 1] = f1.y;
        sq = __fmaf_rn(f0.x, f0.x, __fmaf_rn(f0.y, f0.y, sq));
        sq = __fmaf_rn(f1.x, f1.x, __fmaf_rn(f1.y, f1.y, sq));
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq = __fadd_rn(sq, __shfl_xor_sync(0xffffffffu, sq, off));
    if (lane == 0) smem_sq[warp] = sq;
    __syncthreads();

    float total = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) total = __fadd_rn(total, smem_sq[w]);
    float mean, inv_rms;
    asm("div.full.f32 %0, %1, %2;" : "=f"(mean) : "f"(total), "f"(4096.0f));
    asm("add.f32 %0, %1, %2;" : "=f"(mean) : "f"(mean), "f"(p.norm_eps));
    asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(inv_rms) : "f"(mean));

    const __nv_bfloat162* w0 = reinterpret_cast<const __nv_bfloat162*>(&nw0);
    const __nv_bfloat162* w1 = reinterpret_cast<const __nv_bfloat162*>(&nw1);
    uint4 out0, out1;
    __nv_bfloat162* o0 = reinterpret_cast<__nv_bfloat162*>(&out0);
    __nv_bfloat162* o1 = reinterpret_cast<__nv_bfloat162*>(&out1);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 fw0 = __bfloat1622float2(w0[i]);
        float2 fw1 = __bfloat1622float2(w1[i]);
        o0[i] = __floats2bfloat162_rn(a0[2 * i] * inv_rms * fw0.x, a0[2 * i + 1] * inv_rms * fw0.y);
        o1[i] = __floats2bfloat162_rn(a1[2 * i] * inv_rms * fw1.x, a1[2 * i + 1] * inv_rms * fw1.y);
    }
    reinterpret_cast<uint4*>(p.x_normed)[v0] = out0;
    reinterpret_cast<uint4*>(p.x_normed)[v1] = out1;

    __syncthreads();
    if (tid == 0) {
        st_release_gpu_u32(p.row_steps + t, step + 1u);
    }
    if constexpr (kUsePDL) {
        pdl_trigger();
    }
}

// ============================================================================
// Launch helpers (with optional PDL via cudaLaunchKernelEx)
// ============================================================================

#if GLM53_C1_TP == 0
template <int kWorldSize, int kSplitsK, bool kUsePDL, int kDeferredMode = 0, int kWide = 0>
#else
template <int kWorldSize, int kSplitsK, bool kUsePDL, int kDeferredMode = 0>
#endif  // GLM53_C1_TP
inline cudaError_t launch_oneshot_ar_mhc_impl(const OneshotArMhcParams& p, cudaStream_t stream) {
    dim3 grid(kSplitsK, p.M, 1);
    dim3 block(128, 1, 1);
    if constexpr (kUsePDL) {
        cudaLaunchConfig_t cfg{};
        cfg.gridDim = grid;
        cfg.blockDim = block;
        cfg.dynamicSmemBytes = 0;
        cfg.stream = stream;
        cudaLaunchAttribute attr[1];
        attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr[0].val.programmaticStreamSerializationAllowed = 1;
        cfg.attrs = attr;
        cfg.numAttrs = 1;
#if GLM53_C1_TP == 0
        return cudaLaunchKernelEx(&cfg, oneshot_ar_mhc_kernel<kWorldSize, kSplitsK, 20, true, kDeferredMode, kWide>, p);
#else
        return cudaLaunchKernelEx(&cfg, oneshot_ar_mhc_kernel<kWorldSize, kSplitsK, 20, true, kDeferredMode>, p);
#endif  // GLM53_C1_TP
    } else {
        oneshot_ar_mhc_kernel<kWorldSize, kSplitsK, 20, false, kDeferredMode><<<grid, block, 0, stream>>>(p);
        return cudaGetLastError();
    }
}

inline cudaError_t launch_oneshot_ar_mhc(
    const OneshotArMhcParams& p, int world_size, int splits_k, bool use_pdl, cudaStream_t stream, int deferred_mode = 0) {
#define DISPATCH_ONESHOT_MHC(W, SK) \
    if (world_size == W && splits_k == SK) { \
        if (deferred_mode == 2) \
            return use_pdl ? launch_oneshot_ar_mhc_impl<W, SK, true, 2>(p, stream) : launch_oneshot_ar_mhc_impl<W, SK, false, 2>(p, stream); \
        else if (deferred_mode == 1) \
            return use_pdl ? launch_oneshot_ar_mhc_impl<W, SK, true, 1>(p, stream) : launch_oneshot_ar_mhc_impl<W, SK, false, 1>(p, stream); \
        else \
            return use_pdl ? launch_oneshot_ar_mhc_impl<W, SK, true, 0>(p, stream) : launch_oneshot_ar_mhc_impl<W, SK, false, 0>(p, stream); \
    }
    DISPATCH_ONESHOT_MHC(2, 4)
    DISPATCH_ONESHOT_MHC(2, 8)
    DISPATCH_ONESHOT_MHC(2, 16)
    DISPATCH_ONESHOT_MHC(2, 32)
    DISPATCH_ONESHOT_MHC(4, 4)
    DISPATCH_ONESHOT_MHC(4, 8)
    DISPATCH_ONESHOT_MHC(4, 16)
    DISPATCH_ONESHOT_MHC(4, 32)
#undef DISPATCH_ONESHOT_MHC
    return cudaErrorInvalidValue;
}

template <int kWorldSize, bool kHasResidual, bool kUsePDL>
inline cudaError_t launch_ar_norm_impl(const ArRmsNormParams& p, int M, cudaStream_t stream) {
    dim3 grid(M, 1, 1);
    dim3 block(256, 1, 1);
    if constexpr (kUsePDL) {
        cudaLaunchConfig_t cfg{};
        cfg.gridDim = grid;
        cfg.blockDim = block;
        cfg.dynamicSmemBytes = 0;
        cfg.stream = stream;
        cudaLaunchAttribute attr[1];
        attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr[0].val.programmaticStreamSerializationAllowed = 1;
        cfg.attrs = attr;
        cfg.numAttrs = 1;
        return cudaLaunchKernelEx(&cfg, oneshot_ar_rmsnorm_kernel<kWorldSize, kHasResidual, true>, p);
    } else {
        oneshot_ar_rmsnorm_kernel<kWorldSize, kHasResidual, false><<<grid, block, 0, stream>>>(p);
        return cudaGetLastError();
    }
}

inline cudaError_t launch_ar_rmsnorm(
    const ArRmsNormParams& p, int M, int world_size, bool has_residual, bool use_pdl, cudaStream_t stream) {
#define DISPATCH_ARN(W, RES) \
    if (world_size == W && has_residual == RES) \
        return use_pdl ? launch_ar_norm_impl<W, RES, true>(p, M, stream) : launch_ar_norm_impl<W, RES, false>(p, M, stream);
    DISPATCH_ARN(2, false)
    DISPATCH_ARN(2, true)
    DISPATCH_ARN(4, false)
    DISPATCH_ARN(4, true)
#undef DISPATCH_ARN
    return cudaErrorInvalidValue;
}


// ============================================================================
// KERNEL 3 (opt/ar-mhc): cluster variant of KERNEL 1.
//
// Same math, same AR wire protocol (rotating -0.0 sentinel ring, same slots, same
// per-row step counter) and BIT-IDENTICAL outputs to KERNEL 1 at kSplitsK = 32
// (i.e. M <= 8 with the default split pick): every FP32 partial, every BF16
// rounding point and every summation order of KERNEL 1 is replicated.
//
// What changes is only *where* the work runs and how CTAs synchronize:
//   * one 16-CTA thread-block cluster per row; each CTA covers two of KERNEL 1's
//     128-element slices (256 threads: warps 0-3 = slice 0, warps 4-7 = slice 1,
//     each warp group replaying KERNEL 1's per-warp channel/lane mapping);
//   * ALL hc_fn weights for the CTA (6 ch x 4 streams x float4 per thread) are
//     loaded BEFORE griddepcontrol.wait (KERNEL 1 prefetched only 1 of 4 steps,
//     leaving 3 dependent L2/HBM round trips on the critical path);
//   * the split-K partials and R_new slices stay in shared memory; the global
//     part_ws write + acq_rel ticket atomic + last-CTA L2 re-reads of part_ws and
//     residual_out are replaced by one cluster barrier and DSMEM loads by CTA 0;
//   * optional (kFastSinkhorn): Sinkhorn on 4 lanes (lane = comb row j holding its
//     4 columns) instead of 16: the row sums become in-thread adds. Every lane of
//     KERNEL 1's 16-lane butterfly computes (c0+c2)+(c1+c3) up to commutation of
//     IEEE adds, so the values are bit-identical while the dependent chain loses
//     2 shuffles per iteration;
//   * optional (kEarlyTrigger): griddepcontrol.launch_dependents right after the
//     PDL wait, so the next kernel's launch/prologue overlaps this kernel (the
//     dependent still waits for this grid's completion + memory flush).
// ============================================================================

constexpr int kClCtas = 16;               // CTAs per row = cluster size (non-portable)
constexpr int kClSub = 2;                 // KERNEL-1 (kSplitsK = 32) slices per CTA
constexpr int kClSlice = kClSub * 128;    // 256 hidden elements per CTA
constexpr int kClThreads = 256;

__device__ __forceinline__ uint32_t smem_addr_u32(const void* ptr) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ uint32_t mapa_shared_cluster(uint32_t addr, uint32_t rank) {
    uint32_t r;
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(addr), "r"(rank));
    return r;
}

__device__ __forceinline__ float ld_dsmem_f32(uint32_t addr) {
    float v;
    asm volatile("ld.shared::cluster.f32 %0, [%1];" : "=f"(v) : "r"(addr) : "memory");
    return v;
}

__device__ __forceinline__ uint4 ld_dsmem_u4(uint32_t addr) {
    uint4 v;
    asm volatile("ld.shared::cluster.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "r"(addr)
                 : "memory");
    return v;
}

__device__ __forceinline__ void cluster_arrive_release() {
    asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
}

__device__ __forceinline__ void cluster_wait_acquire() {
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
}


// ---- H41: DSMEM push primitives (st.async into a peer CTA's shared memory, completing on its mbarrier).
__device__ __forceinline__ void mbar_init_cta(uint32_t addr, uint32_t count) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(addr), "r"(count) : "memory");
}
__device__ __forceinline__ void fence_mbar_init_cluster() {
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
}
__device__ __forceinline__ void mbar_arrive_expect_tx(uint32_t addr, uint32_t tx) {
    asm volatile("mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%0], %1;" ::"r"(addr), "r"(tx) : "memory");
}
__device__ __forceinline__ bool mbar_try_wait_cluster(uint32_t addr, uint32_t parity) {
    uint32_t ok;
    asm volatile(
        "{\n .reg .pred p;\n mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], %2;\n"
        " selp.u32 %0, 1, 0, p;\n}"
        : "=r"(ok) : "r"(addr), "r"(parity) : "memory");
    return ok != 0;
}
__device__ __forceinline__ void st_async_u4(uint32_t dst, uint4 v, uint32_t mbar) {
    asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];"
                 ::"r"(dst), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w), "r"(mbar) : "memory");
}
__device__ __forceinline__ void st_async_f32(uint32_t dst, float v, uint32_t mbar) {
    asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.b32 [%0], %1, [%2];"
                 ::"r"(dst), "r"(__float_as_uint(v)), "r"(mbar) : "memory");
}
__device__ __forceinline__ void cluster_arrive_relaxed() {
    asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
}


// Each masked half is at most 0x7fff, so this addition cannot carry into
// the adjacent half. The sign-position bits indicate nonzero magnitudes.
// A negative sign and a zero magnitude indicate an unfilled BF16 slot.
__device__ __forceinline__ uint32_t tp4_magnitude_flags(uint32_t x) {
    return (x & 0x7fff7fffu) + 0x7fff7fffu;
}
__device__ __forceinline__ uint32_t tp4_canon_pair(uint32_t x) {
    return x & (tp4_magnitude_flags(x) | 0x7fff7fffu);
}
__device__ __forceinline__ uint4 tp4_canon(uint4 v) {
    return make_uint4(tp4_canon_pair(v.x), tp4_canon_pair(v.y), tp4_canon_pair(v.z), tp4_canon_pair(v.w));
}
__device__ __forceinline__ uint32_t tp4_missing(uint4 v) {
    return (v.x & ~tp4_magnitude_flags(v.x)) | (v.y & ~tp4_magnitude_flags(v.y)) |
           (v.z & ~tp4_magnitude_flags(v.z)) | (v.w & ~tp4_magnitude_flags(v.w));
}

// A sender owns a lane until the ring advances. Take three independent
// system-scope snapshots, then test all 24 halves with one final branch.
// Retain the original cyclic FP32 reduction order and fail-stop deadline.
__device__ __forceinline__ void tp4_poll(float acc[8], const uint4* ptr, int64_t stride,
                                         unsigned long long deadline_ns) {
    PollDeadline dl;
    for (;;) {
        const uint4 a = ld_sys_u4(ptr);
        const uint4 b = ld_sys_u4(ptr + stride);
        const uint4 c = ld_sys_u4(ptr + 2 * stride);
        if (((tp4_missing(a) | tp4_missing(b) | tp4_missing(c)) & kSentU32) == 0) {
            acc_u4_fp32(acc, a);
            acc_u4_fp32(acc, b);
            acc_u4_fp32(acc, c);
            return;
        }
        if (dl.expired(deadline_ns)) __trap();
    }
}

// For finite comb logits and the GLM hc_eps (1e-6f), row max subtraction
// makes the first denominator in [1,4]. Subsequent denominators are
// between hc_eps and 5. div.full's large-denominator path cannot run.
__device__ __forceinline__ float sinkhorn_rcp(float b) {
    float q;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(q) : "f"(b));
    return q;
}

template <int Stride>
__device__ __forceinline__ float sum4_parallel(float c) {
    // Preserve the butterfly tree while overlapping the three shuffles.
    const float b = bfly(c, 2 * Stride);
    const float d = bfly(c, Stride);
    const float e = bfly(c, 3 * Stride);
    return add_f32(add_f32(c, b), add_f32(d, e));
}

template <int kSinkhornIters>
__device__ __forceinline__ float tp4_sinkhorn(float c, float hc_eps) {
    constexpr float kLog2e = 1.44269502162933349609375f;
    const float m = max_f32(max_f32(c, bfly(c, 2)),
                            max_f32(bfly(c, 1), bfly(c, 3)));
    c = ex2_approx(mul_f32(sub_f32(c, m), kLog2e));
    c = add_f32(div_full(c, sum4_parallel<1>(c)), hc_eps);
    c = mul_f32(c, sinkhorn_rcp(add_f32(sum4_parallel<4>(c), hc_eps)));
    #pragma unroll 1
    for (int it = 1; it < kSinkhornIters; ++it) {
        c = mul_f32(c, sinkhorn_rcp(add_f32(sum4_parallel<1>(c), hc_eps)));
        c = mul_f32(c, sinkhorn_rcp(add_f32(sum4_parallel<4>(c), hc_eps)));
    }
    return c;
}

// ---- Deferred-Sinkhorn split of sinkhorn_16lane_core (same instruction sequence, two halves).
// Head: rsqrt, pre, post and the comb logit c of lane (j = l16 >> 2, k = l16 & 3).
__device__ __forceinline__ float mhc_head_16lane(
    int l16, const float* __restrict__ mix_row, const float* __restrict__ hc_scale,
    const float* __restrict__ hc_base, float rms_eps, float hc_eps, float hc_post_mult,
    float& post_out, float& c_out) {
    const int k = l16 & 3;
    const int j = l16 >> 2;
    const float sq     = mix_row[24];
    const float a_pre  = mix_row[k];
    const float a_post = mix_row[4 + k];
    const float a_comb = mix_row[8 + j * 4 + k];
    constexpr float kInvK = 1.0f / static_cast<float>(kDimK);
    constexpr float kNegLog2e = -1.44269502162933349609375f;
    const float rsqrt_s = div_full(1.0f, sqrt_approx_ftz(fma_rn(kInvK, sq, rms_eps)));
    const float s0 = __ldg(hc_scale + 0);
    const float s1 = __ldg(hc_scale + 1);
    const float s2 = __ldg(hc_scale + 2);
    float x_pre = fma_rn(mul_f32(a_pre, rsqrt_s), s0, __ldg(hc_base + k));
    const float pre = add_f32(div_full(1.0f, add_f32(ex2_approx(mul_f32(x_pre, kNegLog2e)), 1.0f)), hc_eps);
    float x_post = fma_rn(mul_f32(a_post, rsqrt_s), s1, __ldg(hc_base + 4 + k));
    float post = div_full(1.0f, add_f32(ex2_approx(mul_f32(x_post, kNegLog2e)), 1.0f));
    post_out = mul_f32(post, hc_post_mult);
    c_out = fma_rn(mul_f32(a_comb, rsqrt_s), s2, __ldg(hc_base + 8 + j * 4 + k));
    return pre;
}

// H106 HOIST: mhc_head_16lane with hc_scale[0..2], hc_base[k], hc_base[4 + k], hc_base[8 + 4j + k] already in
// registers (same instruction sequence and values).
__device__ __forceinline__ float mhc_head_16lane_h(
    int l16, const float* __restrict__ mix_row, float s0, float s1, float s2, float bk, float b4k, float bjk,
    float rms_eps, float hc_eps, float hc_post_mult, float& post_out, float& c_out) {
    const int k = l16 & 3;
    const int j = l16 >> 2;
    const float sq     = mix_row[24];
    const float a_pre  = mix_row[k];
    const float a_post = mix_row[4 + k];
    const float a_comb = mix_row[8 + j * 4 + k];
    constexpr float kInvK = 1.0f / static_cast<float>(kDimK);
    constexpr float kNegLog2e = -1.44269502162933349609375f;
    const float rsqrt_s = div_full(1.0f, sqrt_approx_ftz(fma_rn(kInvK, sq, rms_eps)));
    float x_pre = fma_rn(mul_f32(a_pre, rsqrt_s), s0, bk);
    const float pre = add_f32(div_full(1.0f, add_f32(ex2_approx(mul_f32(x_pre, kNegLog2e)), 1.0f)), hc_eps);
    float x_post = fma_rn(mul_f32(a_post, rsqrt_s), s1, b4k);
    float post = div_full(1.0f, add_f32(ex2_approx(mul_f32(x_post, kNegLog2e)), 1.0f));
    post_out = mul_f32(post, hc_post_mult);
    c_out = fma_rn(mul_f32(a_comb, rsqrt_s), s2, bjk);
    return pre;
}

// H106 SPLITR: one output stream c of R_new for 8 elements (the served warp-0 expression, stream by stream).
__device__ __forceinline__ uint4 armhc_rnew_stream(uint4 xv, const uint4 rv[4], float post_c, float c0, float c1,
                                                   float c2, float c3) {
    const __nv_bfloat162* xp  = reinterpret_cast<const __nv_bfloat162*>(&xv);
    const __nv_bfloat162* rp0 = reinterpret_cast<const __nv_bfloat162*>(&rv[0]);
    const __nv_bfloat162* rp1 = reinterpret_cast<const __nv_bfloat162*>(&rv[1]);
    const __nv_bfloat162* rp2 = reinterpret_cast<const __nv_bfloat162*>(&rv[2]);
    const __nv_bfloat162* rp3 = reinterpret_cast<const __nv_bfloat162*>(&rv[3]);
    uint4 out_u;
    __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&out_u);
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const float2 xx = __bfloat1622float2(xp[k]);
        const float2 r0 = __bfloat1622float2(rp0[k]);
        const float2 r1 = __bfloat1622float2(rp1[k]);
        const float2 r2 = __bfloat1622float2(rp2[k]);
        const float2 r3 = __bfloat1622float2(rp3[k]);
        float ax = __fmaf_rn(post_c, xx.x, __fmul_rn(c0, r0.x));
        float ay = __fmaf_rn(post_c, xx.y, __fmul_rn(c0, r0.y));
        ax = __fmaf_rn(c1, r1.x, ax);
        ay = __fmaf_rn(c1, r1.y, ay);
        ax = __fmaf_rn(c2, r2.x, ax);
        ay = __fmaf_rn(c2, r2.y, ay);
        ax = __fmaf_rn(c3, r3.x, ax);
        ay = __fmaf_rn(c3, r3.y, ay);
        op[k] = __floats2bfloat162_rn(ax, ay);
    }
    return out_u;
}

__device__ __forceinline__ void st_relaxed_gpu_u32(uint32_t* addr, uint32_t val) {
    asm volatile("st.relaxed.gpu.global.u32 [%0], %1;" ::"l"(addr), "r"(val) : "memory");
}

// Tail: row softmax + Sinkhorn on the 16-lane layout (all 32 lanes must call it: full-mask shuffles,
// lanes 16-31 mirror 0-15).
template <int kSinkhornIters>
__device__ __forceinline__ float sinkhorn_tail_16lane(float c, float hc_eps) {
    constexpr float kLog2e = 1.44269502162933349609375f;
    float m = max_f32(c, bfly(c, 2));
    m = max_f32(m, bfly(m, 1));
    c = ex2_approx(mul_f32(sub_f32(c, m), kLog2e));
    float t = add_f32(c, bfly(c, 2));
    t = add_f32(t, bfly(t, 1));
    c = add_f32(div_full(c, t), hc_eps);
    t = add_f32(c, bfly(c, 8));
    t = add_f32(t, bfly(t, 4));
    c = div_full(c, add_f32(t, hc_eps));
    #pragma unroll 1
    for (int it = 1; it < kSinkhornIters; ++it) {
        t = add_f32(c, bfly(c, 2));
        t = add_f32(t, bfly(t, 1));
        c = div_full(c, add_f32(t, hc_eps));
        t = add_f32(c, bfly(c, 8));
        t = add_f32(t, bfly(t, 4));
        c = div_full(c, add_f32(t, hc_eps));
    }
    return c;
}

// finalize_raw_comb: raw [M,16] logits -> Sinkhorn comb [M,16] (grid M, 32 threads).
__global__ void finalize_raw_comb_kernel(const float* __restrict__ raw, float* __restrict__ out, float hc_eps) {
    const int t = blockIdx.x;
    const int l16 = threadIdx.x & 15;
    float c = raw[static_cast<int64_t>(t) * 16 + l16];
    c = sinkhorn_tail_16lane<20>(c, hc_eps);
    if (threadIdx.x < 16) out[static_cast<int64_t>(t) * 16 + l16] = c;
}

// Bit-identical replacement of sinkhorn_16lane_core on 4 lanes (q = lane & 3).
// Lane q: pre/post for k = q, and comb row j = q held as c[0..3] (k = 0..3).
template <int kSinkhornIters>
__device__ __forceinline__ float sinkhorn_4lane_core(
    int q,
    const float* __restrict__ mix_row,
    const float* __restrict__ hc_scale,
    const float* __restrict__ hc_base,
    int global_row,
    bool valid,
    float* __restrict__ next_post_out,
    float* __restrict__ next_comb_out,
    float rms_eps,
    float hc_eps,
    float hc_post_mult) {
    const int k = q;
    const int j = q;

    const float sq     = mix_row[24];
    const float a_pre  = mix_row[k];
    const float a_post = mix_row[4 + k];

    constexpr float kInvK = 1.0f / static_cast<float>(kDimK);
    constexpr float kNegLog2e = -1.44269502162933349609375f;
    constexpr float kLog2e    =  1.44269502162933349609375f;

    const float rsqrt_s = div_full(1.0f, sqrt_approx_ftz(fma_rn(kInvK, sq, rms_eps)));
    const float s0 = __ldg(hc_scale + 0);
    const float s1 = __ldg(hc_scale + 1);
    const float s2 = __ldg(hc_scale + 2);

    float x_pre = fma_rn(mul_f32(a_pre, rsqrt_s), s0, __ldg(hc_base + k));
    const float pre = add_f32(div_full(1.0f, add_f32(ex2_approx(mul_f32(x_pre, kNegLog2e)), 1.0f)), hc_eps);

    float x_post = fma_rn(mul_f32(a_post, rsqrt_s), s1, __ldg(hc_base + 4 + k));
    float post = div_full(1.0f, add_f32(ex2_approx(mul_f32(x_post, kNegLog2e)), 1.0f));
    post = mul_f32(post, hc_post_mult);

    float c[4];
    #pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
        c[kk] = fma_rn(mul_f32(mix_row[8 + j * 4 + kk], rsqrt_s), s2, __ldg(hc_base + 8 + j * 4 + kk));
    }

    // Row softmax over k (in-thread). max is exact in any order.
    const float m = max_f32(max_f32(c[0], c[2]), max_f32(c[1], c[3]));
    #pragma unroll
    for (int kk = 0; kk < 4; ++kk) c[kk] = ex2_approx(mul_f32(sub_f32(c[kk], m), kLog2e));

    // KERNEL 1 lane k: (c_k + c_{k^2}) + (c_{k^1} + c_{k^3}) == (c0 + c2) + (c1 + c3) for every k.
    float t = add_f32(add_f32(c[0], c[2]), add_f32(c[1], c[3]));
    #pragma unroll
    for (int kk = 0; kk < 4; ++kk) c[kk] = add_f32(div_full(c[kk], t), hc_eps);

    // Column sums over j across the 4 lanes: same expression as KERNEL 1's bfly(8), bfly(4).
    #pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
        float u = add_f32(c[kk], bfly(c[kk], 2));
        u = add_f32(u, bfly(u, 1));
        c[kk] = div_full(c[kk], add_f32(u, hc_eps));
    }

    #pragma unroll 1
    for (int it = 1; it < kSinkhornIters; ++it) {
        t = add_f32(add_f32(c[0], c[2]), add_f32(c[1], c[3]));
        const float te = add_f32(t, hc_eps);
        #pragma unroll
        for (int kk = 0; kk < 4; ++kk) c[kk] = div_full(c[kk], te);

        #pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            float u = add_f32(c[kk], bfly(c[kk], 2));
            u = add_f32(u, bfly(u, 1));
            c[kk] = div_full(c[kk], add_f32(u, hc_eps));
        }
    }

    if (valid) {
        next_post_out[static_cast<int64_t>(global_row) * 4 + k] = post;
        #pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            next_comb_out[static_cast<int64_t>(global_row) * 16 + j * 4 + kk] = c[kk];
        }
    }
    return pre;
}


// H41 kTail = 2 (SPREAD) tail, run by every CTA of the row after its partials are pushed. Warp 0 only does
// work; all threads take part in the final cluster barrier (every CTA stays resident until every CTA has
// received all of its pushes).
template <int kWorldSize, int kSinkhornIters, bool kFastSinkhorn, bool kEarlyTrigger>
__device__ __forceinline__ void oneshot_cluster_spread_tail(
    const OneshotArMhcParams& p, int t, int cr, int tid, int warp, int lane, uint32_t step,
    __nv_bfloat16 (*smem_r)[kClSlice], const float* smem_recv_p, float* smem_recv_sq, float* smem_mix,
    float* smem_pre, float* smem_nsq, uint32_t mbar0, uint32_t mbar1, const uint4* nw) {
    (void)smem_pre;
    (void)smem_nsq;
    if (warp == 0) {
        {
            PollDeadline dl;
            while (!mbar_try_wait_cluster(mbar0, 0u)) {
                if (dl.expired(p.deadline_ns)) __trap();
            }
        }
        const int ch = (lane < kChannels) ? lane : 0;
        float sum_v = 0.0f;
        #pragma unroll
        for (int sp = 0; sp < 32; ++sp) sum_v = __fadd_rn(sum_v, smem_recv_p[sp * 32 + ch]);
        smem_mix[lane] = sum_v;
        __syncwarp();
        float pre;
        if (p.comb_out_raw) {
            float post_v, c_v;
            pre = mhc_head_16lane(lane & 15, smem_mix, p.hc_scale, p.hc_base, p.rms_eps, p.hc_eps,
                                  p.hc_post_mult, post_v, c_v);
            if (cr == 0 && lane < 16) {
                if (lane < 4) p.next_post[static_cast<int64_t>(t) * 4 + lane] = post_v;
                p.next_comb[static_cast<int64_t>(t) * 16 + lane] = c_v;
            }
        } else if constexpr (kFastSinkhorn) {
            pre = sinkhorn_4lane_core<kSinkhornIters>(
                lane & 3, smem_mix, p.hc_scale, p.hc_base, t, (cr == 0) && (lane < 4), p.next_post, p.next_comb,
                p.rms_eps, p.hc_eps, p.hc_post_mult);
        } else {
            pre = sinkhorn_16lane_core<kSinkhornIters>(
                lane & 15, smem_mix, p.hc_scale, p.hc_base, t, (cr == 0) && (lane < 16), p.next_post, p.next_comb,
                p.rms_eps, p.hc_eps, p.hc_post_mult);
        }
        const float p0 = __shfl_sync(0xffffffffu, pre, 0);
        const float p1 = __shfl_sync(0xffffffffu, pre, 1);
        const float p2 = __shfl_sync(0xffffffffu, pre, 2);
        const float p3 = __shfl_sync(0xffffffffu, pre, 3);

        // Combine of this CTA's own 256 elements (lane -> 8 elements), same per-element ops as KERNEL 3.
        const uint4 u0 = *reinterpret_cast<const uint4*>(&smem_r[0][lane * 8]);
        const uint4 u1 = *reinterpret_cast<const uint4*>(&smem_r[1][lane * 8]);
        const uint4 u2 = *reinterpret_cast<const uint4*>(&smem_r[2][lane * 8]);
        const uint4 u3 = *reinterpret_cast<const uint4*>(&smem_r[3][lane * 8]);
        const __nv_bfloat162* b0 = reinterpret_cast<const __nv_bfloat162*>(&u0);
        const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(&u1);
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&u2);
        const __nv_bfloat162* b3 = reinterpret_cast<const __nv_bfloat162*>(&u3);
        float val[8];
        float sum_sq = 0.0f;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float2 f0 = __bfloat1622float2(b0[k]);
            const float2 f1 = __bfloat1622float2(b1[k]);
            const float2 f2 = __bfloat1622float2(b2[k]);
            const float2 f3 = __bfloat1622float2(b3[k]);
            float cx = __fmaf_rn(p3, f3.x, __fmaf_rn(p2, f2.x, __fmaf_rn(p1, f1.x, __fmul_rn(p0, f0.x))));
            float cy = __fmaf_rn(p3, f3.y, __fmaf_rn(p2, f2.y, __fmaf_rn(p1, f1.y, __fmul_rn(p0, f0.y))));
            const float2 crr = __bfloat1622float2(__floats2bfloat162_rn(cx, cy));
            val[2 * k] = crr.x;
            val[2 * k + 1] = crr.y;
            sum_sq = __fmaf_rn(crr.x, crr.x, sum_sq);
            sum_sq = __fmaf_rn(crr.y, crr.y, sum_sq);
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            sum_sq = __fadd_rn(sum_sq, __shfl_xor_sync(0xffffffffu, sum_sq, off));
        }
        if (lane < 16) {
            const uint32_t dst = static_cast<uint32_t>(lane);
            st_async_f32(mapa_shared_cluster(smem_addr_u32(&smem_recv_sq[cr]), dst), sum_sq,
                         mapa_shared_cluster(mbar1, dst));
        }
        {
            PollDeadline dl;
            while (!mbar_try_wait_cluster(mbar1, 0u)) {
                if (dl.expired(p.deadline_ns)) __trap();
            }
        }
        float total = 0.0f;
        #pragma unroll
        for (int q = 0; q < 16; ++q) total = __fadd_rn(total, smem_recv_sq[q]);
        float mean, inv_rms;
        asm("div.full.f32 %0, %1, %2;" : "=f"(mean) : "f"(total), "f"(4096.0f));
        asm("add.f32 %0, %1, %2;" : "=f"(mean) : "f"(mean), "f"(p.norm_eps));
        asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(inv_rms) : "f"(mean));
        const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&nw[0]);
        uint4 out_u;
        __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&out_u);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float2 wf = __bfloat1622float2(wp[k]);
            op[k] = __floats2bfloat162_rn(__fmul_rn(__fmul_rn(val[2 * k], inv_rms), wf.x),
                                          __fmul_rn(__fmul_rn(val[2 * k + 1], inv_rms), wf.y));
        }
        *reinterpret_cast<uint4*>(p.x_normed + static_cast<int64_t>(t) * kHidden + cr * kClSlice + lane * 8) = out_u;
        __syncwarp();
        if (cr == 0 && lane == 0) {
            // mbar1 complete => every CTA of this row read row_steps[t] before pushing its sum of squares.
            st_release_gpu_u32(p.row_steps + t, step + 1u);
        }
    }
    __syncthreads();
    if constexpr (!kEarlyTrigger) pdl_trigger();
    cluster_arrive_release();
    cluster_wait_acquire();
}

#if GLM53_C1_TP == 8 && defined(ARMHC_TP8_SLOT_POLL)
// The ring marker 0x8000 is the unique signed int16 minimum. Check the
// even and odd halfwords independently. The packet payload is unchanged.
__device__ __forceinline__ uint32_t armhc_min_pair(uint32_t a, uint32_t b) {
    uint32_t r;
    asm("min.s16x2 %0,%1,%2;" : "=r"(r) : "r"(a), "r"(b));
    return r;
}
__device__ __forceinline__ uint32_t armhc_min_packet(uint4 p) {
    return armhc_min_pair(armhc_min_pair(p.x, p.y), armhc_min_pair(p.z, p.w));
}
__device__ __forceinline__ bool armhc_packet_wait(uint32_t q) {
    bool hi, lo;
    __vibmin_s16x2(q, kSentU32, &hi, &lo);
    return hi | lo;
}
#endif

// H41 kTail: 0 = KERNEL 3 as before (cluster barrier #1, CTA 0 pulls partials + R_new over DSMEM);
//            1 = PUSH (bit-identical): every CTA st.async-pushes its R_new slice (warp 0, as soon as it is
//                computed) and its dot/sq partials into CTA 0's shared memory on one mbarrier; CTA 0 waits on
//                that mbarrier instead of cluster barrier #1 and reads everything locally. Same values, same
//                summation order, same thread mapping on CTA 0's tail.
//            2 = SPREAD (accumulation order only, Q2): partials pushed to all 16 CTAs; every CTA computes the
//                mix sum + head (identical instructions), the combine of its own 256 elements, a local sum of
//                squares (lane-sequential over 8 elements, then a 32-lane butterfly) pushed to all CTAs and
//                summed in CTA order 0..15; every CTA normalizes and stores its own 256 outputs. Only the
//                RMSNorm sum-of-squares order differs from KERNEL 3 (it is 1 ulp-level in inv_rms).
template <int kWorldSize, int kSinkhornIters, int kDeferredMode, bool kFastSinkhorn, bool kEarlyTrigger,
          int kTail = 0, int kMinBlk = 1, bool kXFirst = false, int kOpt = 0>
__global__ __launch_bounds__(kClThreads, kMinBlk) void oneshot_ar_mhc_cluster_kernel(
    const __grid_constant__ OneshotArMhcParams p) {
#if GLM53_C1_TP == 16
    static_assert(kWorldSize == 2 || kWorldSize == 4 || kWorldSize == 8 || kWorldSize == 16);
#else
    static_assert(kWorldSize == 2 || kWorldSize == 4 || kWorldSize == 8);
#endif  // GLM53_C1_TP
    // H106 post-exchange chain options (PUSH tail only; every one bit-identical to kOpt = 0):
    //   1 HOIST: CTA 0 warp 0 loads hc_scale / hc_base for the mHC head before griddepcontrol.wait;
    //   2 ESTEP: CTA 0 writes row_steps[t] = step + 1 (relaxed) right after its mbarrier wait instead of a
    //            st.release after the x_normed stores (the next reader is the next boundary, which only reads it
    //            after the grid-completion flush of this one; every CTA of the row read it before its pushes);
    //   4 SPLITR: R_new's 4 output streams on 4 warps (0, 2, 3, 5) instead of warp 0 alone; warp 0 replays
    //            the per-lane sum-of-squares FMA chain from smem_r afterwards (same order, same values);
    //   8 T256: the CTA-0 combine + RMSNorm on 256 threads (thread t + 128 takes vids j = 2, 3 of thread t and
    //            hands its bf16 values to thread t, which continues the same sequential FMA chain).
    static_assert(kOpt == 0 || (kTail == 1 && kXFirst), "H106 options need the PUSH + XFIRST kernel");
    constexpr bool kHoist = (kOpt & 1) != 0;
    constexpr bool kEStep = (kOpt & 2) != 0;
    constexpr bool kSplitR = (kOpt & 4) != 0;
    constexpr bool kT256 = (kOpt & 8) != 0;
    constexpr bool kTp4Pipe = (kOpt & 16) != 0;
#if GLM53_C1_TP == 8
    static_assert(!kTp4Pipe || ((kWorldSize == 4 || kWorldSize == 8) &&
                               kTail == 1 && kXFirst && kEarlyTrigger));
    static_assert(kWorldSize != 8 || !kTp4Pipe || kOpt == 63 || kOpt == 4159);
#elif GLM53_C1_TP == 16
    static_assert(!kTp4Pipe || ((kWorldSize == 4 || kWorldSize == 8 || kWorldSize == 16) &&
                               kTail == 1 && kXFirst && kEarlyTrigger));
    static_assert(kWorldSize != 8 || !kTp4Pipe || kOpt == 63);
#else
    static_assert(!kTp4Pipe || (kWorldSize == 4 && kTail == 1 && kXFirst && kEarlyTrigger));
#endif  // GLM53_C1_TP
    // Warps 0 and 1 produce x and the 4x4 coefficients. Four
    // independent consumers apply the residual transform in parallel.
    constexpr bool kRelay = (kOpt & 32) != 0;
#if GLM53_C1_TP == 8
    constexpr bool kPresend = (kOpt & 4096) != 0;
    constexpr bool kReceive = kWorldSize == 8 && kRelay;
    constexpr bool kDualRx = kReceive && true;
    static_assert(!kReceive || kT256);
    static_assert(!kPresend || (kRelay && kDeferredMode == 0 && kWorldSize == 8));
    static_assert(!kRelay || (kTp4Pipe && kSplitR && (kDeferredMode == 0 || kDeferredMode == 2)));
#elif GLM53_C1_TP == 16
    static_assert(!kRelay || (kTp4Pipe && kSplitR && (kDeferredMode == 0 || kDeferredMode == 2 || kWorldSize == 16)));
    constexpr bool kReceive = kWorldSize == 16;
    constexpr bool kDualRx = kReceive;
    constexpr bool kPresend = (kOpt & 4096) != 0;
    static_assert(!kPresend || (kReceive && kDeferredMode == 0));
    static_assert(!kReceive || (kRelay && (kOpt == 63 || kOpt == 4159) &&
                  kDeferredMode >= 0 && kDeferredMode <= 2));
#else
    static_assert(!kRelay || (kTp4Pipe && kSplitR && (kDeferredMode == 0 || kDeferredMode == 2)));
#endif  // GLM53_C1_TP
    const int tid = threadIdx.x;   // 0..255
    const int warp = tid >> 5;     // 0..7
    const int lane = tid & 31;
#if GLM53_C1_TP != 0
    // Warp 0 issues peer stores before loading its 24 FP32 weight vectors.
    // Other warps retain the original prefetch before the dependency wait.
    const bool late = kRelay && warp == 0;
#endif  // GLM53_C1_TP
    const int cr = blockIdx.x;     // == %cluster_ctarank (cluster spans x)
    const int t = blockIdx.y;      // row
    const int sub = warp >> 2;     // KERNEL-1 slice within this CTA (dot phase)
    const int wq = warp & 3;       // KERNEL-1 warp index (dot phase)
    const int h_base_w = (cr * kClSub + sub) * 128;

    __shared__ __align__(128) __nv_bfloat16 smem_r[4][kClSlice];
    __shared__ float smem_part[kClSub][32];
    __shared__ float smem_mix[32];
    __shared__ float smem_pre[4];
    __shared__ float smem_nsq[4];
    __shared__ float smem_comb[16];
    // H41 push buffers (kTail 1: R_new of all 16 CTAs [owner][stream][lane] + partials [cr][sub][ch] on CTA 0;
    // kTail 2: partials on every CTA + 16 sum-of-squares partials).
    constexpr int kRecvR = (kTail == 1) ? kClCtas * 4 * 32 : 1;
    constexpr int kRecvP = (kTail >= 1) ? kClCtas * kClSub * 32 : 1;
    __shared__ __align__(16) uint4 smem_recv_r[kRecvR];
    __shared__ __align__(16) float smem_recv_p[kRecvP];
    __shared__ __align__(16) float smem_recv_sq[16];
    __shared__ __align__(8) unsigned long long smem_mbar[2];
    __shared__ __align__(16) uint4 smem_xv[kSplitR ? 32 : 1];          // H106 SPLITR: x (bf16) per lane
    __shared__ __align__(16) uint4 smem_hi[kT256 ? 128 * 2 : 1];       // H106 T256: high-half combine values
    ARMHC_PROF_DECL(t == 0 && cr == 0 && tid == 0);
    ARMHC_TS(0);
    // CTA 0 (kTail 1) or every CTA (kTail 2) expects: 16 x (R_new 2048 B [kTail 1] + 50 partials x 4 B);
    // kTail 2 also 16 x 4 B of sum of squares on mbar[1].
    constexpr uint32_t kTxPart = static_cast<uint32_t>(kClCtas * (kClSub * kChannels) * 4);
    constexpr uint32_t kTx0 = (kTail == 1) ? static_cast<uint32_t>(kClCtas * 4 * 32 * 16) + kTxPart : kTxPart;
    const uint32_t mbar0 = smem_addr_u32(&smem_mbar[0]);
    const uint32_t mbar1 = smem_addr_u32(&smem_mbar[1]);
    if constexpr (kTail >= 1) {
        if (tid == 0 && (kTail == 2 || cr == 0)) {
            mbar_init_cta(mbar0, 1);
            mbar_init_cta(mbar1, 1);
            fence_mbar_init_cluster();
            mbar_arrive_expect_tx(mbar0, kTx0);
            if constexpr (kTail == 2) mbar_arrive_expect_tx(mbar1, static_cast<uint32_t>(kClCtas * 4));
        }
        __syncwarp();
        // Phase A: the mbarrier init/expect is visible cluster-wide before any peer pushes (waited after PDL).
        cluster_arrive_release();
    }

#if GLM53_C1_TP == 0
    // ---- Prologue (before PDL wait): ALL static weights this CTA needs.
#else
    // Prefetch static weights before the PDL wait except on the IPC warp of the relay.
#endif  // GLM53_C1_TP
    const float* fn[6];
    #pragma unroll
    for (int c = 0; c < 6; ++c) fn[c] = p.hc_fn + static_cast<int64_t>(wq + c * 4) * kDimK;
    float4 w[4][6];
    #pragma unroll
    for (int st = 0; st < 4; ++st) {
#if GLM53_C1_TP == 0
        #pragma unroll
        for (int c = 0; c < 6; ++c) w[st][c] = ld_global_nc_f4(fn[c] + st * kHidden + h_base_w + lane * 4);
#else
        if (!late) {
            #pragma unroll
            for (int c = 0; c < 6; ++c) w[st][c] = ld_global_nc_f4(fn[c] + st * kHidden + h_base_w + lane * 4);
        }
#endif  // GLM53_C1_TP
    }
    uint4 nw[4];
    if constexpr (kTail == 2) {
        if (tid < 32) nw[0] = reinterpret_cast<const uint4*>(p.norm_weight)[cr * 32 + tid];
    } else if constexpr (kT256) {
        // thread tl + 128 * h holds vids tl + 128 * (2h + {0, 1})
        if (cr == 0) {
            #pragma unroll
            for (int jj = 0; jj < 2; ++jj)
                nw[jj] = reinterpret_cast<const uint4*>(p.norm_weight)[(tid & 127) + ((tid >> 7) * 2 + jj) * 128];
        }
    } else if (cr == 0 && tid < 128) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) nw[j] = reinterpret_cast<const uint4*>(p.norm_weight)[tid + j * 128];
    }
    // H106 HOIST: static mHC head parameters of lane (j = l16 >> 2, k = l16 & 3), loaded before the PDL wait.
    float hz_s0 = 0.f, hz_s1 = 0.f, hz_s2 = 0.f, hz_bk = 0.f, hz_b4k = 0.f, hz_bjk = 0.f;
    if constexpr (kHoist) {
        if (cr == 0 && warp == 0) {
            const int l16 = lane & 15;
            hz_s0 = __ldg(p.hc_scale + 0);
            hz_s1 = __ldg(p.hc_scale + 1);
            hz_s2 = __ldg(p.hc_scale + 2);
            hz_bk = __ldg(p.hc_base + (l16 & 3));
            hz_b4k = __ldg(p.hc_base + 4 + (l16 & 3));
            hz_bjk = __ldg(p.hc_base + 8 + (l16 >> 2) * 4 + (l16 & 3));
        }
    }

    pdl_wait();
    ARMHC_TS(1);
    if constexpr (kEarlyTrigger) pdl_trigger();
    // The dual-receiver TP8 path obtains the same step in warp 7 below.
    uint32_t step_w7 = 0u;
    if constexpr (kEStep) {
#if GLM53_C1_TP == 8 && defined(ARMHC_TP8_SLOT_POLL)
        if (!kReceive && cr == 0 && tid == 224) step_w7 = ld_acquire_gpu_u32(p.row_steps + t);
#else
        if (cr == 0 && tid == 224) step_w7 = ld_acquire_gpu_u32(p.row_steps + t);
#endif
    }
    // Local partial and IPC ring are independent of cluster DSMEM.
    // Launch sends now. The reads of DSMEM still follow the cluster wait.
    uint4 pre_local{};
    uint32_t pre_step = 0u;
    if (kRelay && warp == 0) {
        const int h_off = cr * kClSlice + lane * 8;
        const int64_t vec_off = static_cast<int64_t>(t) * kRowVecs + (h_off >> 3);
        if constexpr (kDeferredMode == 2) {
            float4* fp32_ptr = reinterpret_cast<float4*>(p.moe_fp32 + static_cast<int64_t>(t) * kHidden + h_off);
            float4 f0 = ld_global_cg_f4(fp32_ptr + 0);
            float4 f1 = ld_global_cg_f4(fp32_ptr + 1);
            const float4 z4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            fp32_ptr[0] = z4;
            fp32_ptr[1] = z4;
            float local_acc[8] = {f0.x, f0.y, f0.z, f0.w, f1.x, f1.y, f1.z, f1.w};
            if (p.moe_shared != nullptr) {
                const uint4 sh_u4 = reinterpret_cast<const uint4*>(p.moe_shared)[vec_off];
                const __nv_bfloat162* s2 = reinterpret_cast<const __nv_bfloat162*>(&sh_u4);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    float2 sf = __bfloat1622float2(s2[i]);
                    local_acc[2 * i + 0] = add_f32(local_acc[2 * i + 0], sf.x);
                    local_acc[2 * i + 1] = add_f32(local_acc[2 * i + 1], sf.y);
                }
            }
            pre_local = pack_fp32_to_u4(local_acc);
#if GLM53_C1_TP == 16
        } else if constexpr (kDeferredMode == 1) {
            float local_acc[8];
            if (kWorldSize < 8 && p.moe_shared != nullptr) {
                const uint4 sh_u4 = reinterpret_cast<const uint4*>(p.moe_shared)[vec_off];
                const __nv_bfloat162* s2 = reinterpret_cast<const __nv_bfloat162*>(&sh_u4);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    float2 f = __bfloat1622float2(s2[i]);
                    local_acc[2 * i + 0] = f.x;
                    local_acc[2 * i + 1] = f.y;
                }
            } else {
                #pragma unroll
                for (int i = 0; i < 8; ++i) local_acc[i] = 0.0f;
            }
            const int row_w = t * p.moe_weights_row_stride;
            const int row_p = t * p.moe_perm_row_stride;
            const int h_vec = h_off >> 3;
            if (p.moe_top_k == 8) {
                int pidx[8];
                float ew[8];
                #pragma unroll
                for (int e = 0; e < 8; ++e) {
                    pidx[e] = __ldg(p.moe_perm_idx + row_p + e);
                    ew[e] = p.moe_weights_fp32
                        ? __ldg(reinterpret_cast<const float*>(p.moe_weights) + row_w + e)
                        : __bfloat162float(__ldg(reinterpret_cast<const __nv_bfloat16*>(p.moe_weights) + row_w + e));
                }
                uint4 r_u4[8];
                #pragma unroll
                for (int e = 0; e < 8; ++e) {
                    if (pidx[e] >= 0) {
                        const int64_t r_vec_off = static_cast<int64_t>(pidx[e]) * kRowVecs + h_vec;
                        r_u4[e] = reinterpret_cast<const uint4*>(p.moe_routed)[r_vec_off];
                    }
                }
                #pragma unroll
                for (int e = 0; e < 8; ++e) {
                    if (pidx[e] < 0) continue;
                    const float wt = ew[e];
                    const __nv_bfloat162* r2 = reinterpret_cast<const __nv_bfloat162*>(&r_u4[e]);
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        float2 f = __bfloat1622float2(r2[i]);
                        local_acc[2 * i + 0] = __fmaf_rn(f.x, wt, local_acc[2 * i + 0]);
                        local_acc[2 * i + 1] = __fmaf_rn(f.y, wt, local_acc[2 * i + 1]);
                    }
                }
            } else {
                for (int e = 0; e < p.moe_top_k; ++e) {
                    const int perm_idx = __ldg(p.moe_perm_idx + row_p + e);
                    if (perm_idx < 0) continue;
                    const float wt = p.moe_weights_fp32
                        ? __ldg(reinterpret_cast<const float*>(p.moe_weights) + row_w + e)
                        : __bfloat162float(__ldg(reinterpret_cast<const __nv_bfloat16*>(p.moe_weights) + row_w + e));
                    const int64_t r_vec_off = static_cast<int64_t>(perm_idx) * kRowVecs + h_vec;
                    const uint4 r_u4 = reinterpret_cast<const uint4*>(p.moe_routed)[r_vec_off];
                    const __nv_bfloat162* r2 = reinterpret_cast<const __nv_bfloat162*>(&r_u4);
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        float2 f = __bfloat1622float2(r2[i]);
                        local_acc[2 * i + 0] = __fmaf_rn(f.x, wt, local_acc[2 * i + 0]);
                        local_acc[2 * i + 1] = __fmaf_rn(f.y, wt, local_acc[2 * i + 1]);
                    }
                }
            }
            if constexpr (kWorldSize >= 8) {
                // H80: stock TP8 (compute_deferred_moe_u4) order: routed experts first, then + shared.
                if (p.moe_shared != nullptr) {
                    const uint4 sh_u4 = reinterpret_cast<const uint4*>(p.moe_shared)[vec_off];
                    const __nv_bfloat162* s2 = reinterpret_cast<const __nv_bfloat162*>(&sh_u4);
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        float2 f = __bfloat1622float2(s2[i]);
                        local_acc[2 * i + 0] = add_f32(local_acc[2 * i + 0], f.x);
                        local_acc[2 * i + 1] = add_f32(local_acc[2 * i + 1], f.y);
                    }
                }
            }
            pre_local = pack_fp32_to_u4(local_acc);
#endif  // GLM53_C1_TP
        } else {
            pre_local = reinterpret_cast<const uint4*>(p.x_local)[vec_off];
        }
        pre_step = ld_acquire_gpu_u32(p.row_steps + t);
#if GLM53_C1_TP == 4
        const uint4 v = tp4_canon(pre_local);
        const int64_t off = static_cast<int64_t>(pre_step & 3u) * p.slot_stride_u4 + vec_off;
        st_sys_u4(p.peer_buf[0] + off, v);
        st_sys_u4(p.peer_buf[1] + off + p.lane_stride_u4, v);
        st_sys_u4(p.peer_buf[2] + off + 2 * p.lane_stride_u4, v);
    }
    float first_comb = 0.f;
    if (kRelay && warp == 1) {
        first_comb = p.prev_comb[static_cast<int64_t>(t) * 16 + (lane & 15)];
    }
    if (late) {
        #pragma unroll
        for (int st = 0; st < 4; ++st) {
            #pragma unroll
            for (int c = 0; c < 6; ++c) w[st][c] = ld_global_nc_f4(fn[c] + st * kHidden + h_base_w + lane * 4);
        }
    }
#elif GLM53_C1_TP == 8
        if constexpr (!kPresend) {
            const uint4 v = tp4_canon(pre_local);
#ifdef ARMHC_TP8_SLOT_POLL
            const int64_t off = static_cast<int64_t>(pre_step & 3u) * (kReceive ? kMc8Slot : p.slot_stride_u4) + vec_off;
#else
            const int64_t off = static_cast<int64_t>(pre_step & 3u) * p.slot_stride_u4 + vec_off;
#endif
            if constexpr (kWorldSize == 8) {
                // H80 multicast only. Each sender writes its own lane.
#ifdef ARMHC_TP8_SLOT_POLL
                multimem_st_sys_u4(p.mc_buf + off + static_cast<int64_t>(p.rank) * kMc8Lane, v);
#else
                multimem_st_sys_u4(p.mc_buf + off + static_cast<int64_t>(p.rank) * p.lane_stride_u4, v);
#endif
            } else {
                st_sys_u4(p.peer_buf[0] + off, v);
                st_sys_u4(p.peer_buf[1] + off + p.lane_stride_u4, v);
                st_sys_u4(p.peer_buf[2] + off + 2 * p.lane_stride_u4, v);
            }
        }
        if constexpr (kReceive) {
            // The sign of a local zero remains available to its owner's sum.
            // smem_hi is only consumed by the RMS tail after the dot barrier.
            smem_hi[lane] = pre_local;
            asm volatile("barrier.cta.arrive 4, %0;" :: "n"(kDualRx ? 96 : 64) : "memory");
            const uint4 marker = make_uint4(kSentU32, kSentU32, kSentU32, kSentU32);
#ifdef ARMHC_TP8_SLOT_POLL
            const int64_t clear = static_cast<int64_t>((pre_step + 2u) & 3u) * kMc8Slot + vec_off;
#else
            const int64_t clear = static_cast<int64_t>((pre_step + 2u) & 3u) * p.slot_stride_u4 + vec_off;
#endif
            #pragma unroll
            for (int r = 0; r < 8; ++r)
#ifdef ARMHC_TP8_SLOT_POLL
                st_sys_u4(p.my_buf + clear + static_cast<int64_t>(r) * kMc8Lane, marker);
#else
                st_sys_u4(p.my_buf + clear + static_cast<int64_t>(r) * p.lane_stride_u4, marker);
#endif
        }
    }
    if (kReceive && (warp == 6 || (kDualRx && warp == 7))) {
        // An independent packet snapshot per rank. All eight words for the
        // local rank are taken unmodified from warp 0, including signed zeros.
        constexpr int count = kDualRx ? 4 : 8;
        const int first = kDualRx && warp == 7 ? 4 : 0;
        const int64_t vec = static_cast<int64_t>(t) * kRowVecs + cr * (kClSlice / 8) + lane;
        const uint32_t epoch = ld_acquire_gpu_u32(p.row_steps + t);
#ifdef ARMHC_TP8_SLOT_POLL
        // Thread 224 in CTA 0 participates in this acquire for both served
        // kOpt values. It alone increments the counter after mbar0 completes.
        static_assert(!kReceive || kDualRx);
        step_w7 = epoch;
        const uint4* base = p.my_buf + static_cast<int64_t>(epoch & 3u) * kMc8Slot + vec
                         + static_cast<int64_t>(first) * kMc8Lane;
#else
        const uint4* base = p.my_buf + static_cast<int64_t>(epoch & 3u) * p.slot_stride_u4 + vec
                         + static_cast<int64_t>(first) * p.lane_stride_u4;
#endif
        uint4 rq[count];
        const uint32_t todo = ((0xffu & ~(1u << p.rank)) >> first) & ((1u << count) - 1u);
        #pragma unroll
        for (int r = 0; r < count; ++r) {
#ifdef ARMHC_TP8_SLOT_POLL
            if (r + first != p.rank) rq[r] = ld_sys_u4(base + static_cast<int64_t>(r) * kMc8Lane);
#else
            if (r + first != p.rank) rq[r] = ld_sys_u4(base + static_cast<int64_t>(r) * p.lane_stride_u4);
#endif
            else rq[r] = make_uint4(0u, 0u, 0u, 0u);
        }
        asm volatile("barrier.cta.sync 4, %0;" :: "n"(kDualRx ? 96 : 64) : "memory");
        #pragma unroll
        for (int r = 0; r < count; ++r)
            if (r + first == p.rank) rq[r] = smem_hi[lane];
#ifdef ARMHC_TP8_SLOT_POLL
        // Test every BF16 half for the same -0 sentinel as ppoll2_wait.
        // A completed sender is never reloaded. Only the readiness masks
        // use packed integer operations, leaving rank-order FP32 math intact.
        PollDeadline rx_dl;
        uint32_t pending = todo;
        for (;;) {
            uint32_t missing = 0;
            #pragma unroll
            for (int r = 0; r < count; ++r) {
                missing |= armhc_packet_wait(armhc_min_packet(rq[r])) ? (1u << r) : 0u;
            }
            pending &= missing;
            if (!pending) break;
            if (rx_dl.expired(p.deadline_ns)) __trap();
            #pragma unroll
            for (int r = 0; r < count; ++r) {
                if ((pending >> r) & 1u) rq[r] = ld_sys_u4(base + static_cast<int64_t>(r) * kMc8Lane);
            }
        }
#else
        ppoll2_wait<count>(rq, base, p.lane_stride_u4, todo, p.deadline_ns);
#endif
        // Keep the original rank 0..7 FP32 recurrence. Warp 6 passes the
        // exact 8-float partial across barrier 5 after consuming ranks 0..3.
        float acc[8] = {};
        if (kDualRx && warp == 7) {
            asm volatile("barrier.cta.sync 5, 64;" ::: "memory");
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                const uint4 carry = smem_hi[32 * (1+j) + lane];
                acc[4*j + 0] = __uint_as_float(carry.x);
                acc[4*j + 1] = __uint_as_float(carry.y);
                acc[4*j + 2] = __uint_as_float(carry.z);
                acc[4*j + 3] = __uint_as_float(carry.w);
            }
        }
        #pragma unroll
        for (int r = 0; r < count; ++r) acc_u4_fp32(acc, rq[r]);
        if (kDualRx && warp == 6) {
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                smem_hi[32 * (1+j) + lane] = make_uint4(__float_as_uint(acc[4*j]),
                    __float_as_uint(acc[4*j+1]), __float_as_uint(acc[4*j+2]), __float_as_uint(acc[4*j+3]));
            }
            asm volatile("barrier.cta.arrive 5, 64;" ::: "memory");
        } else {
            smem_xv[lane] = pack_fp32_to_u4(acc);
            asm volatile("barrier.cta.arrive 2, 192;" ::: "memory");
        }
    }
    float first_comb = 0.f;
    if (kRelay && warp == 1) {
        first_comb = p.prev_comb[static_cast<int64_t>(t) * 16 + (lane & 15)];
    }
    if (late) {
        #pragma unroll
        for (int st = 0; st < 4; ++st) {
            #pragma unroll
            for (int c = 0; c < 6; ++c) w[st][c] = ld_global_nc_f4(fn[c] + st * kHidden + h_base_w + lane * 4);
        }
    }
#elif GLM53_C1_TP == 16
        if constexpr (!kPresend) {
            const uint4 v = tp4_canon(pre_local);
#ifdef ARMHC_TP16_SLOT_POLL
            const int64_t slot_stride = kReceive ? kMc16Slot : p.slot_stride_u4;
            const int64_t lane_stride = kReceive ? kMc16Lane : p.lane_stride_u4;
            const int64_t off = static_cast<int64_t>(pre_step & 3u) * slot_stride + vec_off;
#else
            const int64_t off = static_cast<int64_t>(pre_step & 3u) * p.slot_stride_u4 + vec_off;
#endif
            if constexpr (kWorldSize == 8 || kWorldSize == 16) {
                // Each sender multicasts its own lane.
#ifdef ARMHC_TP16_SLOT_POLL
                multimem_st_sys_u4(p.mc_buf + off + static_cast<int64_t>(p.rank) * lane_stride, v);
#else
                multimem_st_sys_u4(p.mc_buf + off + static_cast<int64_t>(p.rank) * p.lane_stride_u4, v);
#endif
            } else {
                st_sys_u4(p.peer_buf[0] + off, v);
#ifdef ARMHC_TP16_SLOT_POLL
                st_sys_u4(p.peer_buf[1] + off + lane_stride, v);
                st_sys_u4(p.peer_buf[2] + off + 2 * lane_stride, v);
#else
                st_sys_u4(p.peer_buf[1] + off + p.lane_stride_u4, v);
                st_sys_u4(p.peer_buf[2] + off + 2 * p.lane_stride_u4, v);
#endif
            }
        }
        if constexpr (kReceive) {
            // The sign of a local zero remains available to its owner's sum.
            // smem_hi is only consumed by the RMS tail after the dot barrier.
            smem_hi[lane] = pre_local;
            asm volatile("barrier.cta.arrive 4, %0;" :: "n"(96) : "memory");
            const uint4 marker = make_uint4(kSentU32, kSentU32, kSentU32, kSentU32);
#ifdef ARMHC_TP16_SLOT_POLL
            const int64_t clear = static_cast<int64_t>((pre_step + 2u) & 3u) * kMc16Slot + vec_off;
#else
            const int64_t clear = static_cast<int64_t>((pre_step + 2u) & 3u) * p.slot_stride_u4 + vec_off;
#endif
            #pragma unroll
            for (int r = 0; r < 16; ++r)
#ifdef ARMHC_TP16_SLOT_POLL
                st_sys_u4(p.my_buf + clear + static_cast<int64_t>(r) * kMc16Lane, marker);
#else
                st_sys_u4(p.my_buf + clear + static_cast<int64_t>(r) * p.lane_stride_u4, marker);
#endif
        }
    }
    if (kReceive && (warp == 6 || (kDualRx && warp == 7))) {
        // An independent packet snapshot per rank. All eight words for the
        // local rank are taken unmodified from warp 0, including signed zeros.
        constexpr int count = 8;
        const int first = kDualRx && warp == 7 ? 8 : 0;
        const int64_t vec = static_cast<int64_t>(t) * kRowVecs + cr * (kClSlice / 8) + lane;
        const uint32_t epoch = ld_acquire_gpu_u32(p.row_steps + t);
#ifdef ARMHC_TP16_SLOT_POLL
        const uint4* base = p.my_buf + static_cast<int64_t>(epoch & 3u) * kMc16Slot + vec
                         + static_cast<int64_t>(first) * kMc16Lane;
#else
        const uint4* base = p.my_buf + static_cast<int64_t>(epoch & 3u) * p.slot_stride_u4 + vec
                         + static_cast<int64_t>(first) * p.lane_stride_u4;
#endif
        uint4 rq[count];
        const uint32_t todo = ((0xffffu & ~(1u << p.rank)) >> first) & ((1u << count) - 1u);
#ifdef ARMHC_TP16_SLOT_POLL
        // Issue all eight independent system loads together. The local snapshot
        // is discarded below and excluded from todo, even for a local -0.
#endif
        #pragma unroll
        for (int r = 0; r < count; ++r) {
#ifdef ARMHC_TP16_SLOT_POLL
            rq[r] = ld_sys_u4(base + static_cast<int64_t>(r) * kMc16Lane);
#else
            if (r + first != p.rank) rq[r] = ld_sys_u4(base + static_cast<int64_t>(r) * p.lane_stride_u4);
            else rq[r] = make_uint4(0u, 0u, 0u, 0u);
#endif
        }
        asm volatile("barrier.cta.sync 4, %0;" :: "n"(96) : "memory");
        #pragma unroll
        for (int r = 0; r < count; ++r)
            if (r + first == p.rank) rq[r] = smem_hi[lane];
#ifdef ARMHC_TP16_SLOT_POLL
        // Test every BF16 half for the same -0 sentinel as ppoll2_wait.
        // A completed sender is never reloaded. Only the readiness masks
        // use packed integer operations, leaving rank-order FP32 math intact.
        PollDeadline rx_dl;
        uint32_t pending = todo;
        for (;;) {
            uint32_t missing = 0;
            #pragma unroll
            for (int r = 0; r < count; ++r) {
                missing |= (tp4_missing(rq[r]) & kSentU32) ? (1u << r) : 0u;
            }
            pending &= missing;
            if (!pending) break;
            if (rx_dl.expired(p.deadline_ns)) __trap();
            #pragma unroll
            for (int r = 0; r < count; ++r) {
                if ((pending >> r) & 1u) rq[r] = ld_sys_u4(base + static_cast<int64_t>(r) * kMc16Lane);
            }
        }
#else
        ppoll2_wait<count>(rq, base, p.lane_stride_u4, todo, p.deadline_ns);
#endif
        // Keep the absolute rank 0..15 FP32 recurrence. Warp 6 passes the
        // exact 8-float partial across barrier 5 after consuming ranks 0..7.
        float acc[8] = {};
        if (kDualRx && warp == 7) {
            asm volatile("barrier.cta.sync 5, 64;" ::: "memory");
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                const uint4 carry = smem_hi[32 * (1+j) + lane];
                acc[4*j + 0] = __uint_as_float(carry.x);
                acc[4*j + 1] = __uint_as_float(carry.y);
                acc[4*j + 2] = __uint_as_float(carry.z);
                acc[4*j + 3] = __uint_as_float(carry.w);
            }
        }
        #pragma unroll
        for (int r = 0; r < count; ++r) acc_u4_fp32(acc, rq[r]);
        if (kDualRx && warp == 6) {
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                smem_hi[32 * (1+j) + lane] = make_uint4(__float_as_uint(acc[4*j]),
                    __float_as_uint(acc[4*j+1]), __float_as_uint(acc[4*j+2]), __float_as_uint(acc[4*j+3]));
            }
            asm volatile("barrier.cta.arrive 5, 64;" ::: "memory");
        } else {
            smem_xv[lane] = pack_fp32_to_u4(acc);
            asm volatile("barrier.cta.arrive 2, 192;" ::: "memory");
        }
    }
    float first_comb = 0.f;
    if (kRelay && warp == 1) {
        first_comb = p.prev_comb[static_cast<int64_t>(t) * 16 + (lane & 15)];
    }
    if (late) {
        #pragma unroll
        for (int st = 0; st < 4; ++st) {
            #pragma unroll
            for (int c = 0; c < 6; ++c) w[st][c] = ld_global_nc_f4(fn[c] + st * kHidden + h_base_w + lane * 4);
        }
    }
#else
        const uint4 v = tp4_canon(pre_local);
        const int64_t off = static_cast<int64_t>(pre_step & 3u) * p.slot_stride_u4 + vec_off;
        st_sys_u4(p.peer_buf[0] + off, v);
        st_sys_u4(p.peer_buf[1] + off + p.lane_stride_u4, v);
        st_sys_u4(p.peer_buf[2] + off + 2 * p.lane_stride_u4, v);
    }
#endif  // GLM53_C1_TP
    if constexpr (kTail >= 1) cluster_wait_acquire();
    // Push targets: CTA 0's buffers (kTail 1). kTail 2 maps per destination below.
    const uint32_t recv_r0 = (kTail == 1) ? mapa_shared_cluster(smem_addr_u32(&smem_recv_r[0]), 0u) : 0u;
    const uint32_t recv_p0 = (kTail == 1) ? mapa_shared_cluster(smem_addr_u32(&smem_recv_p[0]), 0u) : 0u;
    const uint32_t mbar0_c0 = (kTail == 1) ? mapa_shared_cluster(mbar0, 0u) : 0u;

    // H48 kXFirst: warp 0 issues its local-partial loads before the row_steps acquire load (one L2 round trip
    // off the AR send path; same values). Other threads do not use step on the kTail 1 path.
    uint32_t step = kXFirst ? 0u : ld_acquire_gpu_u32(p.row_steps + t);
    uint32_t slot = step & 3u;
    uint32_t clear_slot = (step + 2u) & 3u;

    // Deferred Sinkhorn of the previous boundary (warp 1, overlapped with warp 0's AR).
    if constexpr (kRelay) {
        if (warp == 1) {
#if GLM53_C1_TP == 0
            const float craw = p.prev_comb[static_cast<int64_t>(t) * 16 + (lane & 15)];
#else
            const float craw = first_comb;
#endif  // GLM53_C1_TP
            const float cfin = p.comb_in_raw ? tp4_sinkhorn<kSinkhornIters>(craw, p.hc_eps) : craw;
            if (lane < 16) smem_comb[lane] = cfin;
            asm volatile("barrier.cta.arrive 2, 192;" ::: "memory");
        }
    } else if (p.comb_in_raw && warp == 1) {
        const float craw = p.prev_comb[static_cast<int64_t>(t) * 16 + (lane & 15)];
        const float cfin = kTp4Pipe ? tp4_sinkhorn<kSinkhornIters>(craw, p.hc_eps)
                                   : sinkhorn_tail_16lane<kSinkhornIters>(craw, p.hc_eps);
        if (lane < 16) smem_comb[lane] = cfin;
        asm volatile("barrier.cta.arrive 1, 64;" ::: "memory");
    }

    // ---- Phase 0 + 1a (warp 0: lanes 0-15 = slice 0, 16-31 = slice 1; KERNEL 1's tid < 16 work).
#if GLM53_C1_TP >= 8
    if (!kReceive && warp == 0) {
#else
    if (warp == 0) {
#endif  // GLM53_C1_TP
        float sq_local = 0.0f;
        const int h_off = cr * kClSlice + lane * 8;
        const int64_t vec_off = static_cast<int64_t>(t) * kRowVecs + (h_off >> 3);

        uint4 local_u4;
        if constexpr (kRelay) {
            local_u4 = pre_local;
        } else if constexpr (kDeferredMode == 2) {
            float4* fp32_ptr = reinterpret_cast<float4*>(p.moe_fp32 + static_cast<int64_t>(t) * kHidden + h_off);
            float4 f0 = ld_global_cg_f4(fp32_ptr + 0);
            float4 f1 = ld_global_cg_f4(fp32_ptr + 1);
            const float4 z4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            fp32_ptr[0] = z4;
            fp32_ptr[1] = z4;
            float local_acc[8] = {f0.x, f0.y, f0.z, f0.w, f1.x, f1.y, f1.z, f1.w};
            if (p.moe_shared != nullptr) {
                const uint4 sh_u4 = reinterpret_cast<const uint4*>(p.moe_shared)[vec_off];
                const __nv_bfloat162* s2 = reinterpret_cast<const __nv_bfloat162*>(&sh_u4);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    float2 sf = __bfloat1622float2(s2[i]);
                    local_acc[2 * i + 0] = add_f32(local_acc[2 * i + 0], sf.x);
                    local_acc[2 * i + 1] = add_f32(local_acc[2 * i + 1], sf.y);
                }
            }
            local_u4 = pack_fp32_to_u4(local_acc);
        } else if constexpr (kDeferredMode == 1) {
            float local_acc[8];
            if (kWorldSize != 8 && p.moe_shared != nullptr) {
                const uint4 sh_u4 = reinterpret_cast<const uint4*>(p.moe_shared)[vec_off];
                const __nv_bfloat162* s2 = reinterpret_cast<const __nv_bfloat162*>(&sh_u4);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    float2 f = __bfloat1622float2(s2[i]);
                    local_acc[2 * i + 0] = f.x;
                    local_acc[2 * i + 1] = f.y;
                }
            } else {
                #pragma unroll
                for (int i = 0; i < 8; ++i) local_acc[i] = 0.0f;
            }
            const int row_w = t * p.moe_weights_row_stride;
            const int row_p = t * p.moe_perm_row_stride;
            const int h_vec = h_off >> 3;
            if (p.moe_top_k == 8) {
                int pidx[8];
                float ew[8];
                #pragma unroll
                for (int e = 0; e < 8; ++e) {
                    pidx[e] = __ldg(p.moe_perm_idx + row_p + e);
                    ew[e] = p.moe_weights_fp32
                        ? __ldg(reinterpret_cast<const float*>(p.moe_weights) + row_w + e)
                        : __bfloat162float(__ldg(reinterpret_cast<const __nv_bfloat16*>(p.moe_weights) + row_w + e));
                }
                uint4 r_u4[8];
                #pragma unroll
                for (int e = 0; e < 8; ++e) {
                    if (pidx[e] >= 0) {
                        const int64_t r_vec_off = static_cast<int64_t>(pidx[e]) * kRowVecs + h_vec;
                        r_u4[e] = reinterpret_cast<const uint4*>(p.moe_routed)[r_vec_off];
                    }
                }
                #pragma unroll
                for (int e = 0; e < 8; ++e) {
                    if (pidx[e] < 0) continue;
                    const float wt = ew[e];
                    const __nv_bfloat162* r2 = reinterpret_cast<const __nv_bfloat162*>(&r_u4[e]);
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        float2 f = __bfloat1622float2(r2[i]);
                        local_acc[2 * i + 0] = __fmaf_rn(f.x, wt, local_acc[2 * i + 0]);
                        local_acc[2 * i + 1] = __fmaf_rn(f.y, wt, local_acc[2 * i + 1]);
                    }
                }
            } else {
                for (int e = 0; e < p.moe_top_k; ++e) {
                    const int perm_idx = __ldg(p.moe_perm_idx + row_p + e);
                    if (perm_idx < 0) continue;
                    const float wt = p.moe_weights_fp32
                        ? __ldg(reinterpret_cast<const float*>(p.moe_weights) + row_w + e)
                        : __bfloat162float(__ldg(reinterpret_cast<const __nv_bfloat16*>(p.moe_weights) + row_w + e));
                    const int64_t r_vec_off = static_cast<int64_t>(perm_idx) * kRowVecs + h_vec;
                    const uint4 r_u4 = reinterpret_cast<const uint4*>(p.moe_routed)[r_vec_off];
                    const __nv_bfloat162* r2 = reinterpret_cast<const __nv_bfloat162*>(&r_u4);
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        float2 f = __bfloat1622float2(r2[i]);
                        local_acc[2 * i + 0] = __fmaf_rn(f.x, wt, local_acc[2 * i + 0]);
                        local_acc[2 * i + 1] = __fmaf_rn(f.y, wt, local_acc[2 * i + 1]);
                    }
                }
            }
            if constexpr (kWorldSize == 8) {
                // H80: stock TP8 (compute_deferred_moe_u4) order: routed experts first, then + shared.
                if (p.moe_shared != nullptr) {
                    const uint4 sh_u4 = reinterpret_cast<const uint4*>(p.moe_shared)[vec_off];
                    const __nv_bfloat162* s2 = reinterpret_cast<const __nv_bfloat162*>(&sh_u4);
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        float2 f = __bfloat1622float2(s2[i]);
                        local_acc[2 * i + 0] = add_f32(local_acc[2 * i + 0], f.x);
                        local_acc[2 * i + 1] = add_f32(local_acc[2 * i + 1], f.y);
                    }
                }
            }
            local_u4 = pack_fp32_to_u4(local_acc);
        } else {
            local_u4 = reinterpret_cast<const uint4*>(p.x_local)[vec_off];
        }
        if constexpr (kXFirst) {
            step = kRelay ? pre_step : ld_acquire_gpu_u32(p.row_steps + t);
            slot = step & 3u;
            clear_slot = (step + 2u) & 3u;
        }
        const uint4 send_u4 = kTp4Pipe ? tp4_canon(local_u4) : canon_u4(local_u4);

        if constexpr (kRelay) {
            // Already posted before cluster_wait_acquire().
        } else if constexpr (kWorldSize == 8) {
            // H80 TP8 (2 trays, MNNVL fabric ring [4 slots][8 lanes][max_m][512]): lane = sender rank, as the
            // stock oneshot_mnnvl_tp8 ring. One NVSwitch multicast store (or 7 unicast stores).
            const int64_t my_lane_off = static_cast<int64_t>(slot) * p.slot_stride_u4 + vec_off +
                                        static_cast<int64_t>(p.rank) * p.lane_stride_u4;
            if (p.mc_buf != nullptr) {
                multimem_st_sys_u4(p.mc_buf + my_lane_off, send_u4);
            } else {
                #pragma unroll
                for (int d = 1; d < 8; ++d) st_sys_u4(p.peer8[(p.rank + d) & 7] + my_lane_off, send_u4);
            }
        } else if constexpr (kWorldSize == 2) {
            st_sys_u4(p.peer_buf[0] + static_cast<int64_t>(slot) * p.slot_stride_u4 + vec_off, send_u4);
        } else {
            const int64_t base_off = static_cast<int64_t>(slot) * p.slot_stride_u4 + vec_off;
            st_sys_u4(p.peer_buf[0] + base_off + 0 * p.lane_stride_u4, send_u4);
            st_sys_u4(p.peer_buf[1] + base_off + 1 * p.lane_stride_u4, send_u4);
            st_sys_u4(p.peer_buf[2] + base_off + 2 * p.lane_stride_u4, send_u4);
        }

        const uint4 sent_u4 = make_uint4(kSentU32, kSentU32, kSentU32, kSentU32);
        if constexpr (kWorldSize == 8) {
            const int64_t clr_base = static_cast<int64_t>(clear_slot) * p.slot_stride_u4 + vec_off;
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                if (p.mc_buf == nullptr && r == p.rank) continue;
                st_sys_u4(p.my_buf + clr_base + static_cast<int64_t>(r) * p.lane_stride_u4, sent_u4);
            }
        } else if constexpr (kWorldSize == 2) {
            st_sys_u4(p.my_buf + static_cast<int64_t>(clear_slot) * p.slot_stride_u4 + vec_off, sent_u4);
        } else {
            const int64_t clr_base = static_cast<int64_t>(clear_slot) * p.slot_stride_u4 + vec_off;
            st_sys_u4(p.my_buf + clr_base + 0 * p.lane_stride_u4, sent_u4);
            st_sys_u4(p.my_buf + clr_base + 1 * p.lane_stride_u4, sent_u4);
            st_sys_u4(p.my_buf + clr_base + 2 * p.lane_stride_u4, sent_u4);
        }
        ARMHC_TS(2);

        float post[4], comb[16];
        uint4 rv[4];
        if constexpr (!kRelay) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) post[i] = __ldg(p.prev_post + static_cast<int64_t>(t) * 4 + i);
            if (!p.comb_in_raw) {
                #pragma unroll
                for (int i = 0; i < 16; ++i) comb[i] = __ldg(p.prev_comb + static_cast<int64_t>(t) * 16 + i);
            }

            const __nv_bfloat16* r_in_row = p.residual + static_cast<int64_t>(t) * kDimK;
            #pragma unroll
            for (int r = 0; r < 4; ++r) rv[r] = *reinterpret_cast<const uint4*>(r_in_row + r * kHidden + h_off);
        }

        float acc_x[8];
        if constexpr (kWorldSize == 8) {
            // H80: stock TP8 order: FP32 sum from 0 in absolute rank order 0..7 (own partial at p.rank):
            // bit-identical across ranks and to oneshot_tp8_ar_mhc_kernel's AR.
            #pragma unroll
            for (int i = 0; i < 8; ++i) acc_x[i] = 0.0f;
            const int64_t slot_off = static_cast<int64_t>(slot) * p.slot_stride_u4 + vec_off;
#ifdef ARMHC_PPOLL
            // H92 parallel poll: issue the 7 lane loads at once and re-poll only lanes still holding the
            // sentinel, instead of one dependent L2 round trip per lane. Same values, same rank-order sum.
            uint4 rq[8];
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                if (r != p.rank) rq[r] = ld_sys_u4(p.my_buf + slot_off + static_cast<int64_t>(r) * p.lane_stride_u4);
                else rq[r] = local_u4;
            }
#ifdef ARMHC_PPOLL2
#if GLM53_C1_TP >= 8
            if constexpr (kRelay) {
                // Test all BF16 halves of every pending rank in parallel.
                // Each rank retains the first complete vector until the sum.
                uint32_t todo = 0xffu & ~(1u << p.rank);
                PollDeadline dl;
                while (true) {
                    uint32_t missing = 0u;
                    #pragma unroll
                    for (int r = 0; r < 8; ++r)
                        if (tp4_missing(rq[r]) & 0x80008000u) missing |= 1u << r;
                    todo &= missing;
                    if (!todo) break;
                    if (dl.expired(p.deadline_ns)) __trap();
                    #pragma unroll
                    for (int r = 0; r < 8; ++r)
                        if ((todo >> r) & 1u)
                            rq[r] = ld_sys_u4(p.my_buf + slot_off + static_cast<int64_t>(r) * p.lane_stride_u4);
                }
            } else {
                ppoll2_wait<8>(rq, p.my_buf + slot_off, p.lane_stride_u4, 0xffu & ~(1u << p.rank), p.deadline_ns);
            }
#else
            ppoll2_wait<8>(rq, p.my_buf + slot_off, p.lane_stride_u4, 0xffu & ~(1u << p.rank), p.deadline_ns);
#endif  // GLM53_C1_TP
#else
            {
                PollDeadline dl;
                bool pend = true;
                while (pend) {
                    pend = false;
                    #pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        if (r != p.rank && has_sentinel_u4(rq[r])) {
                            rq[r] = ld_sys_u4(p.my_buf + slot_off + static_cast<int64_t>(r) * p.lane_stride_u4);
                            pend = true;
                        }
                    }
                    if (pend && dl.expired(p.deadline_ns)) __trap();
                }
            }
#endif
            #pragma unroll
            for (int r = 0; r < 8; ++r) acc_u4_fp32(acc_x, rq[r]);
#else
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                uint4 rp;
                if (r == p.rank) {
                    rp = local_u4;
                } else {
                    const uint4* poll_ptr = p.my_buf + slot_off + static_cast<int64_t>(r) * p.lane_stride_u4;
                    rp = ld_sys_u4(poll_ptr);
                    PollDeadline dl;
                    while (has_sentinel_u4(rp)) {
                        if (dl.expired(p.deadline_ns)) __trap();
                        rp = ld_sys_u4(poll_ptr);
                    }
                }
                acc_u4_fp32(acc_x, rp);
            }
#endif
        } else {
        const __nv_bfloat162* lb2 = reinterpret_cast<const __nv_bfloat162*>(&local_u4);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 f = __bfloat1622float2(lb2[i]);
            acc_x[2 * i + 0] = f.x;
            acc_x[2 * i + 1] = f.y;
        }
        }

        if constexpr (kWorldSize == 8) {
        } else if constexpr (kWorldSize == 2) {
            const uint4* poll_ptr = p.my_buf + static_cast<int64_t>(slot) * p.slot_stride_u4 + vec_off;
            uint4 r0 = ld_sys_u4(poll_ptr);
            PollDeadline dl;
            while (has_sentinel_u4(r0)) {
                if (dl.expired(p.deadline_ns)) __trap();
                r0 = ld_sys_u4(poll_ptr);
            }
            acc_u4_fp32(acc_x, r0);
        } else if constexpr (kTp4Pipe) {
            const int64_t recv_base = static_cast<int64_t>(slot) * p.slot_stride_u4 + vec_off;
            tp4_poll(acc_x, p.my_buf + recv_base, p.lane_stride_u4, p.deadline_ns);
        } else {
            const int64_t recv_base = static_cast<int64_t>(slot) * p.slot_stride_u4 + vec_off;
#ifdef ARMHC_PPOLL
            // H92 parallel poll (see the kWorldSize == 8 branch): same values, same lane-order sum.
            uint4 rq[3];
            #pragma unroll
            for (int lane_id = 0; lane_id < 3; ++lane_id) rq[lane_id] = ld_sys_u4(p.my_buf + recv_base + lane_id * p.lane_stride_u4);
#ifdef ARMHC_PPOLL2
            ppoll2_wait<3>(rq, p.my_buf + recv_base, p.lane_stride_u4, 0x7u, p.deadline_ns);
#else
            {
                PollDeadline dl;
                bool pend = true;
                while (pend) {
                    pend = false;
                    #pragma unroll
                    for (int lane_id = 0; lane_id < 3; ++lane_id) {
                        if (has_sentinel_u4(rq[lane_id])) {
                            rq[lane_id] = ld_sys_u4(p.my_buf + recv_base + lane_id * p.lane_stride_u4);
                            pend = true;
                        }
                    }
                    if (pend && dl.expired(p.deadline_ns)) __trap();
                }
            }
#endif
            #pragma unroll
            for (int lane_id = 0; lane_id < 3; ++lane_id) acc_u4_fp32(acc_x, rq[lane_id]);
#else
            #pragma unroll
            for (int lane_id = 0; lane_id < 3; ++lane_id) {
                const uint4* poll_ptr = p.my_buf + recv_base + lane_id * p.lane_stride_u4;
                uint4 rp = ld_sys_u4(poll_ptr);
                PollDeadline dl;
                while (has_sentinel_u4(rp)) {
                    if (dl.expired(p.deadline_ns)) __trap();
                    rp = ld_sys_u4(poll_ptr);
                }
                acc_u4_fp32(acc_x, rp);
            }
#endif
        }
        ARMHC_TS(3);
        if (!kRelay && p.comb_in_raw) {
            asm volatile("barrier.cta.sync 1, 64;" ::: "memory");
            #pragma unroll
            for (int i = 0; i < 16; ++i) comb[i] = smem_comb[i];
        }

        const uint4 xv = pack_fp32_to_u4(acc_x);
        __nv_bfloat16* r_out_row = p.residual_out + static_cast<int64_t>(t) * kDimK;
        if constexpr (kRelay) {
            smem_xv[lane] = xv;
            asm volatile("barrier.cta.arrive 2, 192;" ::: "memory");
        } else if constexpr (kSplitR) {
            // H106: hand x to the stream-1..3 warps (2, 3, 5), then stream 0 here. The sum of squares follows
            // after the block barrier (warp 0, from smem_r).
            smem_xv[lane] = xv;
            asm volatile("barrier.cta.arrive 2, 128;" ::: "memory");
            const uint4 out_u = armhc_rnew_stream(xv, rv, post[0], comb[0], comb[4], comb[8], comb[12]);
            *reinterpret_cast<uint4*>(r_out_row + h_off) = out_u;
            *reinterpret_cast<uint4*>(&smem_r[0][lane * 8]) = out_u;
            st_async_u4(recv_r0 + static_cast<uint32_t>(((cr * 4 + 0) * 32 + lane) * 16), out_u, mbar0_c0);
        } else {
        const __nv_bfloat162* xp  = reinterpret_cast<const __nv_bfloat162*>(&xv);
        const __nv_bfloat162* rp0 = reinterpret_cast<const __nv_bfloat162*>(&rv[0]);
        const __nv_bfloat162* rp1 = reinterpret_cast<const __nv_bfloat162*>(&rv[1]);
        const __nv_bfloat162* rp2 = reinterpret_cast<const __nv_bfloat162*>(&rv[2]);
        const __nv_bfloat162* rp3 = reinterpret_cast<const __nv_bfloat162*>(&rv[3]);

        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            uint4 out_u;
            __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&out_u);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float2 xx = __bfloat1622float2(xp[k]);
                const float2 r0 = __bfloat1622float2(rp0[k]);
                const float2 r1 = __bfloat1622float2(rp1[k]);
                const float2 r2 = __bfloat1622float2(rp2[k]);
                const float2 r3 = __bfloat1622float2(rp3[k]);

                float ax = __fmaf_rn(post[c], xx.x, __fmul_rn(comb[0 * 4 + c], r0.x));
                float ay = __fmaf_rn(post[c], xx.y, __fmul_rn(comb[0 * 4 + c], r0.y));
                ax = __fmaf_rn(comb[1 * 4 + c], r1.x, ax);
                ay = __fmaf_rn(comb[1 * 4 + c], r1.y, ay);
                ax = __fmaf_rn(comb[2 * 4 + c], r2.x, ax);
                ay = __fmaf_rn(comb[2 * 4 + c], r2.y, ay);
                ax = __fmaf_rn(comb[3 * 4 + c], r3.x, ax);
                ay = __fmaf_rn(comb[3 * 4 + c], r3.y, ay);

                op[k] = __floats2bfloat162_rn(ax, ay);
                const float2 rf = __bfloat1622float2(op[k]);
                sq_local = __fmaf_rn(rf.x, rf.x, sq_local);
                sq_local = __fmaf_rn(rf.y, rf.y, sq_local);
            }
            *reinterpret_cast<uint4*>(r_out_row + c * kHidden + h_off) = out_u;
            *reinterpret_cast<uint4*>(&smem_r[c][lane * 8]) = out_u;
            if constexpr (kTail == 1) {
                st_async_u4(recv_r0 + static_cast<uint32_t>(((cr * 4 + c) * 32 + lane) * 16), out_u, mbar0_c0);
            }
        }

        // KERNEL 1 reduced 32 lanes of which 16..31 held +0.0 (xor 16 is an exact no-op for
        // sums of squares), then xor 8,4,2,1: the same tree within each 16-lane half.
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            sq_local = __fadd_rn(sq_local, __shfl_xor_sync(0xffffffffu, sq_local, off));
        }
        // KERNEL 1: (sq_w0 + 0) + (0 + 0) == sq_w0.
        if ((lane & 15) == 0) smem_part[lane >> 4][24] = sq_local;
        if constexpr (kTail == 1) {
            if ((lane & 15) == 0) {
                st_async_f32(recv_p0 + static_cast<uint32_t>(((cr * kClSub + (lane >> 4)) * 32 + 24) * 4), sq_local,
                             mbar0_c0);
            }
        } else if constexpr (kTail == 2) {
            // lanes 0..15 push slice 0's sq to CTA lane, lanes 16..31 slice 1's to CTA lane - 16.
            const float sq_sub = __shfl_sync(0xffffffffu, sq_local, lane & 16);
            const uint32_t dst = static_cast<uint32_t>(lane & 15);
            st_async_f32(mapa_shared_cluster(smem_addr_u32(&smem_recv_p[(cr * kClSub + (lane >> 4)) * 32 + 24]), dst),
                         sq_sub, mapa_shared_cluster(mbar0, dst));
        }
        }  // !kSplitR (R_new streams + sum of squares)
        ARMHC_TS(4);
    } else if (kRelay ? (warp >= 2 && warp <= 5) : (kSplitR && (warp == 2 || warp == 3 || warp == 5))) {
        // The relay places streams 0..3 on warps 2..5. Its two producers and
        // four consumers join the same 192-thread named barrier exactly once.
        const int c = kRelay ? (warp - 2) : ((warp == 2) ? 1 : (warp == 3) ? 2 : 3);
        const int h_off = cr * kClSlice + lane * 8;
        const float post_c = __ldg(p.prev_post + static_cast<int64_t>(t) * 4 + c);
        float cm[4];
        if (!kRelay && !p.comb_in_raw) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) cm[i] = __ldg(p.prev_comb + static_cast<int64_t>(t) * 16 + i * 4 + c);
        }
        const __nv_bfloat16* r_in_row = p.residual + static_cast<int64_t>(t) * kDimK;
        uint4 rv[4];
        #pragma unroll
        for (int r = 0; r < 4; ++r) rv[r] = *reinterpret_cast<const uint4*>(r_in_row + r * kHidden + h_off);
        if constexpr (kRelay) {
            asm volatile("barrier.cta.sync 2, 192;" ::: "memory");
        } else {
            asm volatile("barrier.cta.sync 2, 128;" ::: "memory");
        }
        if (kRelay || p.comb_in_raw) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) cm[i] = smem_comb[i * 4 + c];
        }
        const uint4 xv = smem_xv[lane];
        const uint4 out_u = armhc_rnew_stream(xv, rv, post_c, cm[0], cm[1], cm[2], cm[3]);
        __nv_bfloat16* r_out_row = p.residual_out + static_cast<int64_t>(t) * kDimK;
        *reinterpret_cast<uint4*>(r_out_row + c * kHidden + h_off) = out_u;
        *reinterpret_cast<uint4*>(&smem_r[c][lane * 8]) = out_u;
        if constexpr (kTail == 1) {
            st_async_u4(recv_r0 + static_cast<uint32_t>(((cr * 4 + c) * 32 + lane) * 16), out_u, mbar0_c0);
        }
    }
    __syncthreads();
    ARMHC_TS(5);
    // H106 SPLITR: warp 0 replays its lanes' sum-of-squares chain (stream-major, element pairs, as the served
    // warp-0 loop) from smem_r; pushed after the dot partials.
    float sqz = 0.0f;
    if constexpr (kSplitR) {
        // Only warp 0 publishes the two ordered sums of squares.
        if (!kTp4Pipe || warp == 0) {
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                const uint4 u = *reinterpret_cast<const uint4*>(&smem_r[c][lane * 8]);
                const __nv_bfloat162* op = reinterpret_cast<const __nv_bfloat162*>(&u);
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const float2 rf = __bfloat1622float2(op[k]);
                    sqz = __fmaf_rn(rf.x, rf.x, sqz);
                    sqz = __fmaf_rn(rf.y, rf.y, sqz);
                }
            }
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) sqz = __fadd_rn(sqz, __shfl_xor_sync(0xffffffffu, sqz, off));
        }
    }

    // ---- Phase 1b: hc_fn dot, weights already in registers (KERNEL 1, kDotIters = 1).
    float acc[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll
    for (int st = 0; st < 4; ++st) {
        const uint2 ru = *reinterpret_cast<const uint2*>(&smem_r[st][sub * 128 + lane * 4]);
        const __nv_bfloat162* rp = reinterpret_cast<const __nv_bfloat162*>(&ru);
        const float2 f0 = __bfloat1622float2(rp[0]);
        const float2 f1 = __bfloat1622float2(rp[1]);
        #pragma unroll
        for (int c = 0; c < 6; ++c) {
            acc[c] = __fmaf_rn(w[st][c].x, f0.x,
                     __fmaf_rn(w[st][c].y, f0.y,
                     __fmaf_rn(w[st][c].z, f1.x,
                     __fmaf_rn(w[st][c].w, f1.y, acc[c]))));
        }
    }
    #pragma unroll
    for (int c = 0; c < 6; ++c) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            acc[c] = __fadd_rn(acc[c], __shfl_xor_sync(0xffffffffu, acc[c], off));
        }
    }
    if constexpr (kTail == 1) {
        // Lane c < 6 pushes channel wq + 4c of slice (cr, sub) to CTA 0 (all lanes hold the butterfly total).
        float pv = acc[0];
        #pragma unroll
        for (int c = 1; c < 6; ++c) pv = (lane == c) ? acc[c] : pv;
        if (lane < 6) {
            st_async_f32(recv_p0 + static_cast<uint32_t>(((cr * kClSub + sub) * 32 + wq + lane * 4) * 4), pv,
                         mbar0_c0);
        }
        if constexpr (kSplitR) {
            if (warp == 0 && (lane & 15) == 0) {
                st_async_f32(recv_p0 + static_cast<uint32_t>(((cr * kClSub + (lane >> 4)) * 32 + 24) * 4), sqz,
                             mbar0_c0);
            }
        }
    } else if constexpr (kTail == 2) {
        // 6 channels x 16 destinations = 96 pushes per warp, 3 per lane: lane -> (dst = lane & 15, c in half).
        const uint32_t dst = static_cast<uint32_t>(lane & 15);
        const uint32_t pbase = mapa_shared_cluster(smem_addr_u32(&smem_recv_p[(cr * kClSub + sub) * 32 + wq]), dst);
        const uint32_t mb = mapa_shared_cluster(mbar0, dst);
        #pragma unroll
        for (int q = 0; q < 3; ++q) {
            const int c = (lane >> 4) * 3 + q;
            const float v = (c == 0) ? acc[0] : (c == 1) ? acc[1] : (c == 2) ? acc[2]
                          : (c == 3) ? acc[3] : (c == 4) ? acc[4] : acc[5];
            st_async_f32(pbase + static_cast<uint32_t>(c * 4 * 4), v, mb);
        }
    }
    if constexpr (kTail == 2) {
        oneshot_cluster_spread_tail<kWorldSize, kSinkhornIters, kFastSinkhorn, kEarlyTrigger>(
            p, t, cr, tid, warp, lane, step, smem_r, smem_recv_p, smem_recv_sq, smem_mix, smem_pre, smem_nsq,
            mbar0, mbar1, nw);
        return;
    }
    if constexpr (kTail == 1) {
        ARMHC_TS(6);
        if (cr != 0) {
            // Phase B: stay resident until CTA 0 has received every push.
            cluster_arrive_release();
            cluster_wait_acquire();
            return;
        }
        {
            PollDeadline dl;
            while (!mbar_try_wait_cluster(mbar0, 0u)) {
                if (dl.expired(p.deadline_ns)) __trap();
            }
        }
        ARMHC_TS(7);
        cluster_arrive_relaxed();  // phase B: peers may exit (CTA 0 waits for it at its end)
        if constexpr (kEStep) {
            // H106 ESTEP: mbar0 complete => every CTA of the row read row_steps[t] before its pushes.
            if (tid == 224) st_relaxed_gpu_u32(p.row_steps + t, step_w7 + 1u);
        }
    } else {
    if (lane == 0) {
        #pragma unroll
        for (int c = 0; c < 6; ++c) smem_part[sub][wq + c * 4] = acc[c];
    }

    // ---- Cluster barrier #1: partials + R_new slices of all 16 CTAs visible cluster-wide.
    ARMHC_TS(6);
    cluster_arrive_release();
    cluster_wait_acquire();
    ARMHC_TS(7);
    if (cr != 0) {
        // Keep this CTA's shared memory alive until CTA 0 has read it (barrier #2).
        cluster_arrive_release();
        cluster_wait_acquire();
        return;
    }
    }

    // ---- Phase 2 (CTA 0 only): KERNEL 1's last-CTA tail, fed from DSMEM (kTail 1: from local pushes).
    const uint32_t part_addr = smem_addr_u32(&smem_part[0][0]);
    const uint32_t r_addr = smem_addr_u32(&smem_r[0][0]);
    uint4 r0[4], r1[4], r2[4], r3[4];
    if (warp == 0) {
        const int ch = (lane < kChannels) ? lane : 0;
        float v[32];
        #pragma unroll
        for (int sp = 0; sp < 32; ++sp) {
            if constexpr (kTail == 1) {
                v[sp] = smem_recv_p[sp * 32 + ch];
            } else {
                v[sp] = ld_dsmem_f32(mapa_shared_cluster(
                    part_addr + static_cast<uint32_t>(((sp & 1) * 32 + ch) * 4), static_cast<uint32_t>(sp >> 1)));
            }
        }
        float sum_v = 0.0f;
        #pragma unroll
        for (int sp = 0; sp < 32; ++sp) sum_v = __fadd_rn(sum_v, v[sp]);
        smem_mix[lane] = sum_v;
        __syncwarp();
        ARMHC_TS(8);
    }
    if constexpr (kT256) {
        #pragma unroll
        for (int jj = 0; jj < 2; ++jj) {
            const int vid = (tid & 127) + ((tid >> 7) * 2 + jj) * 128;
            const int rb = (vid >> 5) * 4 * 32 + (vid & 31);
            r0[jj] = smem_recv_r[rb + 0 * 32];
            r1[jj] = smem_recv_r[rb + 1 * 32];
            r2[jj] = smem_recv_r[rb + 2 * 32];
            r3[jj] = smem_recv_r[rb + 3 * 32];
        }
    } else if (tid < 128) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int vid = tid + j * 128;
            const uint32_t owner = static_cast<uint32_t>(vid >> 5);          // (vid * 8) / 256
            const uint32_t loc_b = static_cast<uint32_t>((vid & 31) * 16);    // byte offset in a stream row
            if constexpr (kTail == 1) {
                const int rb = static_cast<int>(owner) * 4 * 32 + (vid & 31);
                r0[j] = smem_recv_r[rb + 0 * 32];
                r1[j] = smem_recv_r[rb + 1 * 32];
                r2[j] = smem_recv_r[rb + 2 * 32];
                r3[j] = smem_recv_r[rb + 3 * 32];
            } else {
                const uint32_t base = mapa_shared_cluster(r_addr, owner);
                r0[j] = ld_dsmem_u4(base + 0 * kClSlice * 2 + loc_b);
                r1[j] = ld_dsmem_u4(base + 1 * kClSlice * 2 + loc_b);
                r2[j] = ld_dsmem_u4(base + 2 * kClSlice * 2 + loc_b);
                r3[j] = ld_dsmem_u4(base + 3 * kClSlice * 2 + loc_b);
            }
        }
    }
    if (warp == 0) {
        float pre;
        if (p.comb_out_raw) {
            float post_v, c_v;
            if constexpr (kHoist) {
                pre = mhc_head_16lane_h(lane & 15, smem_mix, hz_s0, hz_s1, hz_s2, hz_bk, hz_b4k, hz_bjk, p.rms_eps,
                                        p.hc_eps, p.hc_post_mult, post_v, c_v);
            } else {
                pre = mhc_head_16lane(lane & 15, smem_mix, p.hc_scale, p.hc_base, p.rms_eps, p.hc_eps,
                                      p.hc_post_mult, post_v, c_v);
            }
            if (lane < 16) {
                if (lane < 4) p.next_post[static_cast<int64_t>(t) * 4 + lane] = post_v;
                p.next_comb[static_cast<int64_t>(t) * 16 + lane] = c_v;
            }
        } else if constexpr (kFastSinkhorn) {
            pre = sinkhorn_4lane_core<kSinkhornIters>(
                lane & 3, smem_mix, p.hc_scale, p.hc_base, t, (lane < 4), p.next_post, p.next_comb,
                p.rms_eps, p.hc_eps, p.hc_post_mult);
        } else {
            pre = sinkhorn_16lane_core<kSinkhornIters>(
                lane & 15, smem_mix, p.hc_scale, p.hc_base, t, (lane < 16), p.next_post, p.next_comb,
                p.rms_eps, p.hc_eps, p.hc_post_mult);
        }
        if (lane < 4) smem_pre[lane] = pre;
        ARMHC_TS(9);
    }
    __syncthreads();
    ARMHC_TS(10);

    if constexpr (kT256) {
        // H106 T256: thread tl (< 128) holds vids j = 0, 1 of the served thread tl, thread tl + 128 its j = 2, 3.
        const float q0 = smem_pre[0], q1 = smem_pre[1], q2 = smem_pre[2], q3 = smem_pre[3];
        const int tl = tid & 127;
        const bool hi = tid >= 128;
        float vh[2][8];
        uint4 hb[2];
        float ssq = 0.0f;
        #pragma unroll
        for (int jj = 0; jj < 2; ++jj) {
            const __nv_bfloat162* b0 = reinterpret_cast<const __nv_bfloat162*>(&r0[jj]);
            const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(&r1[jj]);
            const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&r2[jj]);
            const __nv_bfloat162* b3 = reinterpret_cast<const __nv_bfloat162*>(&r3[jj]);
            __nv_bfloat162* hp = reinterpret_cast<__nv_bfloat162*>(&hb[jj]);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float2 f0 = __bfloat1622float2(b0[k]);
                const float2 f1 = __bfloat1622float2(b1[k]);
                const float2 f2 = __bfloat1622float2(b2[k]);
                const float2 f3 = __bfloat1622float2(b3[k]);
                float cx = __fmaf_rn(q3, f3.x, __fmaf_rn(q2, f2.x, __fmaf_rn(q1, f1.x, __fmul_rn(q0, f0.x))));
                float cy = __fmaf_rn(q3, f3.y, __fmaf_rn(q2, f2.y, __fmaf_rn(q1, f1.y, __fmul_rn(q0, f0.y))));
                const __nv_bfloat162 cb = __floats2bfloat162_rn(cx, cy);
                hp[k] = cb;
                const float2 crr = __bfloat1622float2(cb);
                vh[jj][2 * k]     = crr.x;
                vh[jj][2 * k + 1] = crr.y;
                ssq = __fmaf_rn(crr.x, crr.x, ssq);
                ssq = __fmaf_rn(crr.y, crr.y, ssq);
            }
        }
        if (hi) {
            smem_hi[tl * 2 + 0] = hb[0];
            smem_hi[tl * 2 + 1] = hb[1];
            asm volatile("barrier.cta.arrive 3, 256;" ::: "memory");
        } else {
            asm volatile("barrier.cta.sync 3, 256;" ::: "memory");
            #pragma unroll
            for (int jj = 0; jj < 2; ++jj) {
                const uint4 u = smem_hi[tl * 2 + jj];
                const __nv_bfloat162* hp = reinterpret_cast<const __nv_bfloat162*>(&u);
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const float2 crr = __bfloat1622float2(hp[k]);
                    ssq = __fmaf_rn(crr.x, crr.x, ssq);
                    ssq = __fmaf_rn(crr.y, crr.y, ssq);
                }
            }
        }
        ARMHC_TS(11);
        if (!hi) {
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) ssq = __fadd_rn(ssq, __shfl_xor_sync(0xffffffffu, ssq, off));
            if (lane == 0) smem_nsq[warp] = ssq;
        }
        __syncthreads();
        ARMHC_TS(12);
        {
            float total = __fadd_rn(__fadd_rn(smem_nsq[0], smem_nsq[1]), __fadd_rn(smem_nsq[2], smem_nsq[3]));
            float mean, inv_rms;
            asm("div.full.f32 %0, %1, %2;" : "=f"(mean) : "f"(total), "f"(4096.0f));
            asm("add.f32 %0, %1, %2;" : "=f"(mean) : "f"(mean), "f"(p.norm_eps));
            asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(inv_rms) : "f"(mean));
            __nv_bfloat16* y_row = p.x_normed + static_cast<int64_t>(t) * kHidden;
            #pragma unroll
            for (int jj = 0; jj < 2; ++jj) {
                const int vid = tl + ((tid >> 7) * 2 + jj) * 128;
                const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&nw[jj]);
                uint4 out_u;
                __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&out_u);
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const float2 wf = __bfloat1622float2(wp[k]);
                    op[k] = __floats2bfloat162_rn(
                        __fmul_rn(__fmul_rn(vh[jj][2 * k],     inv_rms), wf.x),
                        __fmul_rn(__fmul_rn(vh[jj][2 * k + 1], inv_rms), wf.y));
                }
                *reinterpret_cast<uint4*>(y_row + vid * 8) = out_u;
            }
        }
        ARMHC_TS(13);
    } else {
    const float p0 = smem_pre[0], p1 = smem_pre[1], p2 = smem_pre[2], p3 = smem_pre[3];
    float val[4][8];
    float sum_sq = 0.0f;
    if (tid < 128) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const __nv_bfloat162* b0 = reinterpret_cast<const __nv_bfloat162*>(&r0[j]);
            const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(&r1[j]);
            const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&r2[j]);
            const __nv_bfloat162* b3 = reinterpret_cast<const __nv_bfloat162*>(&r3[j]);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float2 f0 = __bfloat1622float2(b0[k]);
                const float2 f1 = __bfloat1622float2(b1[k]);
                const float2 f2 = __bfloat1622float2(b2[k]);
                const float2 f3 = __bfloat1622float2(b3[k]);
                float cx = __fmaf_rn(p3, f3.x, __fmaf_rn(p2, f2.x, __fmaf_rn(p1, f1.x, __fmul_rn(p0, f0.x))));
                float cy = __fmaf_rn(p3, f3.y, __fmaf_rn(p2, f2.y, __fmaf_rn(p1, f1.y, __fmul_rn(p0, f0.y))));
                const float2 crr = __bfloat1622float2(__floats2bfloat162_rn(cx, cy));
                val[j][2 * k]     = crr.x;
                val[j][2 * k + 1] = crr.y;
                sum_sq = __fmaf_rn(crr.x, crr.x, sum_sq);
                sum_sq = __fmaf_rn(crr.y, crr.y, sum_sq);
            }
        }
    }
    // All DSMEM values are consumed: release the other 15 CTAs (kTail 1 released them after its mbarrier).
    ARMHC_TS(11);
    if constexpr (kTail == 0) cluster_arrive_release();

    if (tid < 128) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            sum_sq = __fadd_rn(sum_sq, __shfl_xor_sync(0xffffffffu, sum_sq, off));
        }
        if (lane == 0) smem_nsq[warp] = sum_sq;
    }
    __syncthreads();
    ARMHC_TS(12);

    if (tid < 128) {
        float total = __fadd_rn(__fadd_rn(smem_nsq[0], smem_nsq[1]), __fadd_rn(smem_nsq[2], smem_nsq[3]));
        float mean, inv_rms;
        asm("div.full.f32 %0, %1, %2;" : "=f"(mean) : "f"(total), "f"(4096.0f));
        asm("add.f32 %0, %1, %2;" : "=f"(mean) : "f"(mean), "f"(p.norm_eps));
        asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(inv_rms) : "f"(mean));

        __nv_bfloat16* y_row = p.x_normed + static_cast<int64_t>(t) * kHidden;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int vid = tid + j * 128;
            const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&nw[j]);
            uint4 out_u;
            __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&out_u);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float2 wf = __bfloat1622float2(wp[k]);
                op[k] = __floats2bfloat162_rn(
                    __fmul_rn(__fmul_rn(val[j][2 * k],     inv_rms), wf.x),
                    __fmul_rn(__fmul_rn(val[j][2 * k + 1], inv_rms), wf.y));
            }
            *reinterpret_cast<uint4*>(y_row + vid * 8) = out_u;
        }
    }
    ARMHC_TS(13);

    }
    if constexpr (!kEStep) {
        __syncthreads();
        if (tid == 0) {
            // Every CTA of this row read row_steps[t] before cluster barrier #1.
            st_release_gpu_u32(p.row_steps + t, step + 1u);
        }
    }
    ARMHC_TS(14);
    ARMHC_PROF_FLUSH(true, step);
    if constexpr (!kEarlyTrigger) pdl_trigger();
    cluster_wait_acquire();
}

// kMinBlk = 2 (H41 LOWREG, flags bit4): __launch_bounds__(256, 2) caps the kernel at 128 regs/thread so a
// co-resident persistent layer CTA fits beside a boundary CTA (H33 fix 2). Same code, same numerics.
template <int kWorldSize, int kDeferredMode, bool kFastSinkhorn, bool kEarlyTrigger, int kTail = 0, int kMinBlk = 1,
          bool kXFirst = false, int kOpt = 0>
inline cudaError_t set_cluster_attr() {
    return cudaFuncSetAttribute(
        oneshot_ar_mhc_cluster_kernel<kWorldSize, 20, kDeferredMode, kFastSinkhorn, kEarlyTrigger, kTail, kMinBlk, kXFirst, kOpt>,
        cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
}

template <int kWorldSize, int kDeferredMode, bool kFastSinkhorn, bool kEarlyTrigger, int kTail = 0, int kMinBlk = 1,
          bool kXFirst = false, int kOpt = 0>
inline cudaError_t launch_cluster_impl(const OneshotArMhcParams& p, cudaStream_t stream) {
    auto kern = oneshot_ar_mhc_cluster_kernel<kWorldSize, 20, kDeferredMode, kFastSinkhorn, kEarlyTrigger, kTail, kMinBlk, kXFirst, kOpt>;
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3(kClCtas, p.M, 1);
    cfg.blockDim = dim3(kClThreads, 1, 1);
    cfg.dynamicSmemBytes = 0;
    cfg.stream = stream;
    cudaLaunchAttribute attr[2];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    attr[1].id = cudaLaunchAttributeClusterDimension;
    attr[1].val.clusterDim.x = kClCtas;
    attr[1].val.clusterDim.y = 1;
    attr[1].val.clusterDim.z = 1;
    cfg.attrs = attr;
    cfg.numAttrs = 2;
    return cudaLaunchKernelEx(&cfg, kern, p);
}


// ============================================================================
// H48 WS: warp-specialized KERNEL 3 PUSH tail at <= 128 regs/thread (__launch_bounds__(256, 2)), no spill.
//
// H41's kTail 1 kernel holds all of its hc_fn weights (6 ch x 4 streams x float4 = 96 regs/thread) in
// registers from the prologue to the dot, so they are live across warp 0's AR + combine (214-238 regs); a
// plain 128-reg cap spills 256-304 B. Here the CFG is split per warp role so the live ranges are disjoint:
//   * warp 0 (AR warp) never holds hc_fn in registers: it cp.async-stages its own 24 float4 (12 KB, lane-
//     private layout [st*6+c][lane]) into shared memory in the prologue and reads them back in the dot;
//   * warps 1..7 load their hc_fn into registers in the prologue as before; their branch has no AR state;
//   * CTA 0's norm weight (8 KB) is cp.async-staged into shared memory (tid < 128, lane-private) instead of
//     being held in 16 registers through the whole kernel;
//   * pdl wait / cluster wait / the pre-dot block barrier (named barrier 3, 256 threads) are issued inside
//     each role branch (warp-uniform), so no hc_fn register is live on the AR path.
// Every FP32 value, BF16 rounding point and summation order is kTail 1's (same per-lane FMA chain in the
// dot, same butterflies, same CTA-0 tail): bit-identical to PUSH_TAIL=1 by construction.
// kProbe (bench-only floor probes, wrong outputs): 1 = AR + R_new + all pushes + CTA-0 mbarrier, no hc_fn
// dot math and no CTA-0 tail math; 2 = launch + PDL + one cluster barrier (no ring traffic, no row_steps).
// ============================================================================
__device__ __forceinline__ void cp_async_16(void* smem_dst, const void* gsrc) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(smem_addr_u32(smem_dst)), "l"(gsrc) : "memory");
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
__device__ __forceinline__ void cp_async_wait_all() { asm volatile("cp.async.wait_all;" ::: "memory"); }
__device__ __forceinline__ void named_bar_sync_256(int id) {
    asm volatile("bar.sync %0, 256;" ::"r"(id) : "memory");
}

template <int kWorldSize, int kSinkhornIters, int kDeferredMode, int kProbe = 0, int kTrig = 0>
__global__ __launch_bounds__(kClThreads, 2) void oneshot_ar_mhc_cluster_ws_kernel(
    const __grid_constant__ OneshotArMhcParams p) {
    static_assert(kWorldSize == 2 || kWorldSize == 4);
    constexpr int kTail = 1;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int cr = blockIdx.x;
    const int t = blockIdx.y;
    const int sub = warp >> 2;
    const int wq = warp & 3;
    const int h_base_w = (cr * kClSub + sub) * 128;

    __shared__ __align__(128) __nv_bfloat16 smem_r[4][kClSlice];
    __shared__ float smem_part[kClSub][32];
    __shared__ float smem_mix[32];
    __shared__ float smem_pre[4];
    __shared__ float smem_nsq[4];
    __shared__ float smem_comb[16];
    constexpr int kRecvR = kClCtas * 4 * 32;
    constexpr int kRecvP = kClCtas * kClSub * 32;
    __shared__ __align__(16) uint4 smem_recv_r[kRecvR];
    __shared__ __align__(16) float smem_recv_p[kRecvP];
    __shared__ __align__(16) uint4 smem_w0[24][32];   // warp 0's hc_fn, [st * 6 + c][lane]
    __shared__ __align__(16) uint4 smem_nw[4 * 128];  // CTA 0's norm weight, [j * 128 + tid]
    __shared__ __align__(8) unsigned long long smem_mbar[1];
    ARMHC_PROF_DECL(t == 0 && cr == 0 && tid == 0);
    ARMHC_TS(0);
    constexpr uint32_t kTxPart = static_cast<uint32_t>(kClCtas * (kClSub * kChannels) * 4);
    constexpr uint32_t kTx0 = static_cast<uint32_t>(kClCtas * 4 * 32 * 16) + kTxPart;
    const uint32_t mbar0 = smem_addr_u32(&smem_mbar[0]);

    if constexpr (kProbe == 2) {
        pdl_wait();
        pdl_trigger();
        cluster_arrive_release();
        cluster_wait_acquire();
        return;
    }

    if (tid == 0 && cr == 0) {
        mbar_init_cta(mbar0, 1);
        fence_mbar_init_cluster();
        mbar_arrive_expect_tx(mbar0, kTx0);
    }
    __syncwarp();
    cluster_arrive_release();   // phase A (waited after the PDL wait)
    // CTA 0's norm weight -> smem (each thread later reads only the 4 uint4 it copied).
    if (cr == 0 && tid < 128) {
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            cp_async_16(&smem_nw[tid + j * 128], reinterpret_cast<const uint4*>(p.norm_weight) + tid + j * 128);
    }

    uint32_t step = 0;
    float acc[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    if (warp == 0) {
        // ---- AR warp: hc_fn (sub 0, wq 0) staged in smem, lane-private.
        #pragma unroll
        for (int st = 0; st < 4; ++st) {
            #pragma unroll
            for (int c = 0; c < 6; ++c)
                cp_async_16(&smem_w0[st * 6 + c][lane],
                            p.hc_fn + static_cast<int64_t>(c * 4) * kDimK + st * kHidden + h_base_w + lane * 4);
        }
        cp_async_commit();
        pdl_wait();
        ARMHC_TS(1);
        if constexpr (kTrig == 0) pdl_trigger();
        cluster_wait_acquire();
        const uint32_t recv_r0 = mapa_shared_cluster(smem_addr_u32(&smem_recv_r[0]), 0u);
        const uint32_t recv_p0 = mapa_shared_cluster(smem_addr_u32(&smem_recv_p[0]), 0u);
        const uint32_t mbar0_c0 = mapa_shared_cluster(mbar0, 0u);
        step = ld_acquire_gpu_u32(p.row_steps + t);
        const uint32_t slot = step & 3u;
        const uint32_t clear_slot = (step + 2u) & 3u;
        {
        float sq_local = 0.0f;
        const int h_off = cr * kClSlice + lane * 8;
        const int64_t vec_off = static_cast<int64_t>(t) * kRowVecs + (h_off >> 3);

        uint4 local_u4;
        if constexpr (kDeferredMode == 2) {
            float4* fp32_ptr = reinterpret_cast<float4*>(p.moe_fp32 + static_cast<int64_t>(t) * kHidden + h_off);
            float4 f0 = ld_global_cg_f4(fp32_ptr + 0);
            float4 f1 = ld_global_cg_f4(fp32_ptr + 1);
            const float4 z4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            fp32_ptr[0] = z4;
            fp32_ptr[1] = z4;
            float local_acc[8] = {f0.x, f0.y, f0.z, f0.w, f1.x, f1.y, f1.z, f1.w};
            if (p.moe_shared != nullptr) {
                const uint4 sh_u4 = reinterpret_cast<const uint4*>(p.moe_shared)[vec_off];
                const __nv_bfloat162* s2 = reinterpret_cast<const __nv_bfloat162*>(&sh_u4);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    float2 sf = __bfloat1622float2(s2[i]);
                    local_acc[2 * i + 0] = add_f32(local_acc[2 * i + 0], sf.x);
                    local_acc[2 * i + 1] = add_f32(local_acc[2 * i + 1], sf.y);
                }
            }
            local_u4 = pack_fp32_to_u4(local_acc);
        } else if constexpr (kDeferredMode == 1) {
            float local_acc[8];
            if (p.moe_shared != nullptr) {
                const uint4 sh_u4 = reinterpret_cast<const uint4*>(p.moe_shared)[vec_off];
                const __nv_bfloat162* s2 = reinterpret_cast<const __nv_bfloat162*>(&sh_u4);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    float2 f = __bfloat1622float2(s2[i]);
                    local_acc[2 * i + 0] = f.x;
                    local_acc[2 * i + 1] = f.y;
                }
            } else {
                #pragma unroll
                for (int i = 0; i < 8; ++i) local_acc[i] = 0.0f;
            }
            const int row_w = t * p.moe_weights_row_stride;
            const int row_p = t * p.moe_perm_row_stride;
            const int h_vec = h_off >> 3;
            if (p.moe_top_k == 8) {
                int pidx[8];
                float ew[8];
                #pragma unroll
                for (int e = 0; e < 8; ++e) {
                    pidx[e] = __ldg(p.moe_perm_idx + row_p + e);
                    ew[e] = p.moe_weights_fp32
                        ? __ldg(reinterpret_cast<const float*>(p.moe_weights) + row_w + e)
                        : __bfloat162float(__ldg(reinterpret_cast<const __nv_bfloat16*>(p.moe_weights) + row_w + e));
                }
                uint4 r_u4[8];
                #pragma unroll
                for (int e = 0; e < 8; ++e) {
                    if (pidx[e] >= 0) {
                        const int64_t r_vec_off = static_cast<int64_t>(pidx[e]) * kRowVecs + h_vec;
                        r_u4[e] = reinterpret_cast<const uint4*>(p.moe_routed)[r_vec_off];
                    }
                }
                #pragma unroll
                for (int e = 0; e < 8; ++e) {
                    if (pidx[e] < 0) continue;
                    const float wt = ew[e];
                    const __nv_bfloat162* r2 = reinterpret_cast<const __nv_bfloat162*>(&r_u4[e]);
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        float2 f = __bfloat1622float2(r2[i]);
                        local_acc[2 * i + 0] = __fmaf_rn(f.x, wt, local_acc[2 * i + 0]);
                        local_acc[2 * i + 1] = __fmaf_rn(f.y, wt, local_acc[2 * i + 1]);
                    }
                }
            } else {
                for (int e = 0; e < p.moe_top_k; ++e) {
                    const int perm_idx = __ldg(p.moe_perm_idx + row_p + e);
                    if (perm_idx < 0) continue;
                    const float wt = p.moe_weights_fp32
                        ? __ldg(reinterpret_cast<const float*>(p.moe_weights) + row_w + e)
                        : __bfloat162float(__ldg(reinterpret_cast<const __nv_bfloat16*>(p.moe_weights) + row_w + e));
                    const int64_t r_vec_off = static_cast<int64_t>(perm_idx) * kRowVecs + h_vec;
                    const uint4 r_u4 = reinterpret_cast<const uint4*>(p.moe_routed)[r_vec_off];
                    const __nv_bfloat162* r2 = reinterpret_cast<const __nv_bfloat162*>(&r_u4);
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        float2 f = __bfloat1622float2(r2[i]);
                        local_acc[2 * i + 0] = __fmaf_rn(f.x, wt, local_acc[2 * i + 0]);
                        local_acc[2 * i + 1] = __fmaf_rn(f.y, wt, local_acc[2 * i + 1]);
                    }
                }
            }
            local_u4 = pack_fp32_to_u4(local_acc);
        } else {
            local_u4 = reinterpret_cast<const uint4*>(p.x_local)[vec_off];
        }
        const uint4 send_u4 = canon_u4(local_u4);

        if constexpr (kWorldSize == 2) {
            st_sys_u4(p.peer_buf[0] + static_cast<int64_t>(slot) * p.slot_stride_u4 + vec_off, send_u4);
        } else {
            const int64_t base_off = static_cast<int64_t>(slot) * p.slot_stride_u4 + vec_off;
            st_sys_u4(p.peer_buf[0] + base_off + 0 * p.lane_stride_u4, send_u4);
            st_sys_u4(p.peer_buf[1] + base_off + 1 * p.lane_stride_u4, send_u4);
            st_sys_u4(p.peer_buf[2] + base_off + 2 * p.lane_stride_u4, send_u4);
        }

        const uint4 sent_u4 = make_uint4(kSentU32, kSentU32, kSentU32, kSentU32);
        if constexpr (kWorldSize == 2) {
            st_sys_u4(p.my_buf + static_cast<int64_t>(clear_slot) * p.slot_stride_u4 + vec_off, sent_u4);
        } else {
            const int64_t clr_base = static_cast<int64_t>(clear_slot) * p.slot_stride_u4 + vec_off;
            st_sys_u4(p.my_buf + clr_base + 0 * p.lane_stride_u4, sent_u4);
            st_sys_u4(p.my_buf + clr_base + 1 * p.lane_stride_u4, sent_u4);
            st_sys_u4(p.my_buf + clr_base + 2 * p.lane_stride_u4, sent_u4);
        }
        ARMHC_TS(2);

        float post[4], comb[16];
        #pragma unroll
        for (int i = 0; i < 4; ++i) post[i] = __ldg(p.prev_post + static_cast<int64_t>(t) * 4 + i);
        if (!p.comb_in_raw) {
            #pragma unroll
            for (int i = 0; i < 16; ++i) comb[i] = __ldg(p.prev_comb + static_cast<int64_t>(t) * 16 + i);
        }

        const __nv_bfloat16* r_in_row = p.residual + static_cast<int64_t>(t) * kDimK;
        uint4 rv[4];
        #pragma unroll
        for (int r = 0; r < 4; ++r) rv[r] = *reinterpret_cast<const uint4*>(r_in_row + r * kHidden + h_off);

        float acc_x[8];
        const __nv_bfloat162* lb2 = reinterpret_cast<const __nv_bfloat162*>(&local_u4);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 f = __bfloat1622float2(lb2[i]);
            acc_x[2 * i + 0] = f.x;
            acc_x[2 * i + 1] = f.y;
        }

        if constexpr (kWorldSize == 2) {
            const uint4* poll_ptr = p.my_buf + static_cast<int64_t>(slot) * p.slot_stride_u4 + vec_off;
            uint4 r0 = ld_sys_u4(poll_ptr);
            PollDeadline dl;
            while (has_sentinel_u4(r0)) {
                if (dl.expired(p.deadline_ns)) __trap();
                r0 = ld_sys_u4(poll_ptr);
            }
            acc_u4_fp32(acc_x, r0);
        } else {
            const int64_t recv_base = static_cast<int64_t>(slot) * p.slot_stride_u4 + vec_off;
            #pragma unroll
            for (int lane_id = 0; lane_id < 3; ++lane_id) {
                const uint4* poll_ptr = p.my_buf + recv_base + lane_id * p.lane_stride_u4;
                uint4 rp = ld_sys_u4(poll_ptr);
                PollDeadline dl;
                while (has_sentinel_u4(rp)) {
                    if (dl.expired(p.deadline_ns)) __trap();
                    rp = ld_sys_u4(poll_ptr);
                }
                acc_u4_fp32(acc_x, rp);
            }
        }
        ARMHC_TS(3);
        if (p.comb_in_raw) {
            asm volatile("bar.sync 1, 64;" ::: "memory");
            #pragma unroll
            for (int i = 0; i < 16; ++i) comb[i] = smem_comb[i];
        }

        const uint4 xv = pack_fp32_to_u4(acc_x);
        const __nv_bfloat162* xp  = reinterpret_cast<const __nv_bfloat162*>(&xv);
        const __nv_bfloat162* rp0 = reinterpret_cast<const __nv_bfloat162*>(&rv[0]);
        const __nv_bfloat162* rp1 = reinterpret_cast<const __nv_bfloat162*>(&rv[1]);
        const __nv_bfloat162* rp2 = reinterpret_cast<const __nv_bfloat162*>(&rv[2]);
        const __nv_bfloat162* rp3 = reinterpret_cast<const __nv_bfloat162*>(&rv[3]);

        __nv_bfloat16* r_out_row = p.residual_out + static_cast<int64_t>(t) * kDimK;
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            uint4 out_u;
            __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&out_u);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float2 xx = __bfloat1622float2(xp[k]);
                const float2 r0 = __bfloat1622float2(rp0[k]);
                const float2 r1 = __bfloat1622float2(rp1[k]);
                const float2 r2 = __bfloat1622float2(rp2[k]);
                const float2 r3 = __bfloat1622float2(rp3[k]);

                float ax = __fmaf_rn(post[c], xx.x, __fmul_rn(comb[0 * 4 + c], r0.x));
                float ay = __fmaf_rn(post[c], xx.y, __fmul_rn(comb[0 * 4 + c], r0.y));
                ax = __fmaf_rn(comb[1 * 4 + c], r1.x, ax);
                ay = __fmaf_rn(comb[1 * 4 + c], r1.y, ay);
                ax = __fmaf_rn(comb[2 * 4 + c], r2.x, ax);
                ay = __fmaf_rn(comb[2 * 4 + c], r2.y, ay);
                ax = __fmaf_rn(comb[3 * 4 + c], r3.x, ax);
                ay = __fmaf_rn(comb[3 * 4 + c], r3.y, ay);

                op[k] = __floats2bfloat162_rn(ax, ay);
                const float2 rf = __bfloat1622float2(op[k]);
                sq_local = __fmaf_rn(rf.x, rf.x, sq_local);
                sq_local = __fmaf_rn(rf.y, rf.y, sq_local);
            }
            *reinterpret_cast<uint4*>(r_out_row + c * kHidden + h_off) = out_u;
            *reinterpret_cast<uint4*>(&smem_r[c][lane * 8]) = out_u;
            if constexpr (kTail == 1) {
                st_async_u4(recv_r0 + static_cast<uint32_t>(((cr * 4 + c) * 32 + lane) * 16), out_u, mbar0_c0);
            }
        }

        // KERNEL 1 reduced 32 lanes of which 16..31 held +0.0 (xor 16 is an exact no-op for
        // sums of squares), then xor 8,4,2,1: the same tree within each 16-lane half.
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            sq_local = __fadd_rn(sq_local, __shfl_xor_sync(0xffffffffu, sq_local, off));
        }
        // KERNEL 1: (sq_w0 + 0) + (0 + 0) == sq_w0.
        if ((lane & 15) == 0) smem_part[lane >> 4][24] = sq_local;
        if constexpr (kTail == 1) {
            if ((lane & 15) == 0) {
                st_async_f32(recv_p0 + static_cast<uint32_t>(((cr * kClSub + (lane >> 4)) * 32 + 24) * 4), sq_local,
                             mbar0_c0);
            }
        } else if constexpr (kTail == 2) {
            // lanes 0..15 push slice 0's sq to CTA lane, lanes 16..31 slice 1's to CTA lane - 16.
            const float sq_sub = __shfl_sync(0xffffffffu, sq_local, lane & 16);
            const uint32_t dst = static_cast<uint32_t>(lane & 15);
            st_async_f32(mapa_shared_cluster(smem_addr_u32(&smem_recv_p[(cr * kClSub + (lane >> 4)) * 32 + 24]), dst),
                         sq_sub, mapa_shared_cluster(mbar0, dst));
        }
        }
        ARMHC_TS(4);
        named_bar_sync_256(3);
        if constexpr (kTrig == 1) pdl_trigger();  // H48 late trigger: dependents launch after the AR
        ARMHC_TS(5);
        cp_async_wait_all();
        if constexpr (kProbe == 0) {
            #pragma unroll
            for (int st = 0; st < 4; ++st) {
                const uint2 ru = *reinterpret_cast<const uint2*>(&smem_r[st][lane * 4]);
                const __nv_bfloat162* rp = reinterpret_cast<const __nv_bfloat162*>(&ru);
                const float2 f0 = __bfloat1622float2(rp[0]);
                const float2 f1 = __bfloat1622float2(rp[1]);
                #pragma unroll
                for (int c = 0; c < 6; ++c) {
                    const uint4 wu = smem_w0[st * 6 + c][lane];
                    const float4 wv = make_float4(__uint_as_float(wu.x), __uint_as_float(wu.y),
                                                  __uint_as_float(wu.z), __uint_as_float(wu.w));
                    acc[c] = __fmaf_rn(wv.x, f0.x,
                             __fmaf_rn(wv.y, f0.y,
                             __fmaf_rn(wv.z, f1.x,
                             __fmaf_rn(wv.w, f1.y, acc[c]))));
                }
            }
        }
    } else {
        // ---- warps 1..7: hc_fn in registers (prologue, before the PDL wait), no AR state.
        float4 w[4][6];
        if constexpr (kProbe == 0) {
            #pragma unroll
            for (int st = 0; st < 4; ++st) {
                #pragma unroll
                for (int c = 0; c < 6; ++c)
                    w[st][c] = ld_global_nc_f4(p.hc_fn + static_cast<int64_t>(wq + c * 4) * kDimK + st * kHidden +
                                               h_base_w + lane * 4);
            }
        }
        pdl_wait();
        if constexpr (kTrig == 0) pdl_trigger();
        cluster_wait_acquire();
        if (p.comb_in_raw && warp == 1) {
            const float craw = p.prev_comb[static_cast<int64_t>(t) * 16 + (lane & 15)];
            const float cfin = sinkhorn_tail_16lane<kSinkhornIters>(craw, p.hc_eps);
            if (lane < 16) smem_comb[lane] = cfin;
            asm volatile("bar.arrive 1, 64;" ::: "memory");
        }
        named_bar_sync_256(3);
        if constexpr (kTrig == 1) pdl_trigger();
        if constexpr (kProbe == 0) {
            #pragma unroll
            for (int st = 0; st < 4; ++st) {
                const uint2 ru = *reinterpret_cast<const uint2*>(&smem_r[st][sub * 128 + lane * 4]);
                const __nv_bfloat162* rp = reinterpret_cast<const __nv_bfloat162*>(&ru);
                const float2 f0 = __bfloat1622float2(rp[0]);
                const float2 f1 = __bfloat1622float2(rp[1]);
                #pragma unroll
                for (int c = 0; c < 6; ++c) {
                    acc[c] = __fmaf_rn(w[st][c].x, f0.x,
                             __fmaf_rn(w[st][c].y, f0.y,
                             __fmaf_rn(w[st][c].z, f1.x,
                             __fmaf_rn(w[st][c].w, f1.y, acc[c]))));
                }
            }
        }
    }
    if constexpr (kProbe == 0) {
        #pragma unroll
        for (int c = 0; c < 6; ++c) {
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) acc[c] = __fadd_rn(acc[c], __shfl_xor_sync(0xffffffffu, acc[c], off));
        }
    }
    {
        // Lane c < 6 pushes channel wq + 4c of slice (cr, sub) to CTA 0 (same as kTail 1).
        const uint32_t recv_p0 = mapa_shared_cluster(smem_addr_u32(&smem_recv_p[0]), 0u);
        const uint32_t mbar0_c0 = mapa_shared_cluster(mbar0, 0u);
        float pv = acc[0];
        #pragma unroll
        for (int c = 1; c < 6; ++c) pv = (lane == c) ? acc[c] : pv;
        if (lane < 6) {
            st_async_f32(recv_p0 + static_cast<uint32_t>(((cr * kClSub + sub) * 32 + wq + lane * 4) * 4), pv,
                         mbar0_c0);
        }
    }
    ARMHC_TS(6);
    if (cr != 0) {
        cluster_arrive_release();
        cluster_wait_acquire();
        return;
    }
    {
        PollDeadline dl;
        while (!mbar_try_wait_cluster(mbar0, 0u)) {
            if (dl.expired(p.deadline_ns)) __trap();
        }
    }
    ARMHC_TS(7);
    cluster_arrive_relaxed();
    if constexpr (kProbe == 1) {
        __syncthreads();
        if (tid == 0) st_release_gpu_u32(p.row_steps + t, step + 1u);
        cluster_wait_acquire();
        return;
    }

    // ---- CTA 0 tail (kTail 1's, from local pushes).
    uint4 r0[4], r1[4], r2[4], r3[4];
    if (warp == 0) {
        const int ch = (lane < kChannels) ? lane : 0;
        float v[32];
        #pragma unroll
        for (int sp = 0; sp < 32; ++sp) v[sp] = smem_recv_p[sp * 32 + ch];
        float sum_v = 0.0f;
        #pragma unroll
        for (int sp = 0; sp < 32; ++sp) sum_v = __fadd_rn(sum_v, v[sp]);
        smem_mix[lane] = sum_v;
        __syncwarp();
        ARMHC_TS(8);
    }
    if (tid < 128) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int vid = tid + j * 128;
            const int rb = (vid >> 5) * 4 * 32 + (vid & 31);
            r0[j] = smem_recv_r[rb + 0 * 32];
            r1[j] = smem_recv_r[rb + 1 * 32];
            r2[j] = smem_recv_r[rb + 2 * 32];
            r3[j] = smem_recv_r[rb + 3 * 32];
        }
    }
    if (warp == 0) {
        float pre;
        if (p.comb_out_raw) {
            float post_v, c_v;
            pre = mhc_head_16lane(lane & 15, smem_mix, p.hc_scale, p.hc_base, p.rms_eps, p.hc_eps,
                                  p.hc_post_mult, post_v, c_v);
            if (lane < 16) {
                if (lane < 4) p.next_post[static_cast<int64_t>(t) * 4 + lane] = post_v;
                p.next_comb[static_cast<int64_t>(t) * 16 + lane] = c_v;
            }
        } else {
            pre = sinkhorn_16lane_core<kSinkhornIters>(
                lane & 15, smem_mix, p.hc_scale, p.hc_base, t, (lane < 16), p.next_post, p.next_comb,
                p.rms_eps, p.hc_eps, p.hc_post_mult);
        }
        if (lane < 4) smem_pre[lane] = pre;
        ARMHC_TS(9);
    }
    __syncthreads();
    ARMHC_TS(10);

    const float p0 = smem_pre[0], p1 = smem_pre[1], p2 = smem_pre[2], p3 = smem_pre[3];
    float val[4][8];
    float sum_sq = 0.0f;
    if (tid < 128) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const __nv_bfloat162* b0 = reinterpret_cast<const __nv_bfloat162*>(&r0[j]);
            const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(&r1[j]);
            const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&r2[j]);
            const __nv_bfloat162* b3 = reinterpret_cast<const __nv_bfloat162*>(&r3[j]);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float2 f0 = __bfloat1622float2(b0[k]);
                const float2 f1 = __bfloat1622float2(b1[k]);
                const float2 f2 = __bfloat1622float2(b2[k]);
                const float2 f3 = __bfloat1622float2(b3[k]);
                float cx = __fmaf_rn(p3, f3.x, __fmaf_rn(p2, f2.x, __fmaf_rn(p1, f1.x, __fmul_rn(p0, f0.x))));
                float cy = __fmaf_rn(p3, f3.y, __fmaf_rn(p2, f2.y, __fmaf_rn(p1, f1.y, __fmul_rn(p0, f0.y))));
                const float2 crr = __bfloat1622float2(__floats2bfloat162_rn(cx, cy));
                val[j][2 * k]     = crr.x;
                val[j][2 * k + 1] = crr.y;
                sum_sq = __fmaf_rn(crr.x, crr.x, sum_sq);
                sum_sq = __fmaf_rn(crr.y, crr.y, sum_sq);
            }
        }
    }
    ARMHC_TS(11);
    if (tid < 128) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) sum_sq = __fadd_rn(sum_sq, __shfl_xor_sync(0xffffffffu, sum_sq, off));
        if (lane == 0) smem_nsq[warp] = sum_sq;
    }
    __syncthreads();
    ARMHC_TS(12);

    if (tid < 128) {
        cp_async_wait_all();
        float total = __fadd_rn(__fadd_rn(smem_nsq[0], smem_nsq[1]), __fadd_rn(smem_nsq[2], smem_nsq[3]));
        float mean, inv_rms;
        asm("div.full.f32 %0, %1, %2;" : "=f"(mean) : "f"(total), "f"(4096.0f));
        asm("add.f32 %0, %1, %2;" : "=f"(mean) : "f"(mean), "f"(p.norm_eps));
        asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(inv_rms) : "f"(mean));

        __nv_bfloat16* y_row = p.x_normed + static_cast<int64_t>(t) * kHidden;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int vid = tid + j * 128;
            const uint4 nwj = smem_nw[vid];
            const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&nwj);
            uint4 out_u;
            __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&out_u);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float2 wf = __bfloat1622float2(wp[k]);
                op[k] = __floats2bfloat162_rn(
                    __fmul_rn(__fmul_rn(val[j][2 * k],     inv_rms), wf.x),
                    __fmul_rn(__fmul_rn(val[j][2 * k + 1], inv_rms), wf.y));
            }
            *reinterpret_cast<uint4*>(y_row + vid * 8) = out_u;
        }
    }
    ARMHC_TS(13);

    __syncthreads();
    if (tid == 0) st_release_gpu_u32(p.row_steps + t, step + 1u);
    ARMHC_TS(14);
    ARMHC_PROF_FLUSH(true, step);
    cluster_wait_acquire();
}

// H48 bench knob: dynamic smem pad (bytes) on every WS launch (0 = none); a pad that fills the SM blocks every
// co-resident neighbour (control arm: WS code without co-residency).
inline int& ws_pad_bytes() { static int v = 0; return v; }

template <int kWorldSize, int kDeferredMode, int kProbe = 0, int kTrig = 0>
inline cudaError_t set_cluster_ws_attr() {
    cudaError_t e = cudaFuncSetAttribute(oneshot_ar_mhc_cluster_ws_kernel<kWorldSize, 20, kDeferredMode, kProbe, kTrig>,
                                         cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
    if (e != cudaSuccess) return e;
    return cudaFuncSetAttribute(oneshot_ar_mhc_cluster_ws_kernel<kWorldSize, 20, kDeferredMode, kProbe, kTrig>,
                                cudaFuncAttributeMaxDynamicSharedMemorySize, ws_pad_bytes());
}

template <int kWorldSize, int kDeferredMode, int kProbe = 0, int kTrig = 0>
inline cudaError_t launch_cluster_ws_impl(const OneshotArMhcParams& p, cudaStream_t stream) {
    auto kern = oneshot_ar_mhc_cluster_ws_kernel<kWorldSize, 20, kDeferredMode, kProbe, kTrig>;
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3(kClCtas, p.M, 1);
    cfg.blockDim = dim3(kClThreads, 1, 1);
    cfg.dynamicSmemBytes = static_cast<size_t>(ws_pad_bytes());
    cfg.stream = stream;
    cudaLaunchAttribute attr[2];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    attr[1].id = cudaLaunchAttributeClusterDimension;
    attr[1].val.clusterDim.x = kClCtas;
    attr[1].val.clusterDim.y = 1;
    attr[1].val.clusterDim.z = 1;
    cfg.attrs = attr;
    cfg.numAttrs = 2;
    return cudaLaunchKernelEx(&cfg, kern, p);
}


// H106: PUSH + XFIRST + early-PDL kernel with post-exchange options opt = (flags >> 10) & 15 (see the kernel).
template <int W, int D>
inline cudaError_t launch_cluster_h106(int opt, const OneshotArMhcParams& p, cudaStream_t stream) {
    if constexpr (W == 2) { (void)opt; (void)p; (void)stream; return cudaErrorInvalidValue; } else
    switch (opt) {
#ifdef ARMHC_H106_ALL
        case 1: return launch_cluster_impl<W, D, false, true, 1, 1, true, 1>(p, stream);
#endif
#ifdef ARMHC_H106_ALL
        case 2: return launch_cluster_impl<W, D, false, true, 1, 1, true, 2>(p, stream);
#endif
#ifdef ARMHC_H106_ALL
        case 3: return launch_cluster_impl<W, D, false, true, 1, 1, true, 3>(p, stream);
#endif
#ifdef ARMHC_H106_ALL
        case 4: return launch_cluster_impl<W, D, false, true, 1, 1, true, 4>(p, stream);
#endif
#ifdef ARMHC_H106_ALL
        case 5: return launch_cluster_impl<W, D, false, true, 1, 1, true, 5>(p, stream);
#endif
#ifdef ARMHC_H106_ALL
        case 6: return launch_cluster_impl<W, D, false, true, 1, 1, true, 6>(p, stream);
#endif
#ifdef ARMHC_H106_ALL
        case 7: return launch_cluster_impl<W, D, false, true, 1, 1, true, 7>(p, stream);
#endif
#ifdef ARMHC_H106_ALL
        case 8: return launch_cluster_impl<W, D, false, true, 1, 1, true, 8>(p, stream);
#endif
#ifdef ARMHC_H106_ALL
        case 9: return launch_cluster_impl<W, D, false, true, 1, 1, true, 9>(p, stream);
#endif
#ifdef ARMHC_H106_ALL
        case 10: return launch_cluster_impl<W, D, false, true, 1, 1, true, 10>(p, stream);
#endif
#ifdef ARMHC_H106_ALL
        case 11: return launch_cluster_impl<W, D, false, true, 1, 1, true, 11>(p, stream);
#endif
#ifdef ARMHC_H106_ALL
        case 12: return launch_cluster_impl<W, D, false, true, 1, 1, true, 12>(p, stream);
#endif
#ifdef ARMHC_H106_ALL
        case 13: return launch_cluster_impl<W, D, false, true, 1, 1, true, 13>(p, stream);
#endif
#ifdef ARMHC_H106_ALL
        case 14: return launch_cluster_impl<W, D, false, true, 1, 1, true, 14>(p, stream);
#endif
        case 15: return launch_cluster_impl<W, D, false, true, 1, 1, true, 15>(p, stream);
        default: return cudaErrorInvalidValue;
    }
}
template <int W, int D>
inline cudaError_t set_cluster_attr_h106() {
    cudaError_t e;
    if constexpr (W == 4 && (D == 0 || D == 2)) {
        if ((e = set_cluster_attr<4, D, false, true, 1, 1, true, 19>()) != cudaSuccess) return e;
        if ((e = set_cluster_attr<4, D, false, true, 1, 1, true, 31>()) != cudaSuccess) return e;
        if ((e = set_cluster_attr<4, D, false, true, 1, 1, true, 63>()) != cudaSuccess) return e;
    }
#ifdef ARMHC_H106_ALL
    if ((e = set_cluster_attr<W, D, false, true, 1, 1, true, 1>()) != cudaSuccess) return e;
#endif
#ifdef ARMHC_H106_ALL
    if ((e = set_cluster_attr<W, D, false, true, 1, 1, true, 2>()) != cudaSuccess) return e;
#endif
#ifdef ARMHC_H106_ALL
    if ((e = set_cluster_attr<W, D, false, true, 1, 1, true, 3>()) != cudaSuccess) return e;
#endif
#ifdef ARMHC_H106_ALL
    if ((e = set_cluster_attr<W, D, false, true, 1, 1, true, 4>()) != cudaSuccess) return e;
#endif
#ifdef ARMHC_H106_ALL
    if ((e = set_cluster_attr<W, D, false, true, 1, 1, true, 5>()) != cudaSuccess) return e;
#endif
#ifdef ARMHC_H106_ALL
    if ((e = set_cluster_attr<W, D, false, true, 1, 1, true, 6>()) != cudaSuccess) return e;
#endif
#ifdef ARMHC_H106_ALL
    if ((e = set_cluster_attr<W, D, false, true, 1, 1, true, 7>()) != cudaSuccess) return e;
#endif
#ifdef ARMHC_H106_ALL
    if ((e = set_cluster_attr<W, D, false, true, 1, 1, true, 8>()) != cudaSuccess) return e;
#endif
#ifdef ARMHC_H106_ALL
    if ((e = set_cluster_attr<W, D, false, true, 1, 1, true, 9>()) != cudaSuccess) return e;
#endif
#ifdef ARMHC_H106_ALL
    if ((e = set_cluster_attr<W, D, false, true, 1, 1, true, 10>()) != cudaSuccess) return e;
#endif
#ifdef ARMHC_H106_ALL
    if ((e = set_cluster_attr<W, D, false, true, 1, 1, true, 11>()) != cudaSuccess) return e;
#endif
#ifdef ARMHC_H106_ALL
    if ((e = set_cluster_attr<W, D, false, true, 1, 1, true, 12>()) != cudaSuccess) return e;
#endif
#ifdef ARMHC_H106_ALL
    if ((e = set_cluster_attr<W, D, false, true, 1, 1, true, 13>()) != cudaSuccess) return e;
#endif
#ifdef ARMHC_H106_ALL
    if ((e = set_cluster_attr<W, D, false, true, 1, 1, true, 14>()) != cudaSuccess) return e;
#endif
    return set_cluster_attr<W, D, false, true, 1, 1, true, 15>();
}

// flags: bit0 fast (4-lane) Sinkhorn, bit1 early PDL trigger, bit2 H41 PUSH tail (kTail 1, bit-identical),
// bit3 H41 SPREAD tail (kTail 2, sum-of-squares order). The H41 tails always run the 16-lane Sinkhorn
// (bit-identical to the 4-lane one).
inline cudaError_t launch_oneshot_ar_mhc_cluster(
    const OneshotArMhcParams& p, int world_size, int flags, cudaStream_t stream, int deferred_mode) {
#define CL_DISPATCH_F(W, D)                                                              \
    if ((flags & 512) && (flags & 4) && (flags & 2) && !(flags & 32)) {                  \
        if ((flags >> 10) & 15) return launch_cluster_h106<W, D>((flags >> 10) & 15, p, stream); \
        return launch_cluster_impl<W, D, false, true, 1, 1, true>(p, stream);            \
    }                                                                                    \
    if ((flags & 32) && (flags & 4) && (flags & 2)) {                                    \
        if (flags & 64) return launch_cluster_ws_impl<W, D, 1>(p, stream);               \
        if (flags & 128) return launch_cluster_ws_impl<W, D, 2>(p, stream);              \
        if (flags & 256) return launch_cluster_ws_impl<W, D, 0, 1>(p, stream);           \
        return launch_cluster_ws_impl<W, D, 0>(p, stream);                               \
    }                                                                                    \
    if ((flags & 16) && (flags & 2)) {                                                   \
        return (flags & 4) ? launch_cluster_impl<W, D, false, true, 1, 2>(p, stream)     \
                           : launch_cluster_impl<W, D, false, true, 0, 2>(p, stream);    \
    }                                                                                    \
    if (flags & 8) {                                                                     \
        return (flags & 2) ? launch_cluster_impl<W, D, false, true, 2>(p, stream)        \
                           : launch_cluster_impl<W, D, false, false, 2>(p, stream);      \
    }                                                                                    \
    if (flags & 4) {                                                                     \
        return (flags & 2) ? launch_cluster_impl<W, D, false, true, 1>(p, stream)        \
                           : launch_cluster_impl<W, D, false, false, 1>(p, stream);      \
    }                                                                                    \
    switch (flags & 3) {                                                                 \
        case 0: return launch_cluster_impl<W, D, false, false>(p, stream);               \
        case 1: return launch_cluster_impl<W, D, true, false>(p, stream);                \
        case 2: return launch_cluster_impl<W, D, false, true>(p, stream);                \
        default: return launch_cluster_impl<W, D, true, true>(p, stream);                \
    }
#define CL_DISPATCH_W(W)                                                                 \
    if (world_size == W) {                                                               \
        if (deferred_mode == 2) { CL_DISPATCH_F(W, 2) }                                  \
        else if (deferred_mode == 1) { CL_DISPATCH_F(W, 1) }                             \
        else { CL_DISPATCH_F(W, 0) }                                                     \
    }
    // The new bit is scoped to one-row-per-cluster XFIRST + PUSH on TP4.
    // Unusual epsilons, mode 1 and other topologies keep the original path.
    if (world_size == 4 && (flags & (518 | 32 | (1 << 14))) == (518 | (1 << 14)) &&
        p.hc_eps >= 1.e-6f && p.hc_eps <= 1.e-3f) {
        const bool split = ((flags >> 10) & 15) == 15;
        if (split && (p.M == 5 || p.M == 6) && (flags & (1 << 15))) {
            if (deferred_mode == 0) return launch_cluster_impl<4, 0, false, true, 1, 1, true, 63>(p, stream);
            if (deferred_mode == 2) return launch_cluster_impl<4, 2, false, true, 1, 1, true, 63>(p, stream);
        }
        if (deferred_mode == 0) {
            if (split) return launch_cluster_impl<4, 0, false, true, 1, 1, true, 31>(p, stream);
            return launch_cluster_impl<4, 0, false, true, 1, 1, true, 19>(p, stream);
        }
        if (deferred_mode == 2) {
            if (split) return launch_cluster_impl<4, 2, false, true, 1, 1, true, 31>(p, stream);
            return launch_cluster_impl<4, 2, false, true, 1, 1, true, 19>(p, stream);
        }
    }
    CL_DISPATCH_W(2)
    CL_DISPATCH_W(4)
#undef CL_DISPATCH_W
#undef CL_DISPATCH_F
#if GLM53_C1_TP == 16
    if (world_size == 16) {
        constexpr int required = 518 | (15 << 10);
        if ((flags & (required | 1 | 8 | 16 | 32)) != required || !p.mc_buf || !p.my_buf ||
            p.M <= 0 || p.M > 7 || p.rank < 0 || p.rank >= 16 ||
            !(p.hc_eps >= 1.e-6f && p.hc_eps <= 1.e-3f)) return cudaErrorInvalidValue;
        if (deferred_mode == 0) return launch_cluster_impl<16, 0, false, true, 1, 1, true, 63>(p, stream);
        if (deferred_mode == 1) return launch_cluster_impl<16, 1, false, true, 1, 1, true, 63>(p, stream);
        if (deferred_mode == 2) return launch_cluster_impl<16, 2, false, true, 1, 1, true, 63>(p, stream);
        return cudaErrorInvalidValue;
    }
#endif  // GLM53_C1_TP
    if (world_size == 8) {  // H80: TP8 served subset only (early PDL; no WS / LOWREG / SPREAD / fast Sinkhorn)
#if GLM53_C1_TP >= 8
        // The multicast address is validated before the first launch.
        // Preserve unicast, all other widths and the packed-expert mode.
        constexpr int need = 518 | (15 << 10) | (1 << 19);
        if ((flags & (need | 1 | 8 | 16 | 32)) == need && p.mc_buf != nullptr &&
            (p.M == 5 || p.M == 6) && p.hc_eps >= 1.e-6f && p.hc_eps <= 1.e-3f) {
            if (deferred_mode == 0) return launch_cluster_impl<8, 0, false, true, 1, 1, true, 63>(p, stream);
            if (deferred_mode == 2) return launch_cluster_impl<8, 2, false, true, 1, 1, true, 63>(p, stream);
        }
#endif  // GLM53_C1_TP
#define CL8_D(D)                                                                                     \
        if (!(flags & 2) || (flags & (1 | 8 | 16 | 32))) return cudaErrorInvalidValue;              \
        if ((flags & 4) && (flags & 512) && ((flags >> 10) & 15))                                    \
            return launch_cluster_h106<8, D>((flags >> 10) & 15, p, stream);                         \
        if ((flags & 4) && (flags & 512)) return launch_cluster_impl<8, D, false, true, 1, 1, true>(p, stream); \
        if (flags & 4) return launch_cluster_impl<8, D, false, true, 1>(p, stream);                  \
        return launch_cluster_impl<8, D, false, true>(p, stream);
        if (deferred_mode == 2) { CL8_D(2) }
        else if (deferred_mode == 1) { CL8_D(1) }
        else { CL8_D(0) }
#undef CL8_D
    }
    return cudaErrorInvalidValue;
}

// Sets the non-portable cluster-size attribute on every instantiation (call OUTSIDE graph
// capture) and returns the max active 16-CTA clusters (0 => the cluster path is unusable).
template <int W, int D>
inline cudaError_t set_cluster_attr_wd() {
    cudaError_t e;
    if ((e = set_cluster_attr<W, D, false, false>()) != cudaSuccess) return e;
    if ((e = set_cluster_attr<W, D, true, false>()) != cudaSuccess) return e;
    if ((e = set_cluster_attr<W, D, false, true>()) != cudaSuccess) return e;
    if ((e = set_cluster_attr<W, D, false, false, 1>()) != cudaSuccess) return e;
    if ((e = set_cluster_attr<W, D, false, true, 1>()) != cudaSuccess) return e;
    if ((e = set_cluster_attr<W, D, false, false, 2>()) != cudaSuccess) return e;
    if ((e = set_cluster_attr<W, D, false, true, 2>()) != cudaSuccess) return e;
    if ((e = set_cluster_attr<W, D, false, true, 1, 1, true>()) != cudaSuccess) return e;
    if ((e = set_cluster_ws_attr<W, D, 0>()) != cudaSuccess) return e;
    if ((e = set_cluster_ws_attr<W, D, 1>()) != cudaSuccess) return e;
    if ((e = set_cluster_ws_attr<W, D, 2>()) != cudaSuccess) return e;
    if ((e = set_cluster_ws_attr<W, D, 0, 1>()) != cudaSuccess) return e;
    if ((e = set_cluster_attr<W, D, false, true, 0, 2>()) != cudaSuccess) return e;
    if ((e = set_cluster_attr<W, D, false, true, 1, 2>()) != cudaSuccess) return e;
    if constexpr (W == 4) { if ((e = set_cluster_attr_h106<W, D>()) != cudaSuccess) return e; }
    return set_cluster_attr<W, D, true, true>();
}

template <int W, int D, typename F, int... O>
inline void h106_attrs_add(F& add, std::integer_sequence<int, O...>) {
    (add(reinterpret_cast<const void*>(oneshot_ar_mhc_cluster_kernel<W, 20, D, false, true, 1, 1, true, O + 1>)), ...);
}

// H41: {numRegs, staticSmem, localBytes} of the served-config (16-lane, early PDL) cluster kernels at world size W,
// deferred mode D: [tail 0, tail 1, tail 2, tail 0 lowreg, tail 1 lowreg].
template <int W, int D>
inline std::vector<int64_t> cluster_func_attrs_wd() {
    std::vector<int64_t> out;
    auto add = [&](const void* f) {
        cudaFuncAttributes a{};
        if (cudaFuncGetAttributes(&a, f) != cudaSuccess) { cudaGetLastError(); out.insert(out.end(), {-1, -1, -1}); return; }
        out.push_back(a.numRegs); out.push_back(static_cast<int64_t>(a.sharedSizeBytes));
        out.push_back(static_cast<int64_t>(a.localSizeBytes));
    };
    add(reinterpret_cast<const void*>(oneshot_ar_mhc_cluster_kernel<W, 20, D, false, true, 0, 1>));
    add(reinterpret_cast<const void*>(oneshot_ar_mhc_cluster_kernel<W, 20, D, false, true, 1, 1>));
    add(reinterpret_cast<const void*>(oneshot_ar_mhc_cluster_kernel<W, 20, D, false, true, 2, 1>));
    add(reinterpret_cast<const void*>(oneshot_ar_mhc_cluster_kernel<W, 20, D, false, true, 0, 2>));
    add(reinterpret_cast<const void*>(oneshot_ar_mhc_cluster_kernel<W, 20, D, false, true, 1, 2>));
    add(reinterpret_cast<const void*>(oneshot_ar_mhc_cluster_ws_kernel<W, 20, D, 0>));
    if constexpr (W == 4) {  // H106: served PUSH + XFIRST, then opt 15
        add(reinterpret_cast<const void*>(oneshot_ar_mhc_cluster_kernel<W, 20, D, false, true, 1, 1, true>));
        h106_attrs_add<W, D>(add, std::make_integer_sequence<int, 15>{});
    }
    return out;
}

// H48: preferred smem carveout of every WS instantiation (pct < 0: driver default). A carveout equal to the
// neighbouring kernels' (100 for the big-smem GEMV / persistent kernels) lets them co-reside without an SM
// L1/smem reconfiguration drain.
template <int W, int D>
inline cudaError_t set_ws_carveout_wd(int pct) {
    cudaError_t e;
    if ((e = cudaFuncSetAttribute(oneshot_ar_mhc_cluster_ws_kernel<W, 20, D, 0>,
                                  cudaFuncAttributePreferredSharedMemoryCarveout, pct)) != cudaSuccess) return e;
    if ((e = cudaFuncSetAttribute(oneshot_ar_mhc_cluster_ws_kernel<W, 20, D, 1>,
                                  cudaFuncAttributePreferredSharedMemoryCarveout, pct)) != cudaSuccess) return e;
    if ((e = cudaFuncSetAttribute(oneshot_ar_mhc_cluster_ws_kernel<W, 20, D, 2>,
                                  cudaFuncAttributePreferredSharedMemoryCarveout, pct)) != cudaSuccess) return e;
    return cudaFuncSetAttribute(oneshot_ar_mhc_cluster_ws_kernel<W, 20, D, 0, 1>,
                                cudaFuncAttributePreferredSharedMemoryCarveout, pct);
}
inline cudaError_t set_ws_carveout(int pct) {
    cudaError_t e;
    if ((e = set_ws_carveout_wd<2, 0>(pct)) != cudaSuccess) return e;
    if ((e = set_ws_carveout_wd<2, 1>(pct)) != cudaSuccess) return e;
    if ((e = set_ws_carveout_wd<2, 2>(pct)) != cudaSuccess) return e;
    if ((e = set_ws_carveout_wd<4, 0>(pct)) != cudaSuccess) return e;
    if ((e = set_ws_carveout_wd<4, 1>(pct)) != cudaSuccess) return e;
    return set_ws_carveout_wd<4, 2>(pct);
}

// H48: max co-resident 16-CTA clusters of the WS kernel (<= 128 regs: up to 2 CTAs per SM).
inline int max_active_clusters_ws(int world_size) {
    if (world_size == 8) return 0;  // H80
    auto kern = (world_size == 2) ? oneshot_ar_mhc_cluster_ws_kernel<2, 20, 2, 0>
                                  : oneshot_ar_mhc_cluster_ws_kernel<4, 20, 2, 0>;
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3(kClCtas, 16, 1);
    cfg.blockDim = dim3(kClThreads, 1, 1);
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeClusterDimension;
    attr[0].val.clusterDim.x = kClCtas;
    attr[0].val.clusterDim.y = 1;
    attr[0].val.clusterDim.z = 1;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
    int n = 0;
    if (cudaOccupancyMaxActiveClusters(&n, kern, &cfg) != cudaSuccess) {
        cudaGetLastError();
        return 0;
    }
    return n;
}

template <int D>
inline cudaError_t set_cluster_attr_w8() {
    cudaError_t e;
    if ((e = set_cluster_attr<8, D, false, true>()) != cudaSuccess) return e;
    if ((e = set_cluster_attr<8, D, false, true, 1>()) != cudaSuccess) return e;
    if ((e = set_cluster_attr_h106<8, D>()) != cudaSuccess) return e;
#if GLM53_C1_TP >= 8
    if constexpr (D == 0 || D == 2) {
        if ((e = set_cluster_attr<8, D, false, true, 1, 1, true, 63>()) != cudaSuccess) return e;
#if GLM53_C1_TP == 8
        if constexpr (D == 0) {
            if ((e = set_cluster_attr<8, 0, false, true, 1, 1, true, 4159>()) != cudaSuccess) return e;
        }
    }
#else
    }
#endif  // GLM53_C1_TP
#endif  // GLM53_C1_TP
    return set_cluster_attr<8, D, false, true, 1, 1, true>();
}

#if GLM53_C1_TP == 16
template <int D, int Opt=63>
inline int prepare_mcast16() {
    if (set_cluster_attr<16, D, false, true, 1, 1, true, Opt>() != cudaSuccess) {
        cudaGetLastError();
        return 0;
    }
    auto kern = oneshot_ar_mhc_cluster_kernel<16, 20, D, false, true, 1, 1, true, Opt>;
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3(kClCtas, 8, 1);
    cfg.blockDim = dim3(kClThreads, 1, 1);
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeClusterDimension;
    attr[0].val.clusterDim.x = kClCtas;
    attr[0].val.clusterDim.y = 1;
    attr[0].val.clusterDim.z = 1;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
    int active = 0;
    if (cudaOccupancyMaxActiveClusters(&active, kern, &cfg) != cudaSuccess) {
        cudaGetLastError();
        return 0;
    }
    return active;
}

#endif  // GLM53_C1_TP
inline int prepare_cluster_path(int world_size) {
#if GLM53_C1_TP == 16
    if (world_size == 16) {
        const int plain = prepare_mcast16<0>();
        const int direct = prepare_mcast16<0, 4159>();
        const int a = plain < direct ? plain : direct;
        const int b = prepare_mcast16<1>();
        const int c = prepare_mcast16<2>();
        const int n = a < b ? a : b;
        return n < c ? n : c;
    }
#endif  // GLM53_C1_TP
    if (world_size == 8) {  // H80
        cudaError_t e8 = set_cluster_attr_w8<0>();
        if (e8 == cudaSuccess) e8 = set_cluster_attr_w8<1>();
        if (e8 == cudaSuccess) e8 = set_cluster_attr_w8<2>();
        if (e8 != cudaSuccess) { cudaGetLastError(); return 0; }
        auto kern8 = oneshot_ar_mhc_cluster_kernel<8, 20, 2, false, true, 1, 1, true>;
        cudaLaunchConfig_t cfg8{};
        cfg8.gridDim = dim3(kClCtas, 8, 1);
        cfg8.blockDim = dim3(kClThreads, 1, 1);
        cudaLaunchAttribute attr8[1];
        attr8[0].id = cudaLaunchAttributeClusterDimension;
        attr8[0].val.clusterDim.x = kClCtas;
        attr8[0].val.clusterDim.y = 1;
        attr8[0].val.clusterDim.z = 1;
        cfg8.attrs = attr8;
        cfg8.numAttrs = 1;
        int n8 = 0;
        if (cudaOccupancyMaxActiveClusters(&n8, kern8, &cfg8) != cudaSuccess) { cudaGetLastError(); return 0; }
        return n8;
    }
    cudaError_t e = (world_size == 2)
        ? ((set_cluster_attr_wd<2, 0>() == cudaSuccess && set_cluster_attr_wd<2, 1>() == cudaSuccess)
               ? set_cluster_attr_wd<2, 2>() : cudaErrorInvalidValue)
        : ((set_cluster_attr_wd<4, 0>() == cudaSuccess && set_cluster_attr_wd<4, 1>() == cudaSuccess)
               ? set_cluster_attr_wd<4, 2>() : cudaErrorInvalidValue);
    if (e != cudaSuccess) {
        cudaGetLastError();
        return 0;
    }
    auto kern = (world_size == 2) ? oneshot_ar_mhc_cluster_kernel<2, 20, 2, true, false>
                                  : oneshot_ar_mhc_cluster_kernel<4, 20, 2, true, false>;
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3(kClCtas, 8, 1);
    cfg.blockDim = dim3(kClThreads, 1, 1);
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeClusterDimension;
    attr[0].val.clusterDim.x = kClCtas;
    attr[0].val.clusterDim.y = 1;
    attr[0].val.clusterDim.z = 1;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
    int n = 0;
    if (cudaOccupancyMaxActiveClusters(&n, kern, &cfg) != cudaSuccess) {
        cudaGetLastError();
        return 0;
    }
    return n;
}

// ============================================================================
// KERNEL 3R (H35): multi-row cluster AR+mHC, RPC = 2..4 rows per 16-CTA cluster.
//
// For 7 < M <= RPC x (co-resident clusters): M = 12/18 (TP4 MTP-5 B=2/3 verify), 10/15 (MTP-4).
// Bit-identical to KERNEL 3 (RPC = 1) launched on the same rows: every per-row FP32 op, BF16 rounding
// point and summation order is KERNEL 3's; only where the rows run changes:
//   * warp r (r < RPC) runs row (tb + r)'s KERNEL-3 warp-0 phase (local partial, push, poll, hc_post,
//     R_new, sum of squares) - the same code, one warp per row, all rows' AR in flight together;
//   * the deferred Sinkhorn of row r's previous comb runs on warp 4 + r (named barrier 2 + r), not warp 1;
//   * the hc_fn dot loops over the RPC rows with the same registers of hc_fn (loaded once per CTA);
//   * CTA r of the cluster runs row (tb + r)'s KERNEL-3 CTA-0 tail (DSMEM split-K sum, Sinkhorn, pre,
//     RMSNorm, row_steps release). Fast Sinkhorn and the early PDL trigger are runtime flags here.
// ============================================================================
#if GLM53_C1_TP == 0
template <int kWorldSize, int kDeferredMode, int kOpt = 0>
#else
template <int kWorldSize, int kDeferredMode>
#endif  // GLM53_C1_TP
__device__ __forceinline__ void cluster_ar_row(
    const OneshotArMhcParams& p, int t, int cr, int lane, uint32_t step, int fin_bar,
#if GLM53_C1_TP == 0
    __nv_bfloat16 (*smem_r)[kClSlice], float (*smem_part)[32], const float* smem_comb, bool xfirst,
    uint32_t recv_r, uint32_t recv_p, uint32_t mbar, uint4 early_x) {
    constexpr bool kPush = kOpt >= 2;
    constexpr bool kEarly = (kOpt & 4) != 0;
#else
    __nv_bfloat16 (*smem_r)[kClSlice], float (*smem_part)[32], const float* smem_comb, bool xfirst = false) {
#endif  // GLM53_C1_TP
    float sq_local = 0.0f;
    const int h_off = cr * kClSlice + lane * 8;
    const int64_t vec_off = static_cast<int64_t>(t) * kRowVecs + (h_off >> 3);

    uint4 local_u4;
#if GLM53_C1_TP == 0
    if constexpr (kEarly) {
        local_u4 = early_x;
    } else if constexpr (kDeferredMode == 2) {
#else
    if constexpr (kDeferredMode == 2) {
#endif  // GLM53_C1_TP
        float4* fp32_ptr = reinterpret_cast<float4*>(p.moe_fp32 + static_cast<int64_t>(t) * kHidden + h_off);
        float4 f0 = ld_global_cg_f4(fp32_ptr + 0);
        float4 f1 = ld_global_cg_f4(fp32_ptr + 1);
        const float4 z4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        fp32_ptr[0] = z4;
        fp32_ptr[1] = z4;
        float local_acc[8] = {f0.x, f0.y, f0.z, f0.w, f1.x, f1.y, f1.z, f1.w};
        if (p.moe_shared != nullptr) {
            const uint4 sh_u4 = reinterpret_cast<const uint4*>(p.moe_shared)[vec_off];
            const __nv_bfloat162* s2 = reinterpret_cast<const __nv_bfloat162*>(&sh_u4);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 sf = __bfloat1622float2(s2[i]);
                local_acc[2 * i + 0] = add_f32(local_acc[2 * i + 0], sf.x);
                local_acc[2 * i + 1] = add_f32(local_acc[2 * i + 1], sf.y);
            }
        }
        local_u4 = pack_fp32_to_u4(local_acc);
    } else if constexpr (kDeferredMode == 1) {
        float local_acc[8];
        if (kWorldSize != 8 && p.moe_shared != nullptr) {
            const uint4 sh_u4 = reinterpret_cast<const uint4*>(p.moe_shared)[vec_off];
            const __nv_bfloat162* s2 = reinterpret_cast<const __nv_bfloat162*>(&sh_u4);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 f = __bfloat1622float2(s2[i]);
                local_acc[2 * i + 0] = f.x;
                local_acc[2 * i + 1] = f.y;
            }
        } else {
            #pragma unroll
            for (int i = 0; i < 8; ++i) local_acc[i] = 0.0f;
        }
        const int row_w = t * p.moe_weights_row_stride;
        const int row_p = t * p.moe_perm_row_stride;
        const int h_vec = h_off >> 3;
        if (p.moe_top_k == 8) {
            int pidx[8];
            float ew[8];
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                pidx[e] = __ldg(p.moe_perm_idx + row_p + e);
                ew[e] = p.moe_weights_fp32
                    ? __ldg(reinterpret_cast<const float*>(p.moe_weights) + row_w + e)
                    : __bfloat162float(__ldg(reinterpret_cast<const __nv_bfloat16*>(p.moe_weights) + row_w + e));
            }
            uint4 r_u4[8];
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                if (pidx[e] >= 0) {
                    const int64_t r_vec_off = static_cast<int64_t>(pidx[e]) * kRowVecs + h_vec;
                    r_u4[e] = reinterpret_cast<const uint4*>(p.moe_routed)[r_vec_off];
                }
            }
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                if (pidx[e] < 0) continue;
                const float wt = ew[e];
                const __nv_bfloat162* r2 = reinterpret_cast<const __nv_bfloat162*>(&r_u4[e]);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    float2 f = __bfloat1622float2(r2[i]);
                    local_acc[2 * i + 0] = __fmaf_rn(f.x, wt, local_acc[2 * i + 0]);
                    local_acc[2 * i + 1] = __fmaf_rn(f.y, wt, local_acc[2 * i + 1]);
                }
            }
        } else {
            for (int e = 0; e < p.moe_top_k; ++e) {
                const int perm_idx = __ldg(p.moe_perm_idx + row_p + e);
                if (perm_idx < 0) continue;
                const float wt = p.moe_weights_fp32
                    ? __ldg(reinterpret_cast<const float*>(p.moe_weights) + row_w + e)
                    : __bfloat162float(__ldg(reinterpret_cast<const __nv_bfloat16*>(p.moe_weights) + row_w + e));
                const int64_t r_vec_off = static_cast<int64_t>(perm_idx) * kRowVecs + h_vec;
                const uint4 r_u4 = reinterpret_cast<const uint4*>(p.moe_routed)[r_vec_off];
                const __nv_bfloat162* r2 = reinterpret_cast<const __nv_bfloat162*>(&r_u4);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    float2 f = __bfloat1622float2(r2[i]);
                    local_acc[2 * i + 0] = __fmaf_rn(f.x, wt, local_acc[2 * i + 0]);
                    local_acc[2 * i + 1] = __fmaf_rn(f.y, wt, local_acc[2 * i + 1]);
                }
            }
        }
        if constexpr (kWorldSize == 8) {
            // H95 (as H80's KERNEL 3): stock TP8 order: routed experts first, then + shared.
            if (p.moe_shared != nullptr) {
                const uint4 sh_u4 = reinterpret_cast<const uint4*>(p.moe_shared)[vec_off];
                const __nv_bfloat162* s2 = reinterpret_cast<const __nv_bfloat162*>(&sh_u4);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    float2 f = __bfloat1622float2(s2[i]);
                    local_acc[2 * i + 0] = add_f32(local_acc[2 * i + 0], f.x);
                    local_acc[2 * i + 1] = add_f32(local_acc[2 * i + 1], f.y);
                }
            }
        }
        local_u4 = pack_fp32_to_u4(local_acc);
    } else {
        local_u4 = reinterpret_cast<const uint4*>(p.x_local)[vec_off];
    }
    // H48 XFIRST (cl_flags bit9): the row_steps acquire load follows the local-partial loads (same values).
#if GLM53_C1_TP == 0
    if (!kEarly && xfirst) step = ld_acquire_gpu_u32(p.row_steps + t);
#else
    if (xfirst) step = ld_acquire_gpu_u32(p.row_steps + t);
#endif  // GLM53_C1_TP
    const uint32_t slot = step & 3u;
    const uint32_t clear_slot = (step + 2u) & 3u;
#if GLM53_C1_TP == 0
    const uint4 send_u4 = kOpt ? tp4_canon(local_u4) : canon_u4(local_u4);

    if constexpr (kEarly) {
        // Already sent between the PDL wait and the cluster acquire.
    } else if constexpr (kWorldSize == 8) {
#else
    const uint4 send_u4 = canon_u4(local_u4);

    if constexpr (kWorldSize == 8) {
#endif  // GLM53_C1_TP
        // H95: TP8 MNNVL ring (as H80's KERNEL 3): lane = sender rank; one multicast store or 7 unicast stores.
        const int64_t my_lane_off = static_cast<int64_t>(slot) * p.slot_stride_u4 + vec_off +
                                    static_cast<int64_t>(p.rank) * p.lane_stride_u4;
        if (p.mc_buf != nullptr) {
            multimem_st_sys_u4(p.mc_buf + my_lane_off, send_u4);
        } else {
            #pragma unroll
            for (int d = 1; d < 8; ++d) st_sys_u4(p.peer8[(p.rank + d) & 7] + my_lane_off, send_u4);
        }
    } else if constexpr (kWorldSize == 2) {
        st_sys_u4(p.peer_buf[0] + static_cast<int64_t>(slot) * p.slot_stride_u4 + vec_off, send_u4);
    } else {
        const int64_t base_off = static_cast<int64_t>(slot) * p.slot_stride_u4 + vec_off;
        st_sys_u4(p.peer_buf[0] + base_off + 0 * p.lane_stride_u4, send_u4);
        st_sys_u4(p.peer_buf[1] + base_off + 1 * p.lane_stride_u4, send_u4);
        st_sys_u4(p.peer_buf[2] + base_off + 2 * p.lane_stride_u4, send_u4);
    }

    const uint4 sent_u4 = make_uint4(kSentU32, kSentU32, kSentU32, kSentU32);
    if constexpr (kWorldSize == 8) {
        const int64_t clr_base = static_cast<int64_t>(clear_slot) * p.slot_stride_u4 + vec_off;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (p.mc_buf == nullptr && r == p.rank) continue;
            st_sys_u4(p.my_buf + clr_base + static_cast<int64_t>(r) * p.lane_stride_u4, sent_u4);
        }
    } else if constexpr (kWorldSize == 2) {
        st_sys_u4(p.my_buf + static_cast<int64_t>(clear_slot) * p.slot_stride_u4 + vec_off, sent_u4);
    } else {
        const int64_t clr_base = static_cast<int64_t>(clear_slot) * p.slot_stride_u4 + vec_off;
        st_sys_u4(p.my_buf + clr_base + 0 * p.lane_stride_u4, sent_u4);
        st_sys_u4(p.my_buf + clr_base + 1 * p.lane_stride_u4, sent_u4);
        st_sys_u4(p.my_buf + clr_base + 2 * p.lane_stride_u4, sent_u4);
    }

    float post[4], comb[16];
    #pragma unroll
    for (int i = 0; i < 4; ++i) post[i] = __ldg(p.prev_post + static_cast<int64_t>(t) * 4 + i);
    if (!p.comb_in_raw) {
        #pragma unroll
        for (int i = 0; i < 16; ++i) comb[i] = __ldg(p.prev_comb + static_cast<int64_t>(t) * 16 + i);
    }

    const __nv_bfloat16* r_in_row = p.residual + static_cast<int64_t>(t) * kDimK;
    uint4 rv[4];
    #pragma unroll
    for (int r = 0; r < 4; ++r) rv[r] = *reinterpret_cast<const uint4*>(r_in_row + r * kHidden + h_off);

    float acc_x[8];
    if constexpr (kWorldSize == 8) {
        // H95 (as H80's KERNEL 3 + H92 PPOLL): FP32 sum from 0 in absolute rank order 0..7 (own partial at
        // p.rank), bit-identical to the RPC=1 cluster kernel and to the stock TP8 AR; all 7 lane loads in flight.
        #pragma unroll
        for (int i = 0; i < 8; ++i) acc_x[i] = 0.0f;
        const int64_t slot_off = static_cast<int64_t>(slot) * p.slot_stride_u4 + vec_off;
        uint4 rq[8];
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (r != p.rank) rq[r] = ld_sys_u4(p.my_buf + slot_off + static_cast<int64_t>(r) * p.lane_stride_u4);
            else rq[r] = local_u4;
        }
#ifdef ARMHC_PPOLL2
        ppoll2_wait<8>(rq, p.my_buf + slot_off, p.lane_stride_u4, 0xffu & ~(1u << p.rank), p.deadline_ns);
#else
        {
            PollDeadline dl;
            bool pend = true;
            while (pend) {
                pend = false;
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    if (r != p.rank && has_sentinel_u4(rq[r])) {
                        rq[r] = ld_sys_u4(p.my_buf + slot_off + static_cast<int64_t>(r) * p.lane_stride_u4);
                        pend = true;
                    }
                }
                if (pend && dl.expired(p.deadline_ns)) __trap();
            }
        }
#endif
        #pragma unroll
        for (int r = 0; r < 8; ++r) acc_u4_fp32(acc_x, rq[r]);
    } else {
    const __nv_bfloat162* lb2 = reinterpret_cast<const __nv_bfloat162*>(&local_u4);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 f = __bfloat1622float2(lb2[i]);
        acc_x[2 * i + 0] = f.x;
        acc_x[2 * i + 1] = f.y;
    }

    if constexpr (kWorldSize == 2) {
        const uint4* poll_ptr = p.my_buf + static_cast<int64_t>(slot) * p.slot_stride_u4 + vec_off;
        uint4 r0 = ld_sys_u4(poll_ptr);
        PollDeadline dl;
        while (has_sentinel_u4(r0)) {
            if (dl.expired(p.deadline_ns)) __trap();
            r0 = ld_sys_u4(poll_ptr);
        }
        acc_u4_fp32(acc_x, r0);
#if GLM53_C1_TP == 0
    } else if constexpr (kOpt) {
        const int64_t off = static_cast<int64_t>(slot) * p.slot_stride_u4 + vec_off;
        tp4_poll(acc_x, p.my_buf + off, p.lane_stride_u4, p.deadline_ns);
#endif  // GLM53_C1_TP
    } else {
        const int64_t recv_base = static_cast<int64_t>(slot) * p.slot_stride_u4 + vec_off;
        #pragma unroll
        for (int lane_id = 0; lane_id < 3; ++lane_id) {
            const uint4* poll_ptr = p.my_buf + recv_base + lane_id * p.lane_stride_u4;
            uint4 rp = ld_sys_u4(poll_ptr);
            PollDeadline dl;
            while (has_sentinel_u4(rp)) {
                if (dl.expired(p.deadline_ns)) __trap();
                rp = ld_sys_u4(poll_ptr);
            }
            acc_u4_fp32(acc_x, rp);
        }
    }
    }  // kWorldSize != 8
    if (p.comb_in_raw) {
#if GLM53_C1_TP == 0
        if constexpr (kOpt) asm volatile("barrier.cta.sync %0, 64;" :: "r"(fin_bar) : "memory");
        else asm volatile("bar.sync %0, 64;" :: "r"(fin_bar) : "memory");
#else
        asm volatile("bar.sync %0, 64;" :: "r"(fin_bar) : "memory");
#endif  // GLM53_C1_TP
        #pragma unroll
        for (int i = 0; i < 16; ++i) comb[i] = smem_comb[i];
    }

    const uint4 xv = pack_fp32_to_u4(acc_x);
    const __nv_bfloat162* xp  = reinterpret_cast<const __nv_bfloat162*>(&xv);
    const __nv_bfloat162* rp0 = reinterpret_cast<const __nv_bfloat162*>(&rv[0]);
    const __nv_bfloat162* rp1 = reinterpret_cast<const __nv_bfloat162*>(&rv[1]);
    const __nv_bfloat162* rp2 = reinterpret_cast<const __nv_bfloat162*>(&rv[2]);
    const __nv_bfloat162* rp3 = reinterpret_cast<const __nv_bfloat162*>(&rv[3]);

    __nv_bfloat16* r_out_row = p.residual_out + static_cast<int64_t>(t) * kDimK;
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        uint4 out_u;
        __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&out_u);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float2 xx = __bfloat1622float2(xp[k]);
            const float2 r0 = __bfloat1622float2(rp0[k]);
            const float2 r1 = __bfloat1622float2(rp1[k]);
            const float2 r2 = __bfloat1622float2(rp2[k]);
            const float2 r3 = __bfloat1622float2(rp3[k]);

            float ax = __fmaf_rn(post[c], xx.x, __fmul_rn(comb[0 * 4 + c], r0.x));
            float ay = __fmaf_rn(post[c], xx.y, __fmul_rn(comb[0 * 4 + c], r0.y));
            ax = __fmaf_rn(comb[1 * 4 + c], r1.x, ax);
            ay = __fmaf_rn(comb[1 * 4 + c], r1.y, ay);
            ax = __fmaf_rn(comb[2 * 4 + c], r2.x, ax);
            ay = __fmaf_rn(comb[2 * 4 + c], r2.y, ay);
            ax = __fmaf_rn(comb[3 * 4 + c], r3.x, ax);
            ay = __fmaf_rn(comb[3 * 4 + c], r3.y, ay);

            op[k] = __floats2bfloat162_rn(ax, ay);
            const float2 rf = __bfloat1622float2(op[k]);
            sq_local = __fmaf_rn(rf.x, rf.x, sq_local);
            sq_local = __fmaf_rn(rf.y, rf.y, sq_local);
        }
        *reinterpret_cast<uint4*>(r_out_row + c * kHidden + h_off) = out_u;
        *reinterpret_cast<uint4*>(&smem_r[c][lane * 8]) = out_u;
#if GLM53_C1_TP == 0
        if constexpr (kPush) {
            st_async_u4(recv_r + ((cr * 4 + c) * 32 + lane) * 16u, out_u, mbar);
        }
#endif  // GLM53_C1_TP
    }
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        sq_local = __fadd_rn(sq_local, __shfl_xor_sync(0xffffffffu, sq_local, off));
    }
#if GLM53_C1_TP == 0
    if ((lane & 15) == 0) {
        if constexpr (kPush) {
            st_async_f32(recv_p + ((cr * kClSub + (lane >> 4)) * 32 + 24) * 4u, sq_local, mbar);
        } else {
            smem_part[lane >> 4][24] = sq_local;
        }
    }
#else
    if ((lane & 15) == 0) smem_part[lane >> 4][24] = sq_local;
#endif  // GLM53_C1_TP
}

#if GLM53_C1_TP == 0
template <int kWorldSize, int kSinkhornIters, int kDeferredMode, int kRpc, int kOpt = 0>
#else
template <int kWorldSize, int kSinkhornIters, int kDeferredMode, int kRpc>
#endif  // GLM53_C1_TP
__global__ __launch_bounds__(kClThreads, 1) void oneshot_ar_mhc_cluster_rpc_kernel(
    const __grid_constant__ OneshotArMhcParams p, int cl_flags) {
    static_assert(kWorldSize == 2 || kWorldSize == 4 || kWorldSize == 8);
    static_assert(kRpc >= 2 && kRpc <= 4, "AR warps 0..RPC-1, finalize warps 4..4+RPC-1");
#if GLM53_C1_TP == 0
    static_assert(!kOpt || kWorldSize == 4);
    constexpr bool kPush = kOpt >= 2;
    constexpr bool kFull = kOpt >= 3;
    constexpr bool kEarly = (kOpt & 4) != 0;
    constexpr bool kWide = (kOpt & 8) != 0;
    static_assert(!kFull || (kWorldSize == 4 && (kDeferredMode == 0 || kDeferredMode == 2)));
#endif  // GLM53_C1_TP
    const bool fast_sinkhorn = (cl_flags & 1) != 0;
    const bool early_trigger = (cl_flags & 2) != 0;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int cr = blockIdx.x;
    const int tb = blockIdx.y * kRpc;  // first row of this cluster
    const int sub = warp >> 2;
    const int wq = warp & 3;
    const int h_base_w = (cr * kClSub + sub) * 128;

    __shared__ __align__(128) __nv_bfloat16 smem_r[kRpc][4][kClSlice];
    __shared__ float smem_part[kRpc][kClSub][32];
    __shared__ float smem_mix[32];
    __shared__ float smem_pre[4];
    __shared__ float smem_nsq[4];
    __shared__ float smem_comb[kRpc][16];

#if GLM53_C1_TP == 0
    // One destination block per valid row in this cluster. The matching
    // shared addresses are local to the destination CTA (rank r for row r).
    const bool tail_cta = (cr < kRpc) && (kFull || tb + cr < p.M);
    __shared__ __align__(16) uint4 recv_r[kPush ? kClCtas * 4 * 32 : 1];
    __shared__ float recv_p[kPush ? kClCtas * kClSub * 32 : 1];
    __shared__ unsigned long long mbar;
    const uint32_t mb = smem_addr_u32(&mbar);
    if constexpr (kPush) {
        if (tail_cta && tid == 0) {
            // Exactly 16 blocks send 4 residual vectors per lane,
            // two squared sums and 2 * 24 channel partials to this row.
            constexpr uint32_t bytes = kClCtas * (4 * 32 * 16 + kClSub * kChannels * 4);
            mbar_init_cta(mb, 1);
            fence_mbar_init_cluster();
            mbar_arrive_expect_tx(mb, bytes);
        }
        __syncwarp();
        cluster_arrive_release();
    }

#endif  // GLM53_C1_TP
    const float* fn[6];
    #pragma unroll
    for (int c = 0; c < 6; ++c) fn[c] = p.hc_fn + static_cast<int64_t>(wq + c * 4) * kDimK;
    float4 w[4][6];
#if GLM53_C1_TP == 0
    if (!kEarly || warp >= kRpc) {
        #pragma unroll
        for (int st = 0; st < 4; ++st) {
            #pragma unroll
            for (int c = 0; c < 6; ++c) w[st][c] = ld_global_nc_f4(fn[c] + st * kHidden + h_base_w + lane * 4);
        }
    }
    uint4 nw[4];
    if (kWide && tail_cta) {
        #pragma unroll
        for (int jj = 0; jj < 2; ++jj)
            nw[jj] = reinterpret_cast<const uint4*>(p.norm_weight)[(tid & 127) + ((tid >> 7) * 2 + jj) * 128];
    } else if (tail_cta && tid < 128) {
#else
    #pragma unroll
    for (int st = 0; st < 4; ++st) {
        #pragma unroll
        for (int c = 0; c < 6; ++c) w[st][c] = ld_global_nc_f4(fn[c] + st * kHidden + h_base_w + lane * 4);
    }
    const bool tail_cta = (cr < kRpc) && (tb + cr < p.M);
    uint4 nw[4];
    if (tail_cta && tid < 128) {
#endif  // GLM53_C1_TP
        #pragma unroll
        for (int j = 0; j < 4; ++j) nw[j] = reinterpret_cast<const uint4*>(p.norm_weight)[tid + j * 128];
    }

    pdl_wait();
    if (early_trigger) pdl_trigger();

#if GLM53_C1_TP == 0
    // All selected rows are real and use early PDL + XFIRST. No DSMEM
    // operations precede cluster_wait_acquire(). The IPC ring stores are
    // independent of the shared mbarrier initialization.
    uint4 pre_local{};
    uint32_t pre_step = 0u;
    if (kEarly && warp < kRpc) {
        const int t = tb + warp;
        const int h_off = cr * kClSlice + lane * 8;
        const int64_t vec_off = static_cast<int64_t>(t) * kRowVecs + (h_off >> 3);
        if constexpr (kDeferredMode == 2) {
            float4* fp32_ptr = reinterpret_cast<float4*>(p.moe_fp32 + static_cast<int64_t>(t) * kHidden + h_off);
            float4 f0 = ld_global_cg_f4(fp32_ptr + 0);
            float4 f1 = ld_global_cg_f4(fp32_ptr + 1);
            const float4 z4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            fp32_ptr[0] = z4;
            fp32_ptr[1] = z4;
            float local_acc[8] = {f0.x, f0.y, f0.z, f0.w, f1.x, f1.y, f1.z, f1.w};
            if (p.moe_shared != nullptr) {
                const uint4 sh_u4 = reinterpret_cast<const uint4*>(p.moe_shared)[vec_off];
                const __nv_bfloat162* s2 = reinterpret_cast<const __nv_bfloat162*>(&sh_u4);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    float2 sf = __bfloat1622float2(s2[i]);
                    local_acc[2 * i + 0] = add_f32(local_acc[2 * i + 0], sf.x);
                    local_acc[2 * i + 1] = add_f32(local_acc[2 * i + 1], sf.y);
                }
            }
            pre_local = pack_fp32_to_u4(local_acc);
        } else {
            pre_local = reinterpret_cast<const uint4*>(p.x_local)[vec_off];
        }
        pre_step = ld_acquire_gpu_u32(p.row_steps + t);
        const uint4 v = tp4_canon(pre_local);
        const int64_t off = static_cast<int64_t>(pre_step & 3u) * p.slot_stride_u4 + vec_off;
        st_sys_u4(p.peer_buf[0] + off, v);
        st_sys_u4(p.peer_buf[1] + off + p.lane_stride_u4, v);
        st_sys_u4(p.peer_buf[2] + off + 2 * p.lane_stride_u4, v);
        #pragma unroll
        for (int st = 0; st < 4; ++st) {
            #pragma unroll
            for (int c = 0; c < 6; ++c) w[st][c] = ld_global_nc_f4(fn[c] + st * kHidden + h_base_w + lane * 4);
        }
    }
    if constexpr (kPush) cluster_wait_acquire();
    uint32_t step_t = 0;
    if constexpr (kOpt) {
        if (tail_cta && tid == 224) step_t = ld_acquire_gpu_u32(p.row_steps + tb + cr);
    }
#endif  // GLM53_C1_TP
    // Row of this warp's AR (warp r) / deferred finalize (warp 4 + r).
    const int r_w = (warp < kRpc) ? warp : ((warp >= 4 && warp < 4 + kRpc) ? warp - 4 : -1);
#if GLM53_C1_TP == 0
    const bool w_valid = r_w >= 0 && (kFull || (tb + r_w) < p.M);
#else
    const bool w_valid = r_w >= 0 && (tb + r_w) < p.M;
#endif  // GLM53_C1_TP
    if (w_valid && warp >= 4 && p.comb_in_raw) {
        const int t = tb + r_w;
        const float craw = p.prev_comb[static_cast<int64_t>(t) * 16 + (lane & 15)];
#if GLM53_C1_TP == 0
        const float cfin = kOpt ? tp4_sinkhorn<kSinkhornIters>(craw, p.hc_eps)
                                : sinkhorn_tail_16lane<kSinkhornIters>(craw, p.hc_eps);
#else
        const float cfin = sinkhorn_tail_16lane<kSinkhornIters>(craw, p.hc_eps);
#endif  // GLM53_C1_TP
        if (lane < 16) smem_comb[r_w][lane] = cfin;
#if GLM53_C1_TP == 0
        if constexpr (kOpt) asm volatile("barrier.cta.arrive %0, 64;" :: "r"(2 + r_w) : "memory");
        else asm volatile("bar.arrive %0, 64;" :: "r"(2 + r_w) : "memory");
#else
        asm volatile("bar.arrive %0, 64;" :: "r"(2 + r_w) : "memory");
#endif  // GLM53_C1_TP
    }
    if (w_valid && warp < 4) {
        const int t = tb + r_w;
        const bool xfirst = (cl_flags & 512) != 0;
#if GLM53_C1_TP == 0
        const uint32_t step = xfirst ? pre_step : ld_acquire_gpu_u32(p.row_steps + t);
        const uint32_t dest = static_cast<uint32_t>(r_w);
        cluster_ar_row<kWorldSize, kDeferredMode, kOpt>(
            p, t, cr, lane, step, 2 + r_w, smem_r[r_w], smem_part[r_w], smem_comb[r_w], xfirst,
            kPush ? mapa_shared_cluster(smem_addr_u32(recv_r), dest) : 0,
            kPush ? mapa_shared_cluster(smem_addr_u32(recv_p), dest) : 0,
            kPush ? mapa_shared_cluster(mb, dest) : 0, pre_local);
#else
        const uint32_t step = xfirst ? 0u : ld_acquire_gpu_u32(p.row_steps + t);
        cluster_ar_row<kWorldSize, kDeferredMode>(p, t, cr, lane, step, 2 + r_w, smem_r[r_w], smem_part[r_w],
                                                  smem_comb[r_w], xfirst);
#endif  // GLM53_C1_TP
    }
    // The tail row's step, read before cluster barrier #1 like every other CTA's read.
#if GLM53_C1_TP == 0
    if constexpr (!kOpt) step_t = tail_cta ? ld_acquire_gpu_u32(p.row_steps + tb + cr) : 0u;
#else
    const uint32_t step_t = tail_cta ? ld_acquire_gpu_u32(p.row_steps + tb + cr) : 0u;
#endif  // GLM53_C1_TP
    __syncthreads();

#if GLM53_C1_TP == 0
    float direct_scale = 0.0f, direct_bias = 0.0f;
    if constexpr (kFull) {
        if (tail_cta && warp == 0) {
            direct_scale = __ldg(p.hc_scale + (lane < 4 ? 0 : lane < 8 ? 1 : 2));
            direct_bias = __ldg(p.hc_base + (lane < 24 ? lane : 0));
        }
    }
#endif  // GLM53_C1_TP
    // ---- hc_fn dot per row (KERNEL 3 Phase 1b), same hc_fn registers for every row.
    #pragma unroll
    for (int rr = 0; rr < kRpc; ++rr) {
#if GLM53_C1_TP == 0
        if (!kFull && tb + rr >= p.M) break;
#else
        if (tb + rr >= p.M) break;
#endif  // GLM53_C1_TP
        float acc[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (int st = 0; st < 4; ++st) {
            const uint2 ru = *reinterpret_cast<const uint2*>(&smem_r[rr][st][sub * 128 + lane * 4]);
            const __nv_bfloat162* rp = reinterpret_cast<const __nv_bfloat162*>(&ru);
            const float2 f0 = __bfloat1622float2(rp[0]);
            const float2 f1 = __bfloat1622float2(rp[1]);
            #pragma unroll
            for (int c = 0; c < 6; ++c) {
                acc[c] = __fmaf_rn(w[st][c].x, f0.x,
                         __fmaf_rn(w[st][c].y, f0.y,
                         __fmaf_rn(w[st][c].z, f1.x,
                         __fmaf_rn(w[st][c].w, f1.y, acc[c]))));
            }
        }
        #pragma unroll
        for (int c = 0; c < 6; ++c) {
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                acc[c] = __fadd_rn(acc[c], __shfl_xor_sync(0xffffffffu, acc[c], off));
            }
        }
#if GLM53_C1_TP == 0
        if constexpr (kPush) {
            // The butterfly has already broadcast each channel total.
            float pv = acc[0];
            #pragma unroll
            for (int c = 1; c < 6; ++c) pv = (lane == c) ? acc[c] : pv;
            if (lane < 6) {
                const uint32_t dst = mapa_shared_cluster(smem_addr_u32(recv_p), rr);
                const int offset = (cr * kClSub + sub) * 32 + wq + lane * 4;
                st_async_f32(dst + offset * 4u, pv, mapa_shared_cluster(mb, rr));
            }
        } else if (lane == 0) {
#else
        if (lane == 0) {
#endif  // GLM53_C1_TP
            #pragma unroll
            for (int c = 0; c < 6; ++c) smem_part[rr][sub][wq + c * 4] = acc[c];
        }
    }

#if GLM53_C1_TP == 0
    if constexpr (kPush) {
        if (tail_cta) {
            PollDeadline dl;
            while (!mbar_try_wait_cluster(mb, 0u)) {
                if (dl.expired(p.deadline_ns)) __trap();
            }
        }
    } else {
        cluster_arrive_release();
        cluster_wait_acquire();
    }
#else
    // ---- Cluster barrier #1.
    cluster_arrive_release();
    cluster_wait_acquire();
#endif  // GLM53_C1_TP
    if (!tail_cta) {
        cluster_arrive_release();
        cluster_wait_acquire();
        return;
    }

    // ---- Tail of row t = tb + cr (KERNEL 3's CTA-0 tail, fed from row cr's DSMEM slices).
    const int t = tb + cr;
#if GLM53_C1_TP == 0
    // Every exchange warp has consumed its row counter before publishing
    // that row. The next launch waits for this grid before reading counters.
    if constexpr (kOpt) {
        if (tid == 224) st_relaxed_gpu_u32(p.row_steps + t, step_t + 1u);
    }
    if constexpr (kPush) cluster_arrive_relaxed();
#endif  // GLM53_C1_TP
    const uint32_t part_addr = smem_addr_u32(&smem_part[cr][0][0]);
    const uint32_t r_addr = smem_addr_u32(&smem_r[cr][0][0]);
    uint4 r0[4], r1[4], r2[4], r3[4];
#if GLM53_C1_TP == 0
    float direct_mix = 0.0f;
#endif  // GLM53_C1_TP
    if (warp == 0) {
        const int ch = (lane < kChannels) ? lane : 0;
        float v[32];
        #pragma unroll
        for (int sp = 0; sp < 32; ++sp) {
#if GLM53_C1_TP == 0
            v[sp] = kPush ? recv_p[sp * 32 + ch] : ld_dsmem_f32(mapa_shared_cluster(
#else
            v[sp] = ld_dsmem_f32(mapa_shared_cluster(
#endif  // GLM53_C1_TP
                part_addr + static_cast<uint32_t>(((sp & 1) * 32 + ch) * 4), static_cast<uint32_t>(sp >> 1)));
        }
        float sum_v = 0.0f;
        #pragma unroll
        for (int sp = 0; sp < 32; ++sp) sum_v = __fadd_rn(sum_v, v[sp]);
#if GLM53_C1_TP == 0
        if constexpr (kFull) {
            direct_mix = sum_v;
        } else {
            smem_mix[lane] = sum_v;
            __syncwarp();
        }
    }
    if constexpr (kWide) {
        #pragma unroll
        for (int jj = 0; jj < 2; ++jj) {
            const int vid = (tid & 127) + ((tid >> 7) * 2 + jj) * 128;
            const int rb = (vid >> 5) * 4 * 32 + (vid & 31);
            r0[jj] = recv_r[rb + 0 * 32];
            r1[jj] = recv_r[rb + 1 * 32];
            r2[jj] = recv_r[rb + 2 * 32];
            r3[jj] = recv_r[rb + 3 * 32];
        }
    } else if (tid < 128) {
#else
        smem_mix[lane] = sum_v;
        __syncwarp();
    }
    if (tid < 128) {
#endif  // GLM53_C1_TP
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int vid = tid + j * 128;
            const uint32_t owner = static_cast<uint32_t>(vid >> 5);
            const uint32_t loc_b = static_cast<uint32_t>((vid & 31) * 16);
            const uint32_t base = mapa_shared_cluster(r_addr, owner);
#if GLM53_C1_TP == 0
            r0[j] = kPush ? recv_r[(owner * 4 + 0) * 32 + lane] : ld_dsmem_u4(base + 0 * kClSlice * 2 + loc_b);
            r1[j] = kPush ? recv_r[(owner * 4 + 1) * 32 + lane] : ld_dsmem_u4(base + 1 * kClSlice * 2 + loc_b);
            r2[j] = kPush ? recv_r[(owner * 4 + 2) * 32 + lane] : ld_dsmem_u4(base + 2 * kClSlice * 2 + loc_b);
            r3[j] = kPush ? recv_r[(owner * 4 + 3) * 32 + lane] : ld_dsmem_u4(base + 3 * kClSlice * 2 + loc_b);
#else
            r0[j] = ld_dsmem_u4(base + 0 * kClSlice * 2 + loc_b);
            r1[j] = ld_dsmem_u4(base + 1 * kClSlice * 2 + loc_b);
            r2[j] = ld_dsmem_u4(base + 2 * kClSlice * 2 + loc_b);
            r3[j] = ld_dsmem_u4(base + 3 * kClSlice * 2 + loc_b);
#endif  // GLM53_C1_TP
        }
    }
    if (warp == 0) {
        float pre;
#if GLM53_C1_TP == 0
        if constexpr (kFull) {
            // Lanes 0..3 produce pre, 4..7 post, 8..23 the raw logits.
            // All lanes take the square sum directly from lane 24.
            constexpr float kInvK = 1.0f / static_cast<float>(kDimK);
            constexpr float kNegLog2e = -1.44269502162933349609375f;
            const float sq = __shfl_sync(0xffffffffu, direct_mix, 24);
            const float inv = div_full(1.0f, sqrt_approx_ftz(fma_rn(kInvK, sq, p.rms_eps)));
            const float x = fma_rn(mul_f32(direct_mix, inv), direct_scale, direct_bias);
            const float sig = div_full(1.0f, add_f32(ex2_approx(mul_f32(x, kNegLog2e)), 1.0f));
            pre = add_f32(sig, p.hc_eps);
            if (lane >= 4 && lane < 8) {
                p.next_post[static_cast<int64_t>(t) * 4 + lane - 4] = mul_f32(sig, p.hc_post_mult);
            }
            if (lane >= 8 && lane < 24) {
                p.next_comb[static_cast<int64_t>(t) * 16 + lane - 8] = x;
            }
        } else if (p.comb_out_raw) {
#else
        if (p.comb_out_raw) {
#endif  // GLM53_C1_TP
            float post_v, c_v;
            pre = mhc_head_16lane(lane & 15, smem_mix, p.hc_scale, p.hc_base, p.rms_eps, p.hc_eps,
                                  p.hc_post_mult, post_v, c_v);
            if (lane < 16) {
                if (lane < 4) p.next_post[static_cast<int64_t>(t) * 4 + lane] = post_v;
                p.next_comb[static_cast<int64_t>(t) * 16 + lane] = c_v;
            }
        } else if (fast_sinkhorn) {
            pre = sinkhorn_4lane_core<kSinkhornIters>(
                lane & 3, smem_mix, p.hc_scale, p.hc_base, t, (lane < 4), p.next_post, p.next_comb,
                p.rms_eps, p.hc_eps, p.hc_post_mult);
        } else {
            pre = sinkhorn_16lane_core<kSinkhornIters>(
                lane & 15, smem_mix, p.hc_scale, p.hc_base, t, (lane < 16), p.next_post, p.next_comb,
                p.rms_eps, p.hc_eps, p.hc_post_mult);
        }
        if (lane < 4) smem_pre[lane] = pre;
    }
    __syncthreads();

#if GLM53_C1_TP == 0
    if constexpr (kWide) {
        // The post-dot CTA barrier retires every local smem_r read. All
        // cross-CTA reads use the disjoint push buffer, so these 4096 bytes
        // can stage the high half of the ordered RMS sum.
        static_assert(kRpc >= 2);
        uint4* smem_hi = reinterpret_cast<uint4*>(&smem_r[0][0][0]);
        // H106 T256: thread tl (< 128) holds vids j = 0, 1 of the served thread tl, thread tl + 128 its j = 2, 3.
        const float q0 = smem_pre[0], q1 = smem_pre[1], q2 = smem_pre[2], q3 = smem_pre[3];
        const int tl = tid & 127;
        const bool hi = tid >= 128;
        float vh[2][8];
        uint4 hb[2];
        float ssq = 0.0f;
        #pragma unroll
        for (int jj = 0; jj < 2; ++jj) {
            const __nv_bfloat162* b0 = reinterpret_cast<const __nv_bfloat162*>(&r0[jj]);
            const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(&r1[jj]);
            const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&r2[jj]);
            const __nv_bfloat162* b3 = reinterpret_cast<const __nv_bfloat162*>(&r3[jj]);
            __nv_bfloat162* hp = reinterpret_cast<__nv_bfloat162*>(&hb[jj]);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float2 f0 = __bfloat1622float2(b0[k]);
                const float2 f1 = __bfloat1622float2(b1[k]);
                const float2 f2 = __bfloat1622float2(b2[k]);
                const float2 f3 = __bfloat1622float2(b3[k]);
                float cx = __fmaf_rn(q3, f3.x, __fmaf_rn(q2, f2.x, __fmaf_rn(q1, f1.x, __fmul_rn(q0, f0.x))));
                float cy = __fmaf_rn(q3, f3.y, __fmaf_rn(q2, f2.y, __fmaf_rn(q1, f1.y, __fmul_rn(q0, f0.y))));
                const __nv_bfloat162 cb = __floats2bfloat162_rn(cx, cy);
                hp[k] = cb;
                const float2 crr = __bfloat1622float2(cb);
                vh[jj][2 * k]     = crr.x;
                vh[jj][2 * k + 1] = crr.y;
                ssq = __fmaf_rn(crr.x, crr.x, ssq);
                ssq = __fmaf_rn(crr.y, crr.y, ssq);
            }
        }
        if (hi) {
            smem_hi[tl * 2 + 0] = hb[0];
            smem_hi[tl * 2 + 1] = hb[1];
            asm volatile("barrier.cta.arrive 7, 256;" ::: "memory");
        } else {
            asm volatile("barrier.cta.sync 7, 256;" ::: "memory");
            #pragma unroll
            for (int jj = 0; jj < 2; ++jj) {
                const uint4 u = smem_hi[tl * 2 + jj];
                const __nv_bfloat162* hp = reinterpret_cast<const __nv_bfloat162*>(&u);
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const float2 crr = __bfloat1622float2(hp[k]);
                    ssq = __fmaf_rn(crr.x, crr.x, ssq);
                    ssq = __fmaf_rn(crr.y, crr.y, ssq);
                }
            }
        }
        if (!hi) {
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) ssq = __fadd_rn(ssq, __shfl_xor_sync(0xffffffffu, ssq, off));
            if (lane == 0) smem_nsq[warp] = ssq;
        }
        __syncthreads();
        {
            float total = __fadd_rn(__fadd_rn(smem_nsq[0], smem_nsq[1]), __fadd_rn(smem_nsq[2], smem_nsq[3]));
            float mean, inv_rms;
            asm("div.full.f32 %0, %1, %2;" : "=f"(mean) : "f"(total), "f"(4096.0f));
            asm("add.f32 %0, %1, %2;" : "=f"(mean) : "f"(mean), "f"(p.norm_eps));
            asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(inv_rms) : "f"(mean));
            __nv_bfloat16* y_row = p.x_normed + static_cast<int64_t>(t) * kHidden;
            #pragma unroll
            for (int jj = 0; jj < 2; ++jj) {
                const int vid = tl + ((tid >> 7) * 2 + jj) * 128;
                const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&nw[jj]);
                uint4 out_u;
                __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&out_u);
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const float2 wf = __bfloat1622float2(wp[k]);
                    op[k] = __floats2bfloat162_rn(
                        __fmul_rn(__fmul_rn(vh[jj][2 * k],     inv_rms), wf.x),
                        __fmul_rn(__fmul_rn(vh[jj][2 * k + 1], inv_rms), wf.y));
                }
                *reinterpret_cast<uint4*>(y_row + vid * 8) = out_u;
            }
        }
    } else {
#endif  // GLM53_C1_TP
    const float p0 = smem_pre[0], p1 = smem_pre[1], p2 = smem_pre[2], p3 = smem_pre[3];
    float val[4][8];
    float sum_sq = 0.0f;
    if (tid < 128) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const __nv_bfloat162* b0 = reinterpret_cast<const __nv_bfloat162*>(&r0[j]);
            const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(&r1[j]);
            const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&r2[j]);
            const __nv_bfloat162* b3 = reinterpret_cast<const __nv_bfloat162*>(&r3[j]);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float2 f0 = __bfloat1622float2(b0[k]);
                const float2 f1 = __bfloat1622float2(b1[k]);
                const float2 f2 = __bfloat1622float2(b2[k]);
                const float2 f3 = __bfloat1622float2(b3[k]);
                float cx = __fmaf_rn(p3, f3.x, __fmaf_rn(p2, f2.x, __fmaf_rn(p1, f1.x, __fmul_rn(p0, f0.x))));
                float cy = __fmaf_rn(p3, f3.y, __fmaf_rn(p2, f2.y, __fmaf_rn(p1, f1.y, __fmul_rn(p0, f0.y))));
                const float2 crr = __bfloat1622float2(__floats2bfloat162_rn(cx, cy));
                val[j][2 * k]     = crr.x;
                val[j][2 * k + 1] = crr.y;
                sum_sq = __fmaf_rn(crr.x, crr.x, sum_sq);
                sum_sq = __fmaf_rn(crr.y, crr.y, sum_sq);
            }
        }
    }
#if GLM53_C1_TP == 0
    if constexpr (!kPush) cluster_arrive_release();
#else
    cluster_arrive_release();
#endif  // GLM53_C1_TP

    if (tid < 128) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            sum_sq = __fadd_rn(sum_sq, __shfl_xor_sync(0xffffffffu, sum_sq, off));
        }
        if (lane == 0) smem_nsq[warp] = sum_sq;
    }
    __syncthreads();

    if (tid < 128) {
        float total = __fadd_rn(__fadd_rn(smem_nsq[0], smem_nsq[1]), __fadd_rn(smem_nsq[2], smem_nsq[3]));
        float mean, inv_rms;
        asm("div.full.f32 %0, %1, %2;" : "=f"(mean) : "f"(total), "f"(4096.0f));
        asm("add.f32 %0, %1, %2;" : "=f"(mean) : "f"(mean), "f"(p.norm_eps));
        asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(inv_rms) : "f"(mean));

        __nv_bfloat16* y_row = p.x_normed + static_cast<int64_t>(t) * kHidden;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int vid = tid + j * 128;
            const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&nw[j]);
            uint4 out_u;
            __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&out_u);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float2 wf = __bfloat1622float2(wp[k]);
                op[k] = __floats2bfloat162_rn(
                    __fmul_rn(__fmul_rn(val[j][2 * k],     inv_rms), wf.x),
                    __fmul_rn(__fmul_rn(val[j][2 * k + 1], inv_rms), wf.y));
            }
            *reinterpret_cast<uint4*>(y_row + vid * 8) = out_u;
        }
    }

#if GLM53_C1_TP == 0
    }
    if constexpr (!kOpt) {
        __syncthreads();
        if (tid == 0) st_release_gpu_u32(p.row_steps + t, step_t + 1u);
#else
    __syncthreads();
    if (tid == 0) {
        // Every CTA's AR warp for row t read row_steps[t] before cluster barrier #1.
        st_release_gpu_u32(p.row_steps + t, step_t + 1u);
#endif  // GLM53_C1_TP
    }
    if (!early_trigger) pdl_trigger();
    cluster_wait_acquire();
}

#if GLM53_C1_TP == 0
template <int kWorldSize, int kDeferredMode, int kRpc, int kOpt = 0>
#else
template <int kWorldSize, int kDeferredMode, int kRpc>
#endif  // GLM53_C1_TP
inline cudaError_t launch_cluster_rpc_impl(const OneshotArMhcParams& p, int flags, cudaStream_t stream) {
#if GLM53_C1_TP == 0
    auto kern = oneshot_ar_mhc_cluster_rpc_kernel<kWorldSize, 20, kDeferredMode, kRpc, kOpt>;
#else
    auto kern = oneshot_ar_mhc_cluster_rpc_kernel<kWorldSize, 20, kDeferredMode, kRpc>;
#endif  // GLM53_C1_TP
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3(kClCtas, (p.M + kRpc - 1) / kRpc, 1);
    cfg.blockDim = dim3(kClThreads, 1, 1);
    cfg.dynamicSmemBytes = 0;
    cfg.stream = stream;
    cudaLaunchAttribute attr[2];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    attr[1].id = cudaLaunchAttributeClusterDimension;
    attr[1].val.clusterDim.x = kClCtas;
    attr[1].val.clusterDim.y = 1;
    attr[1].val.clusterDim.z = 1;
    cfg.attrs = attr;
    cfg.numAttrs = 2;
    return cudaLaunchKernelEx(&cfg, kern, p, flags);
}

// flags: bit0 fast (4-lane) Sinkhorn, bit1 early PDL trigger. rpc in 2..4.
inline cudaError_t launch_oneshot_ar_mhc_cluster_rpc(
    const OneshotArMhcParams& p, int world_size, int flags, int rpc, cudaStream_t stream, int deferred_mode) {
#define CLR_R(W, D)                                                                       \
    switch (rpc) {                                                                        \
        case 2: return launch_cluster_rpc_impl<W, D, 2>(p, flags, stream);                \
        case 3: return launch_cluster_rpc_impl<W, D, 3>(p, flags, stream);                \
        case 4: return launch_cluster_rpc_impl<W, D, 4>(p, flags, stream);                \
        default: return cudaErrorInvalidValue;                                            \
    }
#define CLR_W(W)                                                                          \
    if (world_size == W) {                                                                \
        if (deferred_mode == 2) { CLR_R(W, 2) }                                           \
        else if (deferred_mode == 1) { CLR_R(W, 1) }                                      \
        else { CLR_R(W, 0) }                                                              \
    }
#if GLM53_C1_TP == 0
    if (world_size == 4 && (flags & 514) == 514 && p.hc_eps >= 1.e-6f && p.hc_eps <= 1.e-3f) {
        if (((flags >> 20) & 3) == 2) {
            if (p.comb_out_raw && p.M == 6 * rpc && (flags & (1 << 17))) {
                if (deferred_mode == 0 && rpc == 2) return launch_cluster_rpc_impl<4, 0, 2, 13>(p, flags, stream);
                if (deferred_mode == 2 && rpc == 2) return launch_cluster_rpc_impl<4, 2, 2, 13>(p, flags, stream);
                if (deferred_mode == 0 && rpc == 3) return launch_cluster_rpc_impl<4, 0, 3, 13>(p, flags, stream);
                if (deferred_mode == 2 && rpc == 3) return launch_cluster_rpc_impl<4, 2, 3, 13>(p, flags, stream);
                if (deferred_mode == 0 && rpc == 4) return launch_cluster_rpc_impl<4, 0, 4, 13>(p, flags, stream);
                if (deferred_mode == 2 && rpc == 4) return launch_cluster_rpc_impl<4, 2, 4, 13>(p, flags, stream);
            }
            if (deferred_mode == 0) {
                if (rpc == 2) return launch_cluster_rpc_impl<4, 0, 2, 2>(p, flags, stream);
                if (rpc == 3) return launch_cluster_rpc_impl<4, 0, 3, 2>(p, flags, stream);
                if (rpc == 4) return launch_cluster_rpc_impl<4, 0, 4, 2>(p, flags, stream);
            }
            if (deferred_mode == 2) {
                if (rpc == 2) return launch_cluster_rpc_impl<4, 2, 2, 2>(p, flags, stream);
                if (rpc == 3) return launch_cluster_rpc_impl<4, 2, 3, 2>(p, flags, stream);
                if (rpc == 4) return launch_cluster_rpc_impl<4, 2, 4, 2>(p, flags, stream);
            }
        }
    }
#endif  // GLM53_C1_TP
    CLR_W(2)
    CLR_W(4)
    CLR_W(8)
#undef CLR_W
#undef CLR_R
    return cudaErrorInvalidValue;
}

template <int W, int D>
inline cudaError_t set_cluster_rpc_attr_wd() {
    cudaError_t e;
#if GLM53_C1_TP == 0
    if constexpr (W == 4 && D != 1) {
        if ((e = cudaFuncSetAttribute(oneshot_ar_mhc_cluster_rpc_kernel<4, 20, D, 2, 13>,
                                      cudaFuncAttributeNonPortableClusterSizeAllowed, 1)) != cudaSuccess) return e;
        if ((e = cudaFuncSetAttribute(oneshot_ar_mhc_cluster_rpc_kernel<4, 20, D, 3, 13>,
                                      cudaFuncAttributeNonPortableClusterSizeAllowed, 1)) != cudaSuccess) return e;
        if ((e = cudaFuncSetAttribute(oneshot_ar_mhc_cluster_rpc_kernel<4, 20, D, 4, 13>,
                                      cudaFuncAttributeNonPortableClusterSizeAllowed, 1)) != cudaSuccess) return e;
        if ((e = cudaFuncSetAttribute(oneshot_ar_mhc_cluster_rpc_kernel<4, 20, D, 2, 2>,
                                      cudaFuncAttributeNonPortableClusterSizeAllowed, 1)) != cudaSuccess) return e;
        if ((e = cudaFuncSetAttribute(oneshot_ar_mhc_cluster_rpc_kernel<4, 20, D, 3, 2>,
                                      cudaFuncAttributeNonPortableClusterSizeAllowed, 1)) != cudaSuccess) return e;
        if ((e = cudaFuncSetAttribute(oneshot_ar_mhc_cluster_rpc_kernel<4, 20, D, 4, 2>,
                                      cudaFuncAttributeNonPortableClusterSizeAllowed, 1)) != cudaSuccess) return e;
    }
#endif  // GLM53_C1_TP
    if ((e = cudaFuncSetAttribute(oneshot_ar_mhc_cluster_rpc_kernel<W, 20, D, 2>,
                                  cudaFuncAttributeNonPortableClusterSizeAllowed, 1)) != cudaSuccess) return e;
    if ((e = cudaFuncSetAttribute(oneshot_ar_mhc_cluster_rpc_kernel<W, 20, D, 3>,
                                  cudaFuncAttributeNonPortableClusterSizeAllowed, 1)) != cudaSuccess) return e;
    return cudaFuncSetAttribute(oneshot_ar_mhc_cluster_rpc_kernel<W, 20, D, 4>,
                                cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
}

// Sets the cluster attribute on every RPC instantiation (OUTSIDE graph capture); returns the max active
// 16-CTA clusters of the heaviest instantiation (RPC 4, mode 1), 0 => the RPC path is unusable.
#if GLM53_C1_TP == 0
inline int prepare_cluster_rpc_path(int world_size, int flags = 0) {
#else
inline int prepare_cluster_rpc_path(int world_size) {
#endif  // GLM53_C1_TP
    // H95: TP8 RPC kernel (W=8 ring branch in cluster_ar_row).
    cudaError_t e = (world_size == 2)
        ? ((set_cluster_rpc_attr_wd<2, 0>() == cudaSuccess && set_cluster_rpc_attr_wd<2, 1>() == cudaSuccess)
               ? set_cluster_rpc_attr_wd<2, 2>() : cudaErrorInvalidValue)
        : (world_size == 8)
        ? ((set_cluster_rpc_attr_wd<8, 0>() == cudaSuccess && set_cluster_rpc_attr_wd<8, 1>() == cudaSuccess)
               ? set_cluster_rpc_attr_wd<8, 2>() : cudaErrorInvalidValue)
        : ((set_cluster_rpc_attr_wd<4, 0>() == cudaSuccess && set_cluster_rpc_attr_wd<4, 1>() == cudaSuccess)
               ? set_cluster_rpc_attr_wd<4, 2>() : cudaErrorInvalidValue);
    if (e != cudaSuccess) {
        cudaGetLastError();
        return 0;
    }
    int best = 1 << 30;
#if GLM53_C1_TP == 0
    // Include all enabled TP4 specializations in the co-residency check.
    const bool extra = (world_size == 4 && ((flags >> 20) & 3) == 2);
    for (int which = 0; which < (extra ? 15 : 3); ++which) {
#else
    for (int which = 0; which < 3; ++which) {
#endif  // GLM53_C1_TP
        auto kern = (world_size == 2)
            ? (which == 0 ? oneshot_ar_mhc_cluster_rpc_kernel<2, 20, 1, 4>
                          : (which == 1 ? oneshot_ar_mhc_cluster_rpc_kernel<2, 20, 2, 4>
                                        : oneshot_ar_mhc_cluster_rpc_kernel<2, 20, 0, 4>))
            : (world_size == 8)
            ? (which == 0 ? oneshot_ar_mhc_cluster_rpc_kernel<8, 20, 1, 4>
                          : (which == 1 ? oneshot_ar_mhc_cluster_rpc_kernel<8, 20, 2, 4>
                                        : oneshot_ar_mhc_cluster_rpc_kernel<8, 20, 0, 4>))
            : (which == 0 ? oneshot_ar_mhc_cluster_rpc_kernel<4, 20, 1, 4>
                          : (which == 1 ? oneshot_ar_mhc_cluster_rpc_kernel<4, 20, 2, 4>
                                        : oneshot_ar_mhc_cluster_rpc_kernel<4, 20, 0, 4>));
#if GLM53_C1_TP == 0
        if (extra && which >= 3) {
            switch (which) {
                case 3: kern = oneshot_ar_mhc_cluster_rpc_kernel<4, 20, 0, 2, 2>; break;
                case 4: kern = oneshot_ar_mhc_cluster_rpc_kernel<4, 20, 0, 3, 2>; break;
                case 5: kern = oneshot_ar_mhc_cluster_rpc_kernel<4, 20, 0, 4, 2>; break;
                case 6: kern = oneshot_ar_mhc_cluster_rpc_kernel<4, 20, 2, 2, 2>; break;
                case 7: kern = oneshot_ar_mhc_cluster_rpc_kernel<4, 20, 2, 3, 2>; break;
                case 8: kern = oneshot_ar_mhc_cluster_rpc_kernel<4, 20, 2, 4, 2>; break;
                case 9: kern = oneshot_ar_mhc_cluster_rpc_kernel<4, 20, 0, 2, 13>; break;
                case 10: kern = oneshot_ar_mhc_cluster_rpc_kernel<4, 20, 2, 2, 13>; break;
                case 11: kern = oneshot_ar_mhc_cluster_rpc_kernel<4, 20, 0, 3, 13>; break;
                case 12: kern = oneshot_ar_mhc_cluster_rpc_kernel<4, 20, 2, 3, 13>; break;
                case 13: kern = oneshot_ar_mhc_cluster_rpc_kernel<4, 20, 0, 4, 13>; break;
                case 14: kern = oneshot_ar_mhc_cluster_rpc_kernel<4, 20, 2, 4, 13>; break;
            }
        }
#endif  // GLM53_C1_TP
        cudaLaunchConfig_t cfg{};
        cfg.gridDim = dim3(kClCtas, 8, 1);
        cfg.blockDim = dim3(kClThreads, 1, 1);
        cudaLaunchAttribute attr[1];
        attr[0].id = cudaLaunchAttributeClusterDimension;
        attr[0].val.clusterDim.x = kClCtas;
        attr[0].val.clusterDim.y = 1;
        attr[0].val.clusterDim.z = 1;
        cfg.attrs = attr;
        cfg.numAttrs = 1;
        int n = 0;
        if (cudaOccupancyMaxActiveClusters(&n, kern, &cfg) != cudaSuccess) {
            cudaGetLastError();
            return 0;
        }
        best = n < best ? n : best;
    }
    return best;
}


}  // namespace oneshot_ar_mhc
