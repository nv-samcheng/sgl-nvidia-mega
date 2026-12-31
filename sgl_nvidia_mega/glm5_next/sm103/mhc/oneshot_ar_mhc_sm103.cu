// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// PyTorch C++/CUDA extension for fused 1-shot rotating-sentinel AR + mHC Boundary & AR + RMSNorm
// with IPC P2P ring handle setup on GB300 SM103 (TP2 & TP4).

#include <ATen/cuda/CUDAContext.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <torch/extension.h>

#include <cstdint>
#include <cstdlib>
#include <vector>

#include "oneshot_ar_mhc_sm103.cuh"

namespace {

inline int pick_splits_k_oneshot(int M) {
    if (M <= 8)  return 32;
    if (M <= 16) return 16;
    if (M <= 32) return 8;
    return 4;
}

// ---- opt/ar-mhc: cluster AR+mHC path (KERNEL 3). Default OFF.
//   SGLANG_NVIDIA_MEGA_ARMHC_CLUSTER=1        enable (needs PDL on; M <= max_m below)
//   SGLANG_NVIDIA_MEGA_ARMHC_FAST_SINKHORN=1  4-lane Sinkhorn (bit-identical; measured ~0.4 us SLOWER: 4x MUFU), default 0
//   SGLANG_NVIDIA_MEGA_ARMHC_EARLY_PDL=1      launch_dependents right after the PDL wait (default 0)
//   SGLANG_NVIDIA_MEGA_ARMHC_CLUSTER_MAX_M=8  largest M routed to the cluster path (default 8, and never above
//                                              the co-resident 16-CTA cluster count, 7 on GB300;
//                                              bit-identical to KERNEL 1 there; above 8 KERNEL 1
//                                              uses splits_k 16/8 and the dot partial order differs)
//   SGLANG_NVIDIA_MEGA_ARMHC_CLUSTER_RPC_MAX_M=0  (H35) largest M routed to the multi-row cluster kernel
//                                              (KERNEL 3R, RPC = ceil(M / co-resident clusters) rows per cluster,
//                                              2..4) when M is above the RPC=1 limit; 0 = off. Bit-identical to
//                                              KERNEL 3 run on <= 7-row pieces (not to KERNEL 1 above M = 8).
// set_ar_mhc_cluster_mode() overrides the env at runtime (benchmarks / A-B in one process).
struct ClusterMode {
    bool init = false;
    int enabled = 0;
    int flags = 0;      // bit0 fast (4-lane) Sinkhorn, bit1 early PDL trigger
    int max_m = 8;
    int prepared_ws = 0;  // world size whose instantiations got their cluster attribute
    int max_active = 0;
    int rpc_max_m = 0;     // H35: multi-row cluster kernel ceiling (0 = off)
    int max_active_rpc = 0;
    int max_active_ws = 0;  // H48: co-resident clusters of the WS (<= 128 regs) kernel
};
static ClusterMode g_cl;

static int env_int(const char* name, int dflt) {
    const char* v = std::getenv(name);
    if (v == nullptr || *v == '\0') return dflt;
    return std::atoi(v);
}

static void cluster_mode_init() {
    if (g_cl.init) return;
    g_cl.init = true;
    g_cl.enabled = env_int("SGLANG_NVIDIA_MEGA_ARMHC_CLUSTER", 0);
    const int fast = env_int("SGLANG_NVIDIA_MEGA_ARMHC_FAST_SINKHORN", 0);
    const int early = env_int("SGLANG_NVIDIA_MEGA_ARMHC_EARLY_PDL", 0);
    // H41: SGLANG_NVIDIA_MEGA_ARMHC_PUSH_TAIL=1 (bit-identical DSMEM push tail) or =2 (SPREAD tail: combine +
    // RMSNorm spread over the cluster; RMSNorm sum-of-squares order differs, Q2). Default 0 (off). RPC=1 only.
    const int push = env_int("SGLANG_NVIDIA_MEGA_ARMHC_PUSH_TAIL", 0);
    // H41: SGLANG_NVIDIA_MEGA_ARMHC_LOWREG=1 caps the RPC=1 cluster kernel at 128 regs (needs EARLY_PDL=1; tails 0/1).
    const int lowreg = env_int("SGLANG_NVIDIA_MEGA_ARMHC_LOWREG", 0);
    // H48: SGLANG_NVIDIA_MEGA_ARMHC_LOWREG=2 = warp-specialized PUSH tail at <= 128 regs, no spill (needs
    // EARLY_PDL=1 and PUSH_TAIL=1; bit-identical to PUSH_TAIL=1). Its co-resident cluster count (up to 2 CTAs
    // per SM) also bounds the RPC=1 M (CLUSTER_MAX_M may then go above 7).
    // H48: SGLANG_NVIDIA_MEGA_ARMHC_XFIRST=1: PUSH tail with the local-partial loads issued before the row_steps
    // acquire load (needs PUSH_TAIL=1 + EARLY_PDL=1; bit-identical).
    const int xfirst = env_int("SGLANG_NVIDIA_MEGA_ARMHC_XFIRST", 0);
    g_cl.flags = (fast ? 1 : 0) | (early ? 2 : 0) | (push == 1 ? 4 : 0) | (push == 2 ? 8 : 0) | (lowreg == 1 ? 16 : 0) |
                 (lowreg == 2 ? 32 : 0) | (xfirst ? 512 : 0);
    // H106: SGLANG_NVIDIA_MEGA_ARMHC_PARALLEL_TAIL=1 turns on all four post-exchange options (option 15) of the PUSH +
    // XFIRST + early-PDL kernel (bit-identical; flags bits 10-13). Default 0 (off). Ignored unless PUSH_TAIL=1,
    // XFIRST=1, EARLY_PDL=1.
    const int h106 = env_int("SGLANG_NVIDIA_MEGA_ARMHC_PARALLEL_TAIL", 0) ? 15 : 0;
    if (h106 && (g_cl.flags & 518) == 518 && !(g_cl.flags & 32)) g_cl.flags |= h106 << 10;
    if (env_int("SGLANG_NVIDIA_MEGAKERNEL_TP4_MHC_PIPE", 0) == 1)
        g_cl.flags |= 1 << 14;
    if (env_int("SGLANG_NVIDIA_MEGA_TP4_MHC_RELAY", 0) == 1) g_cl.flags |= 1 << 15;
#if GLM53_C1_TP != 4
#if GLM53_C1_TP == 0
    if (env_int("SGLANG_NVIDIA_MEGA_TP4_MHC_MULTI_DIRECT", 0) == 1) g_cl.flags |= 1 << 17;
    if (env_int("SGLANG_NVIDIA_MEGA_TP4_MHC_WIDE", 0) == 1) g_cl.flags |= 5 << 24;
#else
    if (env_int("SGLANG_NVIDIA_MEGA_ARMHC_TP8_RELAY", 0) == 1) g_cl.flags |= 1 << 19;
#endif  // GLM53_C1_TP
#endif  // GLM53_C1_TP
    g_cl.max_m = env_int("SGLANG_NVIDIA_MEGA_ARMHC_CLUSTER_MAX_M", 8);
#if GLM53_C1_TP == 0
    if (env_int("SGLANG_NVIDIA_MEGA_TP4_MHC_RPC_PUSH", 0) == 1) g_cl.flags |= 2 << 20;
#endif  // GLM53_C1_TP
    g_cl.rpc_max_m = env_int("SGLANG_NVIDIA_MEGA_ARMHC_CLUSTER_RPC_MAX_M", 0);
}

static void cluster_prepare(int world_size) {
    g_cl.max_active = oneshot_ar_mhc::prepare_cluster_path(world_size);
#if GLM53_C1_TP == 16
    if (world_size == 16) {
        g_cl.max_active_rpc = g_cl.max_active_ws = 0;
        g_cl.prepared_ws = world_size;
        return;
    }
    g_cl.max_active_rpc = oneshot_ar_mhc::prepare_cluster_rpc_path(world_size);
#elif GLM53_C1_TP == 0
    g_cl.max_active_rpc = oneshot_ar_mhc::prepare_cluster_rpc_path(world_size, g_cl.flags);
#else
    g_cl.max_active_rpc = oneshot_ar_mhc::prepare_cluster_rpc_path(world_size);
#endif  // GLM53_C1_TP
    {
        const int cv = env_int("SGLANG_NVIDIA_MEGA_ARMHC_WS_CARVEOUT", -1);
        if (cv >= 0 && oneshot_ar_mhc::set_ws_carveout(cv) != cudaSuccess) cudaGetLastError();
    }
    g_cl.max_active_ws = (g_cl.max_active > 0) ? oneshot_ar_mhc::max_active_clusters_ws(world_size) : 0;
    g_cl.prepared_ws = world_size;
}

struct IpcRingState {
    int rank = 0;
    int world_size = 0;
    int max_m = 0;
    int64_t slot_stride_u4 = 0;
    int64_t lane_stride_u4 = 0;
    uint4* my_buf = nullptr;
    void* owned_my_buf = nullptr;
    uint4* peer_buf[3] = {nullptr, nullptr, nullptr};
    std::vector<void*> opened_ptrs;
    // H80 TP8 MNNVL ring (world_size 8; memory owned by the Python side's fabric/multicast allocation)
    uint4* mc_buf = nullptr;
    uint4* peer8[8] = {nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr};
};

static void fill_ring_ptrs(oneshot_ar_mhc::OneshotArMhcParams& p, const IpcRingState& st) {
    p.my_buf = st.my_buf;
    p.peer_buf[0] = st.peer_buf[0];
    p.peer_buf[1] = st.peer_buf[1];
    p.peer_buf[2] = st.peer_buf[2];
    p.mc_buf = st.mc_buf;
    for (int r = 0; r < 8; ++r) p.peer8[r] = st.peer8[r];
    p.rank = st.rank;
}

static IpcRingState g_rings[4];  // support multiple independent rings (e.g. mHC vs eh_proj)

__global__ void fill_sentinel_u32_kernel(uint32_t* ptr, int64_t n_u32) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n_u32) ptr[idx] = oneshot_ar_mhc::kSentU32;
}

}  // namespace


// Deferred-Sinkhorn flags for the NEXT boundary launch on this thread (bit0 comb_in_raw,
// bit1 comb_out_raw); consumed (reset to 0) by that launch. Raw comb needs the cluster path.
static int g_next_comb_flags = 0;

// Rows per cluster for this launch: 1 = KERNEL 3, 2..4 = KERNEL 3R (H35), 0 = not the cluster path.
static int cluster_rpc(int M, int world_size, bool use_pdl, int64_t splits_k_override) {
    cluster_mode_init();
    if (!(g_cl.enabled && use_pdl && (splits_k_override <= 0 || splits_k_override == 32))) return 0;
    if (M > g_cl.max_m && M > g_cl.rpc_max_m) return 0;
    if (g_cl.prepared_ws != world_size) {
        // First use is expected outside graph capture (warmup); prepare is idempotent.
        cluster_prepare(world_size);
    }
#if GLM53_C1_TP == 16
    if (world_size == 16) return M > 0 && M <= 7 && M <= g_cl.max_active && M <= g_cl.max_m ? 1 : 0;
#endif  // GLM53_C1_TP
    // One 16-CTA cluster per row: rows beyond the co-resident cluster count would serialize.
    if (M <= g_cl.max_m && g_cl.max_active > 0 && M <= g_cl.max_active) return 1;
    // H48: the WS kernel (flags bit5 with PUSH + early PDL) co-resides 2 CTAs per SM.
    if ((g_cl.flags & 38) == 38 && M <= g_cl.max_m && g_cl.max_active_ws > 0 && M <= g_cl.max_active_ws) return 1;
    if (M <= g_cl.rpc_max_m && g_cl.max_active_rpc > 0) {
        const int rpc = (M + g_cl.max_active_rpc - 1) / g_cl.max_active_rpc;
        if (rpc >= 2 && rpc <= 4) return rpc;
    }
    return 0;
}

#if GLM53_C1_TP != 4
#if GLM53_C1_TP == 8

// Single-use host contract for graph capture. The launch records the remote
// stores on this stream. Only the corresponding mHC may consume that slot.
struct PendingKdaMcast {
    const IpcRingState* ring = nullptr;
    const void* y = nullptr;
    const void* steps = nullptr;
    cudaStream_t stream = nullptr;
};
static thread_local PendingKdaMcast g_pending_kda;

static bool kda_mcast8_ready(int64_t ring_id) {
    if (ring_id < 0 || ring_id >= 4) return false;
    const IpcRingState& st = g_rings[ring_id];
    return st.world_size == 8 && st.max_m >= 6 && st.mc_buf != nullptr &&
           cluster_rpc(6, 8, true, 0) == 1 && g_cl.flags == 540166;
#elif GLM53_C1_TP == 16
// Single-use host contract for graph capture. The launch records the remote
// stores on this stream. Only the corresponding mHC may consume that slot.
struct PendingKdaMcast {
    const IpcRingState* ring = nullptr;
    const void* y = nullptr;
    const void* steps = nullptr;
    cudaStream_t stream = nullptr;
};
static thread_local PendingKdaMcast g_pending_kda;

static bool kda_mcast16_ready(int64_t ring_id) {
    if (ring_id < 0 || ring_id >= 4) return false;
    const IpcRingState& st = g_rings[ring_id];
    return st.world_size == 16 && st.max_m >= 6 && st.mc_buf != nullptr &&
           cluster_rpc(6, 16, true, 0) == 1 && g_cl.flags == 15878;
#else
// Above the regular cluster ceiling keep the K=8 split and permit raw
// coefficients to pass between boundaries. This does not require clusters.
static int wide_tp4_mode(int m, int ws, bool pdl, int64_t sk) {
    cluster_mode_init();
    if (ws != 4 || !pdl || !g_cl.enabled || m < 29 || m > 32 || (sk > 0 && sk != 8)) return 0;
    switch ((g_cl.flags >> 24) & 7) {
        case 5: return 5;
        default: return 0;
    }
#endif  // GLM53_C1_TP
}

#if GLM53_C1_TP >= 8
#if GLM53_C1_TP == 8
static std::vector<int64_t> arm_kda_mcast8(int64_t ring_id, torch::Tensor y, torch::Tensor steps) {
#else
static std::vector<int64_t> arm_kda_mcast16(int64_t ring_id, torch::Tensor y, torch::Tensor steps) {
#endif  // GLM53_C1_TP
    TORCH_CHECK(!g_pending_kda.ring, "pending KDA exchange was not consumed");
    TORCH_CHECK(ring_id >= 0 && ring_id < 4, "ring index");
    const IpcRingState& st = g_rings[ring_id];
#if GLM53_C1_TP == 8
    TORCH_CHECK(kda_mcast8_ready(ring_id), "TP8 KDA requires the 6-row relay");
#else
    TORCH_CHECK(kda_mcast16_ready(ring_id), "TP16 KDA requires the 6-row relay");
#endif  // GLM53_C1_TP
    TORCH_CHECK(y.is_cuda() && y.device() == steps.device() && y.is_contiguous() &&
                y.dim() == 2 && y.size(0) >= 6 && y.size(1) == 4096 && y.scalar_type() == at::kBFloat16 &&
                steps.is_contiguous() && steps.numel() >= 6 && steps.scalar_type() == at::kInt,
                "invalid KDA output or row counters");
    g_pending_kda = {&st, y.data_ptr(), steps.data_ptr(), at::cuda::getCurrentCUDAStream().stream()};
    // Each element points at this sender's lane in slot zero. The unit
    // for the stride is one word of two BF16s.
    std::vector<int64_t> layout;
    layout.push_back(reinterpret_cast<int64_t>(st.mc_buf + st.rank * st.lane_stride_u4));
    layout.push_back(4 * st.slot_stride_u4);
    return layout;
}

#endif  // GLM53_C1_TP
#endif  // GLM53_C1_TP
static bool cluster_path_ok(int M, int world_size, bool use_pdl, int64_t splits_k_override) {
#if GLM53_C1_TP == 0
    return wide_tp4_mode(M, world_size, use_pdl, splits_k_override) ||
           cluster_rpc(M, world_size, use_pdl, splits_k_override) > 0;
#else
    return cluster_rpc(M, world_size, use_pdl, splits_k_override) > 0;
#endif  // GLM53_C1_TP
}

static cudaError_t dispatch_ar_mhc(
    const oneshot_ar_mhc::OneshotArMhcParams& p_in, const IpcRingState& st, int64_t splits_k_override,
    bool use_pdl, cudaStream_t stream, int deferred_mode) {
    oneshot_ar_mhc::OneshotArMhcParams p = p_in;
    const int cf = g_next_comb_flags;
    g_next_comb_flags = 0;
#if GLM53_C1_TP == 4
    const int rpc = cluster_rpc(p.M, st.world_size, use_pdl, splits_k_override);
#elif GLM53_C1_TP == 8
    const int rpc = cluster_rpc(p.M, st.world_size, use_pdl, splits_k_override);
    if (g_pending_kda.ring) {
        const auto pending = g_pending_kda;
        g_pending_kda = {};
        TORCH_CHECK(pending.ring == &st && pending.y == p.x_local && pending.steps == p.row_steps &&
                    pending.stream == stream && deferred_mode == 0 && p.M == 6 && rpc == 1 &&
                    st.world_size == 8 && st.mc_buf != nullptr && g_cl.flags == 540166 && p.hc_eps >= 1.e-6f && p.hc_eps <= 1.e-3f,
                    "KDA peer stores must be consumed by the matching 6-row TP8 relay");
        p.comb_in_raw = cf & 1;
        p.comb_out_raw = (cf >> 1) & 1;
        return oneshot_ar_mhc::launch_cluster_impl<8, 0, false, true, 1, 1, true, 4159>(p, stream);
    }
#elif GLM53_C1_TP == 16
    const int rpc = cluster_rpc(p.M, st.world_size, use_pdl, splits_k_override);
    if (st.world_size == 16) {
        TORCH_CHECK(st.mc_buf != nullptr && rpc == 1 && st.max_m >= p.M,
                    "16-rank mHC requires a mapped multicast buffer and one active cluster per row");
    }
    if (g_pending_kda.ring) {
        const auto pending = g_pending_kda;
        g_pending_kda = {};
        TORCH_CHECK(pending.ring == &st && pending.y == p.x_local && pending.steps == p.row_steps &&
                    pending.stream == stream && deferred_mode == 0 && p.M == 6 && rpc == 1 &&
                    st.world_size == 16 && st.mc_buf != nullptr && g_cl.flags == 15878 && p.hc_eps >= 1.e-6f && p.hc_eps <= 1.e-3f,
                    "KDA peer stores must be consumed by the matching 6-row TP16 relay");
        p.comb_in_raw = cf & 1;
        p.comb_out_raw = (cf >> 1) & 1;
        return oneshot_ar_mhc::launch_cluster_impl<16, 0, false, true, 1, 1, true, 4159>(p, stream);
    }
#else
    const int wide = wide_tp4_mode(p.M, st.world_size, use_pdl, splits_k_override);
    if (wide) {
        p.comb_in_raw = cf & 1;
        p.comb_out_raw = (cf >> 1) & 1;
        switch (wide) {
            case 5:
                if (deferred_mode == 2) return oneshot_ar_mhc::launch_oneshot_ar_mhc_impl<4, 8, true, 2, 5>(p, stream);
                if (deferred_mode == 1) return oneshot_ar_mhc::launch_oneshot_ar_mhc_impl<4, 8, true, 1, 5>(p, stream);
                return oneshot_ar_mhc::launch_oneshot_ar_mhc_impl<4, 8, true, 0, 5>(p, stream);
        }
    }
    const int rpc = cluster_rpc(p.M, st.world_size, use_pdl, splits_k_override);
#endif  // GLM53_C1_TP
    if (st.world_size == 8 && rpc < 1) {
        g_next_comb_flags = 0;
        TORCH_CHECK(false, "oneshot_ar_mhc TP8 ring: no cluster path for M=", p.M, " (RPC=1 or the H95 RPC 2..4)");
    }
    if (rpc > 0) {
        p.comb_in_raw = cf & 1;
        p.comb_out_raw = (cf >> 1) & 1;
        if (rpc > 1) {
            return oneshot_ar_mhc::launch_oneshot_ar_mhc_cluster_rpc(p, st.world_size, g_cl.flags, rpc, stream,
                                                                     deferred_mode);
        }
        return oneshot_ar_mhc::launch_oneshot_ar_mhc_cluster(p, st.world_size, g_cl.flags, stream, deferred_mode);
    }
    TORCH_CHECK(cf == 0, "oneshot_ar_mhc: raw (deferred-Sinkhorn) comb requested but the cluster path is off for M=", p.M);
    const int splits_k = (splits_k_override > 0) ? static_cast<int>(splits_k_override) : pick_splits_k_oneshot(p.M);
    return oneshot_ar_mhc::launch_oneshot_ar_mhc(p, st.world_size, splits_k, use_pdl, stream, deferred_mode);
}

void set_ar_mhc_next_comb_flags(int64_t flags) { g_next_comb_flags = static_cast<int>(flags & 3); }

bool ar_mhc_cluster_will_run(int64_t m, int64_t world_size, bool use_pdl) {
    return cluster_path_ok(static_cast<int>(m), static_cast<int>(world_size), use_pdl, 0);
}

// raw [M,16] FP32 comb logits (comb_out_raw) -> Sinkhorn comb, bit-identical to the in-kernel result.
void finalize_raw_comb(torch::Tensor raw, torch::Tensor out, double hc_eps) {
    TORCH_CHECK(raw.is_cuda() && raw.scalar_type() == torch::kFloat32 && raw.is_contiguous() && raw.numel() % 16 == 0);
    TORCH_CHECK(out.is_cuda() && out.scalar_type() == torch::kFloat32 && out.is_contiguous() && out.numel() == raw.numel());
    const int m = static_cast<int>(raw.numel() / 16);
    if (m == 0) return;
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    oneshot_ar_mhc::finalize_raw_comb_kernel<<<m, 32, 0, stream>>>(raw.data_ptr<float>(), out.data_ptr<float>(),
                                                                  static_cast<float>(hc_eps));
    TORCH_CHECK(cudaGetLastError() == cudaSuccess, "finalize_raw_comb launch failed");
}

// mode < 0 leaves that field unchanged. Returns {enabled, flags, max_m, max_active_clusters}.
std::vector<int64_t> set_ar_mhc_cluster_mode(int64_t enabled, int64_t flags, int64_t max_m, int64_t world_size) {
    cluster_mode_init();
    if (enabled >= 0) g_cl.enabled = static_cast<int>(enabled);
    if (flags >= 0) g_cl.flags = static_cast<int>(flags);
    if (max_m >= 0) g_cl.max_m = static_cast<int>(max_m);
#if GLM53_C1_TP == 16
    if (world_size == 2 || world_size == 4 || world_size == 8 || world_size == 16) cluster_prepare(static_cast<int>(world_size));
#else
    if (world_size == 2 || world_size == 4 || world_size == 8) cluster_prepare(static_cast<int>(world_size));
#endif  // GLM53_C1_TP
    return {g_cl.enabled, g_cl.flags, g_cl.max_m, g_cl.max_active};
}

// H35: multi-row cluster kernel ceiling (rpc_max_m < 0 leaves it). Returns {rpc_max_m, max_active_rpc}.
std::vector<int64_t> set_ar_mhc_cluster_rpc(int64_t rpc_max_m) {
    cluster_mode_init();
    if (rpc_max_m >= 0) g_cl.rpc_max_m = static_cast<int>(rpc_max_m);
    return {g_cl.rpc_max_m, g_cl.max_active_rpc};
}

// H35: rows per cluster the dispatch picks for M (0 = not the cluster path).
int64_t ar_mhc_cluster_rpc_for(int64_t m, int64_t world_size, bool use_pdl) {
    return cluster_rpc(static_cast<int>(m), static_cast<int>(world_size), use_pdl, 0);
}

// H48: {max_active (RPC=1 kernels), max_active_ws (WS kernel)} for world_size (prepares it).
std::vector<int64_t> ar_mhc_cluster_max_active(int64_t world_size) {
    cluster_mode_init();
    if (g_cl.prepared_ws != static_cast<int>(world_size)) cluster_prepare(static_cast<int>(world_size));
    return {g_cl.max_active, g_cl.max_active_ws};
}

// H48: preferred smem carveout (%) of the WS kernels (-1 = driver default); returns {max_active, max_active_ws}
// re-queried after the change. Env SGLANG_NVIDIA_MEGA_ARMHC_WS_CARVEOUT applies it at first prepare.
std::vector<int64_t> set_ar_mhc_ws_carveout(int64_t pct, int64_t world_size) {
    cluster_mode_init();
    TORCH_CHECK(oneshot_ar_mhc::set_ws_carveout(static_cast<int>(pct)) == cudaSuccess, "set_ws_carveout failed");
    if (world_size == 2 || world_size == 4) cluster_prepare(static_cast<int>(world_size));
    return {g_cl.max_active, g_cl.max_active_ws};
}

// H48 bench: dynamic smem pad of the WS launches (bytes; 0 = none). Re-prepares world_size; returns max actives.
std::vector<int64_t> set_ar_mhc_ws_pad(int64_t bytes, int64_t world_size) {
    cluster_mode_init();
    oneshot_ar_mhc::ws_pad_bytes() = static_cast<int>(bytes);
    if (world_size == 2 || world_size == 4) cluster_prepare(static_cast<int>(world_size));
    return {g_cl.max_active, g_cl.max_active_ws};
}

// H41: register/smem/local attributes of the cluster kernel variants (see cluster_func_attrs_wd).
std::vector<int64_t> ar_mhc_cluster_func_attrs(int64_t world_size, int64_t deferred_mode) {
    if (world_size == 2) {
        return deferred_mode == 2 ? oneshot_ar_mhc::cluster_func_attrs_wd<2, 2>()
             : deferred_mode == 1 ? oneshot_ar_mhc::cluster_func_attrs_wd<2, 1>() : oneshot_ar_mhc::cluster_func_attrs_wd<2, 0>();
    }
    return deferred_mode == 2 ? oneshot_ar_mhc::cluster_func_attrs_wd<4, 2>()
         : deferred_mode == 1 ? oneshot_ar_mhc::cluster_func_attrs_wd<4, 1>() : oneshot_ar_mhc::cluster_func_attrs_wd<4, 0>();
}

// opt/ar-mhc phase profiler readout ([64, 32] int64: globaltimer ns 0..15, clock64 16..31 per step & 63).
// Returns an empty tensor unless built with -DARMHC_PROF. reset=1 zeroes the table after reading.
torch::Tensor get_ar_mhc_prof(int64_t reset) {
#ifdef ARMHC_PROF
    auto out = torch::empty({64, 32}, torch::dtype(torch::kInt64));
    cudaDeviceSynchronize();
    TORCH_CHECK(cudaMemcpyFromSymbol(out.data_ptr(), oneshot_ar_mhc::g_armhc_prof, sizeof(unsigned long long) * 64 * 32) == cudaSuccess);
    if (reset) {
        std::vector<unsigned long long> z(64 * 32, 0ull);
        TORCH_CHECK(cudaMemcpyToSymbol(oneshot_ar_mhc::g_armhc_prof, z.data(), sizeof(unsigned long long) * 64 * 32) == cudaSuccess);
    }
    return out;
#else
    (void)reset;
    return torch::empty({0}, torch::dtype(torch::kInt64));
#endif
}

torch::Tensor alloc_ipc_ring_buf(int64_t ring_id, int64_t world_size, int64_t max_m) {
    TORCH_CHECK(ring_id >= 0 && ring_id < 4, "ring_id out of range");
    TORCH_CHECK(world_size == 2 || world_size == 4, "world_size must be 2 or 4");
    IpcRingState& st = g_rings[ring_id];
    if (st.owned_my_buf != nullptr) {
        cudaFree(st.owned_my_buf);
        st.owned_my_buf = nullptr;
    }
    const int64_t lanes = (world_size == 2) ? 1 : 3;
    const int64_t n_u4 = 4 * lanes * max_m * oneshot_ar_mhc::kRowVecs;
    const size_t n_bytes = static_cast<size_t>(n_u4) * sizeof(uint4);
    void* ptr = nullptr;
    cudaError_t err = cudaMalloc(&ptr, n_bytes);
    TORCH_CHECK(err == cudaSuccess, "cudaMalloc failed: ", cudaGetErrorString(err));
    // Initialize all 4 slots to -0.0bf16 sentinel (0x80008000)
    const int64_t n_u32 = n_u4 * 4;
    const int threads = 256;
    const int blocks = static_cast<int>((n_u32 + threads - 1) / threads);
    fill_sentinel_u32_kernel<<<blocks, threads>>>(reinterpret_cast<uint32_t*>(ptr), n_u32);
    err = cudaDeviceSynchronize();
    TORCH_CHECK(err == cudaSuccess, "fill_sentinel sync failed: ", cudaGetErrorString(err));

    st.owned_my_buf = ptr;
    st.my_buf = reinterpret_cast<uint4*>(ptr);

    cudaIpcMemHandle_t handle{};
    err = cudaIpcGetMemHandle(&handle, ptr);
    TORCH_CHECK(err == cudaSuccess, "cudaIpcGetMemHandle failed: ", cudaGetErrorString(err));
    auto out = torch::empty({static_cast<int64_t>(sizeof(cudaIpcMemHandle_t))}, torch::kUInt8);
    std::memcpy(out.data_ptr<uint8_t>(), &handle, sizeof(cudaIpcMemHandle_t));
    return out;
}

void init_ipc_ring(
    int64_t ring_id,
    int64_t rank,
    int64_t world_size,
    int64_t max_m,
    const std::vector<torch::Tensor>& all_handles) {
    TORCH_CHECK(ring_id >= 0 && ring_id < 4, "ring_id out of range");
    TORCH_CHECK(world_size == 2 || world_size == 4, "world_size must be 2 or 4");
    TORCH_CHECK(static_cast<int64_t>(all_handles.size()) == world_size, "need world_size handles");

    IpcRingState& st = g_rings[ring_id];
    TORCH_CHECK(st.owned_my_buf != nullptr, "call alloc_ipc_ring_buf first");
    for (void* ptr : st.opened_ptrs) {
        if (ptr != nullptr) cudaIpcCloseMemHandle(ptr);
    }
    st.opened_ptrs.clear();

    // Enable P2P access with all visible peers on tray
    int dev = 0;
    int num_devs = 0;
    cudaGetDevice(&dev);
    cudaGetDeviceCount(&num_devs);
    for (int peer = 0; peer < num_devs; ++peer) {
        if (peer == dev) continue;
        int can = 0;
        cudaDeviceCanAccessPeer(&can, dev, peer);
        if (can) {
            cudaError_t e = cudaDeviceEnablePeerAccess(peer, 0);
            if (e != cudaSuccess) cudaGetLastError();
        }
    }

    st.rank = static_cast<int>(rank);
    st.world_size = static_cast<int>(world_size);
    st.max_m = static_cast<int>(max_m);
    st.my_buf = reinterpret_cast<uint4*>(st.owned_my_buf);
    st.lane_stride_u4 = static_cast<int64_t>(max_m) * oneshot_ar_mhc::kRowVecs;
    st.slot_stride_u4 = (world_size == 2) ? st.lane_stride_u4 : (3 * st.lane_stride_u4);

    // Open remote peers in cyclic send order: (rank + 1) % W, (rank + 2) % W, ...
    for (int d = 1; d < world_size; ++d) {
        int peer_rank = (st.rank + d) % st.world_size;
        const auto& h_t = all_handles[peer_rank].cpu().contiguous();
        TORCH_CHECK(h_t.numel() == sizeof(cudaIpcMemHandle_t), "bad IPC handle size");
        cudaIpcMemHandle_t handle{};
        std::memcpy(&handle, h_t.data_ptr<uint8_t>(), sizeof(cudaIpcMemHandle_t));
        void* peer_ptr = nullptr;
        cudaError_t err = cudaIpcOpenMemHandle(&peer_ptr, handle, cudaIpcMemLazyEnablePeerAccess);
        TORCH_CHECK(err == cudaSuccess, "cudaIpcOpenMemHandle failed for peer ", peer_rank, ": ", cudaGetErrorString(err));
        st.peer_buf[d - 1] = reinterpret_cast<uint4*>(peer_ptr);
        st.opened_ptrs.push_back(peer_ptr);
    }
}

// H80: TP8 (2 trays) ring for the cluster AR+mHC kernels on an MNNVL fabric allocation made by the caller
// (torch symmetric memory or FlashInfer McastGPUBuffer): peer_ptrs[r] = rank r's ring (unicast mapping),
// mcast_ptr = its multicast mapping (0: unicast stores). Layout [4 slots][8 lanes][max_m][512] uint4.
int64_t mnnvl8_ring_bytes(int64_t max_m) {
    return 4 * 8 * max_m * oneshot_ar_mhc::kRowVecs * static_cast<int64_t>(sizeof(uint4));
}

void init_mnnvl8_ring(int64_t ring_id, int64_t rank, int64_t max_m, const std::vector<int64_t>& peer_ptrs,
                      int64_t mcast_ptr) {
#ifdef ARMHC_TP8_SLOT_POLL
    TORCH_CHECK(max_m == oneshot_ar_mhc::kMc8Rows, "TP8 specialized relay requires 32 rows per lane");
#endif
    TORCH_CHECK(ring_id >= 0 && ring_id < 4, "ring_id out of range");
    TORCH_CHECK(rank >= 0 && rank < 8 && peer_ptrs.size() == 8, "need rank in [0, 8) and 8 peer pointers");
    IpcRingState& st = g_rings[ring_id];
    TORCH_CHECK(st.owned_my_buf == nullptr, "ring already holds an IPC buffer");
    for (int r = 0; r < 8; ++r) {
        TORCH_CHECK(peer_ptrs[r] != 0 && peer_ptrs[r] % 16 == 0, "bad peer ptr at rank ", r);
        st.peer8[r] = reinterpret_cast<uint4*>(static_cast<uintptr_t>(peer_ptrs[r]));
    }
    TORCH_CHECK(mcast_ptr % 16 == 0, "bad multicast ptr");
    st.mc_buf = reinterpret_cast<uint4*>(static_cast<uintptr_t>(mcast_ptr));
    st.rank = static_cast<int>(rank);
    st.world_size = 8;
    st.max_m = static_cast<int>(max_m);
    st.my_buf = st.peer8[rank];
    st.lane_stride_u4 = static_cast<int64_t>(max_m) * oneshot_ar_mhc::kRowVecs;
    st.slot_stride_u4 = 8 * st.lane_stride_u4;
    const int64_t n_u32 = 4 * 8 * st.lane_stride_u4 * 4;
    const int threads = 256;
    const int blocks = static_cast<int>((n_u32 + threads - 1) / threads);
    fill_sentinel_u32_kernel<<<blocks, threads>>>(reinterpret_cast<uint32_t*>(st.my_buf), n_u32);
    cudaError_t err = cudaDeviceSynchronize();
    TORCH_CHECK(err == cudaSuccess, "init_mnnvl8_ring sync failed: ", cudaGetErrorString(err));
}

#if GLM53_C1_TP == 16
// TP16 has no unicast mode. The owning Python tensor outlives all graphs.
// Unicast access is needed only for our own ring, so peer8[] stays unused.
int64_t mnnvl16_ring_bytes(int64_t rows) {
    TORCH_CHECK(rows >= 1 && rows <= 8, "invalid multicast row capacity");
    return 4 * 16 * rows * oneshot_ar_mhc::kRowVecs * static_cast<int64_t>(sizeof(uint4));
}

void init_mnnvl16_ring(int64_t ring_id, int64_t rank, int64_t rows, int64_t local, int64_t mc) {
#ifdef ARMHC_TP16_SLOT_POLL
    TORCH_CHECK(rows == oneshot_ar_mhc::kMc16Rows, "TP16 multicast ring requires eight rows per lane");
#endif
    const int64_t nbytes = mnnvl16_ring_bytes(rows);
    TORCH_CHECK(ring_id >= 0 && ring_id < 4 && rank >= 0 && rank < 16, "invalid multicast ring or rank");
    TORCH_CHECK(local && mc && !(local & 15) && !(mc & 15), "need aligned multicast and local mappings");
    IpcRingState& st = g_rings[ring_id];
    TORCH_CHECK(st.world_size == 0, "ring already in use");
    st.rank = static_cast<int>(rank);
    st.world_size = 16;
    st.max_m = static_cast<int>(rows);
    st.my_buf = reinterpret_cast<uint4*>(static_cast<uintptr_t>(local));
    st.mc_buf = reinterpret_cast<uint4*>(static_cast<uintptr_t>(mc));
    st.lane_stride_u4 = rows * oneshot_ar_mhc::kRowVecs;
    st.slot_stride_u4 = 16 * st.lane_stride_u4;
    const int n = static_cast<int>(nbytes / sizeof(uint32_t));
    fill_sentinel_u32_kernel<<<(n+255)/256, 256>>>(reinterpret_cast<uint32_t*>(st.my_buf), n);
    const cudaError_t e = cudaDeviceSynchronize();
    TORCH_CHECK(e == cudaSuccess, "16-rank ring initialization failed: ", cudaGetErrorString(e));
}

#endif  // GLM53_C1_TP
void oneshot_ar_mhc_run(
    int64_t ring_id,
    const torch::Tensor& x_local,
    const torch::Tensor& residual,
    const torch::Tensor& prev_post,
    const torch::Tensor& prev_comb,
    const torch::Tensor& hc_fn,
    const torch::Tensor& hc_scale,
    const torch::Tensor& hc_base,
    const torch::Tensor& norm_weight,
    torch::Tensor& residual_out,
    torch::Tensor& x_normed,
    torch::Tensor& next_post,
    torch::Tensor& next_comb,
    torch::Tensor& part_ws,
    torch::Tensor& tickets,
    torch::Tensor& row_steps,
    double rms_eps,
    double hc_eps,
    double norm_eps,
    double hc_post_mult,
    int64_t splits_k_override,
    bool use_pdl,
    int64_t deadline_ns) {
    const int M = static_cast<int>(x_local.size(0));
    if (M == 0) { g_next_comb_flags = 0; return; }

    const IpcRingState& st = g_rings[ring_id];
#if GLM53_C1_TP == 16
    TORCH_CHECK(st.world_size == 2 || st.world_size == 4 || st.world_size == 8 || st.world_size == 16, "ring not initialized");
#else
    TORCH_CHECK(st.world_size == 2 || st.world_size == 4 || st.world_size == 8, "ring not initialized");
#endif  // GLM53_C1_TP
    TORCH_CHECK(M <= st.max_m && M <= 32, "M exceeds max_m or 32");
    TORCH_CHECK(deadline_ns > 0, "deadline_ns must be > 0");

    const int splits_k = (splits_k_override > 0) ? static_cast<int>(splits_k_override) : pick_splits_k_oneshot(M);

    oneshot_ar_mhc::OneshotArMhcParams p{};
    p.x_local = reinterpret_cast<const __nv_bfloat16*>(x_local.data_ptr<at::BFloat16>());
    p.residual = reinterpret_cast<const __nv_bfloat16*>(residual.data_ptr<at::BFloat16>());
    p.prev_post = prev_post.data_ptr<float>();
    p.prev_comb = prev_comb.data_ptr<float>();
    p.hc_fn = hc_fn.data_ptr<float>();
    p.hc_scale = hc_scale.data_ptr<float>();
    p.hc_base = hc_base.data_ptr<float>();
    p.norm_weight = reinterpret_cast<const __nv_bfloat16*>(norm_weight.data_ptr<at::BFloat16>());
    p.residual_out = reinterpret_cast<__nv_bfloat16*>(residual_out.data_ptr<at::BFloat16>());
    p.x_normed = reinterpret_cast<__nv_bfloat16*>(x_normed.data_ptr<at::BFloat16>());
    p.next_post = next_post.data_ptr<float>();
    p.next_comb = next_comb.data_ptr<float>();
    p.part_ws = part_ws.data_ptr<float>();
    p.tickets = reinterpret_cast<uint32_t*>(tickets.data_ptr<int32_t>());
    fill_ring_ptrs(p, st);
    p.row_steps = reinterpret_cast<uint32_t*>(row_steps.data_ptr<int32_t>());
    p.slot_stride_u4 = st.slot_stride_u4;
    p.lane_stride_u4 = st.lane_stride_u4;
    p.M = M;
    p.deadline_ns = static_cast<unsigned long long>(deadline_ns);
    p.rms_eps = static_cast<float>(rms_eps);
    p.hc_eps = static_cast<float>(hc_eps);
    p.norm_eps = static_cast<float>(norm_eps);
    p.hc_post_mult = static_cast<float>(hc_post_mult);

    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    cudaError_t err = dispatch_ar_mhc(p, st, splits_k_override, use_pdl, stream, 0);
    TORCH_CHECK(err == cudaSuccess, "launch_oneshot_ar_mhc failed: ", cudaGetErrorString(err));
}

void oneshot_deferred_moe_ar_mhc_run(
    int64_t ring_id,
    const torch::Tensor& routed_output,
    const torch::Tensor& expert_weights,
    const torch::Tensor& permuted_indices,
    const c10::optional<torch::Tensor>& shared_output,
    const torch::Tensor& residual,
    const torch::Tensor& prev_post,
    const torch::Tensor& prev_comb,
    const torch::Tensor& hc_fn,
    const torch::Tensor& hc_scale,
    const torch::Tensor& hc_base,
    const torch::Tensor& norm_weight,
    torch::Tensor& residual_out,
    torch::Tensor& x_normed,
    torch::Tensor& next_post,
    torch::Tensor& next_comb,
    torch::Tensor& part_ws,
    torch::Tensor& tickets,
    torch::Tensor& row_steps,
    double rms_eps,
    double hc_eps,
    double norm_eps,
    double hc_post_mult,
    int64_t splits_k_override,
    bool use_pdl,
    int64_t deadline_ns) {
    const int M = static_cast<int>(expert_weights.size(0));
    if (M == 0) { g_next_comb_flags = 0; return; }

    const IpcRingState& st = g_rings[ring_id];
#if GLM53_C1_TP == 16
    TORCH_CHECK(st.world_size == 2 || st.world_size == 4 || st.world_size == 8 || st.world_size == 16, "ring not initialized");
#else
    TORCH_CHECK(st.world_size == 2 || st.world_size == 4 || st.world_size == 8, "ring not initialized");
#endif  // GLM53_C1_TP
    TORCH_CHECK(M <= st.max_m && M <= 32, "M exceeds max_m or 32");
    TORCH_CHECK(deadline_ns > 0, "deadline_ns must be > 0");

    const int top_k = static_cast<int>(expert_weights.size(1));
    const int splits_k = (splits_k_override > 0) ? static_cast<int>(splits_k_override) : pick_splits_k_oneshot(M);

    oneshot_ar_mhc::OneshotArMhcParams p{};
    p.x_local = nullptr;
    p.moe_routed = reinterpret_cast<const __nv_bfloat16*>(routed_output.data_ptr<at::BFloat16>());
    p.moe_weights_fp32 = (expert_weights.scalar_type() == torch::kFloat32) ? 1 : 0;
    p.moe_weights = p.moe_weights_fp32
        ? static_cast<const void*>(expert_weights.data_ptr<float>())
        : static_cast<const void*>(expert_weights.data_ptr<at::BFloat16>());
    p.moe_perm_idx = permuted_indices.data_ptr<int32_t>();
    p.moe_shared = (shared_output.has_value() && shared_output->defined())
        ? reinterpret_cast<const __nv_bfloat16*>(shared_output->data_ptr<at::BFloat16>())
        : nullptr;
    p.moe_top_k = top_k;
    p.moe_weights_row_stride = static_cast<int>(expert_weights.stride(0));
    p.moe_perm_row_stride = static_cast<int>(permuted_indices.stride(0));
    p.residual = reinterpret_cast<const __nv_bfloat16*>(residual.data_ptr<at::BFloat16>());
    p.prev_post = prev_post.data_ptr<float>();
    p.prev_comb = prev_comb.data_ptr<float>();
    p.hc_fn = hc_fn.data_ptr<float>();
    p.hc_scale = hc_scale.data_ptr<float>();
    p.hc_base = hc_base.data_ptr<float>();
    p.norm_weight = reinterpret_cast<const __nv_bfloat16*>(norm_weight.data_ptr<at::BFloat16>());
    p.residual_out = reinterpret_cast<__nv_bfloat16*>(residual_out.data_ptr<at::BFloat16>());
    p.x_normed = reinterpret_cast<__nv_bfloat16*>(x_normed.data_ptr<at::BFloat16>());
    p.next_post = next_post.data_ptr<float>();
    p.next_comb = next_comb.data_ptr<float>();
    p.part_ws = part_ws.data_ptr<float>();
    p.tickets = reinterpret_cast<uint32_t*>(tickets.data_ptr<int32_t>());
    fill_ring_ptrs(p, st);
    p.row_steps = reinterpret_cast<uint32_t*>(row_steps.data_ptr<int32_t>());
    p.slot_stride_u4 = st.slot_stride_u4;
    p.lane_stride_u4 = st.lane_stride_u4;
    p.M = M;
    p.deadline_ns = static_cast<unsigned long long>(deadline_ns);
    p.rms_eps = static_cast<float>(rms_eps);
    p.hc_eps = static_cast<float>(hc_eps);
    p.norm_eps = static_cast<float>(norm_eps);
    p.hc_post_mult = static_cast<float>(hc_post_mult);

    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    cudaError_t err = dispatch_ar_mhc(p, st, splits_k_override, use_pdl, stream, 1);
    TORCH_CHECK(err == cudaSuccess, "launch_oneshot_ar_mhc(deferred_moe) failed: ", cudaGetErrorString(err));
}

void oneshot_deferred_fp32_ar_mhc_run(
    int64_t ring_id,
    torch::Tensor& moe_fp32,
    const c10::optional<torch::Tensor>& shared_output,
    const torch::Tensor& residual,
    const torch::Tensor& prev_post,
    const torch::Tensor& prev_comb,
    const torch::Tensor& hc_fn,
    const torch::Tensor& hc_scale,
    const torch::Tensor& hc_base,
    const torch::Tensor& norm_weight,
    torch::Tensor& residual_out,
    torch::Tensor& x_normed,
    torch::Tensor& next_post,
    torch::Tensor& next_comb,
    torch::Tensor& part_ws,
    torch::Tensor& tickets,
    torch::Tensor& row_steps,
    double rms_eps,
    double hc_eps,
    double norm_eps,
    double hc_post_mult,
    int64_t splits_k_override,
    bool use_pdl,
    int64_t deadline_ns) {
    const int M = static_cast<int>(moe_fp32.size(0));
    if (M == 0) { g_next_comb_flags = 0; return; }

    const IpcRingState& st = g_rings[ring_id];
#if GLM53_C1_TP == 16
    TORCH_CHECK(st.world_size == 2 || st.world_size == 4 || st.world_size == 8 || st.world_size == 16, "ring not initialized");
#else
    TORCH_CHECK(st.world_size == 2 || st.world_size == 4 || st.world_size == 8, "ring not initialized");
#endif  // GLM53_C1_TP
    TORCH_CHECK(M <= st.max_m && M <= 32, "M exceeds max_m or 32");
    TORCH_CHECK(moe_fp32.scalar_type() == torch::kFloat32, "moe_fp32 must be fp32");
    TORCH_CHECK(deadline_ns > 0, "deadline_ns must be > 0");

    const int splits_k = (splits_k_override > 0) ? static_cast<int>(splits_k_override) : pick_splits_k_oneshot(M);

    oneshot_ar_mhc::OneshotArMhcParams p{};
    p.x_local = nullptr;
    p.moe_fp32 = moe_fp32.data_ptr<float>();
    p.moe_shared = (shared_output.has_value() && shared_output->defined())
        ? reinterpret_cast<const __nv_bfloat16*>(shared_output->data_ptr<at::BFloat16>())
        : nullptr;
    p.residual = reinterpret_cast<const __nv_bfloat16*>(residual.data_ptr<at::BFloat16>());
    p.prev_post = prev_post.data_ptr<float>();
    p.prev_comb = prev_comb.data_ptr<float>();
    p.hc_fn = hc_fn.data_ptr<float>();
    p.hc_scale = hc_scale.data_ptr<float>();
    p.hc_base = hc_base.data_ptr<float>();
    p.norm_weight = reinterpret_cast<const __nv_bfloat16*>(norm_weight.data_ptr<at::BFloat16>());
    p.residual_out = reinterpret_cast<__nv_bfloat16*>(residual_out.data_ptr<at::BFloat16>());
    p.x_normed = reinterpret_cast<__nv_bfloat16*>(x_normed.data_ptr<at::BFloat16>());
    p.next_post = next_post.data_ptr<float>();
    p.next_comb = next_comb.data_ptr<float>();
    p.part_ws = part_ws.data_ptr<float>();
    p.tickets = reinterpret_cast<uint32_t*>(tickets.data_ptr<int32_t>());
    fill_ring_ptrs(p, st);
    p.row_steps = reinterpret_cast<uint32_t*>(row_steps.data_ptr<int32_t>());
    p.slot_stride_u4 = st.slot_stride_u4;
    p.lane_stride_u4 = st.lane_stride_u4;
    p.M = M;
    p.deadline_ns = static_cast<unsigned long long>(deadline_ns);
    p.rms_eps = static_cast<float>(rms_eps);
    p.hc_eps = static_cast<float>(hc_eps);
    p.norm_eps = static_cast<float>(norm_eps);
    p.hc_post_mult = static_cast<float>(hc_post_mult);

    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    cudaError_t err = dispatch_ar_mhc(p, st, splits_k_override, use_pdl, stream, 2);
    TORCH_CHECK(err == cudaSuccess, "launch_oneshot_ar_mhc(deferred_fp32) failed: ", cudaGetErrorString(err));
}

void oneshot_ar_rmsnorm_run(
    int64_t ring_id,
    const torch::Tensor& x_local,
    const c10::optional<torch::Tensor>& residual_in,
    const torch::Tensor& norm_weight,
    torch::Tensor& x_normed,
    const c10::optional<torch::Tensor>& residual_out,
    torch::Tensor& row_steps,
    double norm_eps,
    bool use_pdl,
    int64_t deadline_ns) {
    const int M = static_cast<int>(x_local.size(0));
    if (M == 0) { g_next_comb_flags = 0; return; }

    const IpcRingState& st = g_rings[ring_id];
    TORCH_CHECK(st.world_size == 2 || st.world_size == 4, "ring not initialized");
    TORCH_CHECK(M <= st.max_m, "M exceeds max_m");
    TORCH_CHECK(deadline_ns > 0, "deadline_ns must be > 0");

    const bool has_res = residual_in.has_value();
    oneshot_ar_mhc::ArRmsNormParams p{};
    p.x_local = reinterpret_cast<const __nv_bfloat16*>(x_local.data_ptr<at::BFloat16>());
    p.residual_in = has_res ? reinterpret_cast<const __nv_bfloat16*>(residual_in->data_ptr<at::BFloat16>()) : nullptr;
    p.norm_weight = reinterpret_cast<const __nv_bfloat16*>(norm_weight.data_ptr<at::BFloat16>());
    p.x_normed = reinterpret_cast<__nv_bfloat16*>(x_normed.data_ptr<at::BFloat16>());
    p.residual_out = has_res ? reinterpret_cast<__nv_bfloat16*>(residual_out->data_ptr<at::BFloat16>()) : nullptr;
    p.my_buf = st.my_buf;
    p.peer_buf[0] = st.peer_buf[0];
    p.peer_buf[1] = st.peer_buf[1];
    p.peer_buf[2] = st.peer_buf[2];
    p.row_steps = reinterpret_cast<uint32_t*>(row_steps.data_ptr<int32_t>());
    p.slot_stride_u4 = st.slot_stride_u4;
    p.lane_stride_u4 = st.lane_stride_u4;
    p.deadline_ns = static_cast<unsigned long long>(deadline_ns);
    p.norm_eps = static_cast<float>(norm_eps);

    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    cudaError_t err = oneshot_ar_mhc::launch_ar_rmsnorm(p, M, st.world_size, has_res, use_pdl, stream);
    TORCH_CHECK(err == cudaSuccess, "launch_ar_rmsnorm failed: ", cudaGetErrorString(err));
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
#if GLM53_C1_TP >= 8
#if GLM53_C1_TP == 8
    m.def("kda_mcast8_ready", &kda_mcast8_ready);
    m.def("arm_kda_mcast8", &arm_kda_mcast8, "Prepare one persistent KDA exchange");
#else
    m.def("kda_mcast16_ready", &kda_mcast16_ready);
    m.def("arm_kda_mcast16", &arm_kda_mcast16, "Prepare one persistent KDA exchange");
    m.def("mnnvl16_ring_bytes", &mnnvl16_ring_bytes);
    m.def("init_mnnvl16_ring", &init_mnnvl16_ring);
#endif  // GLM53_C1_TP
#endif  // GLM53_C1_TP
    m.def("alloc_ipc_ring_buf", &alloc_ipc_ring_buf, "Allocate cudaMalloc IPC ring buffer and return handle");
    m.def("init_ipc_ring", &init_ipc_ring, "Initialize P2P rotating-sentinel IPC ring");
    m.def("oneshot_ar_mhc_run", &oneshot_ar_mhc_run, "Fused 1-shot AR + mHC Boundary");
    m.def("oneshot_deferred_moe_ar_mhc_run", &oneshot_deferred_moe_ar_mhc_run, "Fused Deferred MoE Finalize + AR + mHC Boundary");
    m.def("oneshot_deferred_fp32_ar_mhc_run", &oneshot_deferred_fp32_ar_mhc_run, "Fused Deferred FP32 Zero + Shared + AR + mHC Boundary");
    m.def("set_ar_mhc_next_comb_flags", &set_ar_mhc_next_comb_flags, "opt/ar-mhc: deferred-Sinkhorn flags for the next boundary launch");
    m.def("mnnvl8_ring_bytes", &mnnvl8_ring_bytes, "H80: bytes of the TP8 cluster ring for max_m");
    m.def("init_mnnvl8_ring", &init_mnnvl8_ring, "H80: (ring_id, rank, max_m, peer_ptrs[8], mcast_ptr) TP8 cluster ring");
    m.def("ar_mhc_cluster_will_run", &ar_mhc_cluster_will_run, "opt/ar-mhc: (m, world_size, use_pdl) -> cluster path taken");
    m.def("finalize_raw_comb", &finalize_raw_comb, "opt/ar-mhc: raw comb logits -> Sinkhorn comb");
    m.def("set_ar_mhc_ws_pad", &set_ar_mhc_ws_pad, "H48 bench: (bytes, world_size) -> [max_active, max_active_ws]");
    m.def("set_ar_mhc_ws_carveout", &set_ar_mhc_ws_carveout, "H48: (pct, world_size) -> [max_active, max_active_ws]");
    m.def("ar_mhc_cluster_max_active", &ar_mhc_cluster_max_active, "H48: (world_size) -> [max_active, max_active_ws]");
    m.def("ar_mhc_cluster_func_attrs", &ar_mhc_cluster_func_attrs, "H41: (world_size, deferred_mode) -> regs/smem/local of the cluster variants");
    m.def("get_ar_mhc_prof", &get_ar_mhc_prof, "opt/ar-mhc phase profiler table (needs -DARMHC_PROF)");
    m.def("set_ar_mhc_cluster_rpc", &set_ar_mhc_cluster_rpc, "H35: (rpc_max_m) -> [rpc_max_m, max_active_rpc]");
    m.def("ar_mhc_cluster_rpc_for", &ar_mhc_cluster_rpc_for, "H35: (m, world_size, use_pdl) -> rows per cluster");
    m.def("set_ar_mhc_cluster_mode", &set_ar_mhc_cluster_mode,
          "opt/ar-mhc: (enabled, flags, max_m, world_size) -> [enabled, flags, max_m, max_active_clusters]");
    m.def("oneshot_ar_rmsnorm_run", &oneshot_ar_rmsnorm_run, "Fused 1-shot AR + RMSNorm(4096)");
}
