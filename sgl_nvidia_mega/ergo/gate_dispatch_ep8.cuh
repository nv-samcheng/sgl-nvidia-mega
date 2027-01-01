// SPDX-License-Identifier: Apache-2.0
// Ergo EP8 predispatch with seven parallel matching phases.
// Selection uses integer operations only, after the canonical top-8 gate.
#pragma once

#include <tvm/ffi/container/tensor.h>

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>
#include <sgl_kernel/math.cuh>
#include <sgl_kernel/activation.cuh>
#include <sgl_kernel/algorithm.cuh>
#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/vec.cuh>
#include <sgl_kernel/warp.cuh>
#include <sgl_kernel/quantization/fp8.cuh>

namespace sglang::ergo {

inline constexpr uint32_t kBalThreads = 128;
inline constexpr uint32_t kBalWarps = kBalThreads / 32;
inline constexpr uint32_t kBalMaxRows = 256;  // all rows of one launch (<= 64 rows per rank)
inline constexpr uint32_t kBalRanks = 8;      // most EP ranks; tables are indexed with this stride
inline constexpr uint32_t kBalMaxOwnRows = 64;
// Output entries (row, top-k slot) of this rank written per thread of the last CTA.
inline constexpr uint32_t kBalOutPerThread = kBalMaxOwnRows * 8 / kBalThreads;
// Workspace words: arrival counter, int16 ids [kBalMaxRows][8], fp32 weights
// [kBalMaxRows][8], then the own_scores routes: int16 ids and fp32 weights [kBalMaxOwnRows][8].
inline constexpr uint32_t kBalWsIds = 1;
inline constexpr uint32_t kBalWsWeights = kBalWsIds + kBalMaxRows * 8 / 2;
inline constexpr uint32_t kBalWsOwnIds = kBalWsWeights + kBalMaxRows * 8;
inline constexpr uint32_t kBalWsOwnWeights = kBalWsOwnIds + kBalMaxOwnRows * 8 / 2;
inline constexpr uint32_t kBalWsWords = kBalWsOwnWeights + kBalMaxOwnRows * 8;

struct BalancedGateParams {
  const bf16_t* x;                // [rows_own, 8192] this rank's rows
  const float* scores;            // [total_rows, 256] router logits of every row
  const float* own_scores;        // optional [rows_own, 256]: logits of this rank's written routes
  const float* bias;              // [256]
  const int32_t* num_non_padded;  // optional, compared with an owner's local row index
  const int32_t* prim_phys;       // [256] physical id of the owner's slot
  const int32_t* alt_phys;        // [256] physical id of the replica slot, -1 if none
  const int32_t* pair_members;    // [64][4] experts of each (owner, replica) rank pair in fixed order, -1 pad
  int32_t* ws;                    // [kBalWsWords] zero-initialized, self-resetting
  fp8_e4m3_t* q;
  uint8_t* sf;
  int64_t* out_ids;
  float* out_weights;
  int32_t* votes;                 // optional [257]: live mode and 256 logical expert counts
  uint32_t rows_own;              // this rank's real rows (x.shape[0])
  uint32_t launch_rows;           // rows per rank of the launch
  uint32_t total_rows;            // all rows (every rank's slices)
  uint32_t route_ctas;            // total_rows, plus rows_own with own_scores
  uint32_t first;                 // this rank's first row (rank * launch_rows)
  uint32_t n_local;               // physical experts per rank
  uint32_t num_ranks;             // EP ranks (<= kBalRanks)
  uint32_t sf_stride;
};

SGL_DEVICE void route_row(const float (&sc)[8], const float (&bs)[8], bool masked, int16_t* ids_out,
                          float* w_out) {
  using namespace device;
  const uint32_t lane = threadIdx.x & 31u;
  if (masked) {
    if (lane < 8) {
      ids_out[lane] = -1;
      w_out[lane] = 0.0f;
    }
    return;
  }
  uint32_t key[8], orig[8];
  float val[8];
#pragma unroll
  for (uint32_t i = 0; i < 8; ++i) {
    const float x = activation::sigmoid(sc[i]);
    const float rank = x + bs[i];
    const auto bits = __float_as_uint((rank == rank) ? rank + 0.0f : -1e30f);
    const auto encoded = bits ^ (static_cast<uint32_t>(static_cast<int32_t>(bits) >> 31) | 0x80000000u);
    orig[i] = key[i] = encoded;
    val[i] = x;
  }
  merge_sort(key);
  uint32_t winning_key = 0, owner = 0, nth = 0;
  uint32_t last = 0, last_lane = 32, run = 0;
#pragma unroll
  for (uint32_t k = 0; k < 8; ++k) {
    const auto best = warp::reduce_max(key[0]);
    const auto src = warp::reduce_min(key[0] == best ? lane : 32u);
    run = best == last && src == last_lane ? run + 1 : 0;
    if (lane == k) {
      winning_key = best;
      owner = src;
      nth = run;
    }
    last = best;
    last_lane = src;
#pragma unroll
    for (uint32_t j = 0; j < 7; ++j) key[j] = lane == src ? key[j + 1] : key[j];
    key[7] = lane == src ? 0 : key[7];
  }
  // The stock gate reads the owner lane's keys and values from shared memory;
  // the same words by shuffle.
  uint32_t mask = 0;
  float owner_val[8];
#pragma unroll
  for (uint32_t i = 0; i < 8; ++i) {
    const uint32_t r = __shfl_sync(0xffffffffu, orig[i], owner);
    owner_val[i] = __shfl_sync(0xffffffffu, val[i], owner);
    mask |= (r == winning_key ? 1u : 0u) << i;
  }
  float weight = 0.0f;
  uint32_t index = 0;
  if (lane < 8) {
    for (uint32_t i = 0; i < nth; ++i) mask &= mask - 1;
    const uint32_t which = __ffs(mask) - 1;
    index = owner * 8 + which;
#pragma unroll
    for (uint32_t i = 0; i < 8; ++i) weight = (i == which) ? owner_val[i] : weight;
  }
  float sum = warp::reduce_sum<1, 8>(weight);
  const float norm = sum > 0.0f ? sum : 1.0f;
  float w;
  asm("div.full.f32 %0, %1, %2;" : "=f"(w) : "f"(weight), "f"(norm));
  if (lane < 8) {
    ids_out[lane] = static_cast<int16_t>(index);
    w_out[lane] = __fmul_rn(w * 2.8284271247461903f, 1.0f);
  }
}

SGL_DEVICE void route_one(const BalancedGateParams& p, uint32_t row) {
  const uint32_t lane = threadIdx.x & 31u;
  float sc[8], bs[8];
  {
    const float4* s4 = reinterpret_cast<const float4*>(p.scores + row * 256 + lane * 8);
    const float4* b4 = reinterpret_cast<const float4*>(p.bias + lane * 8);
    const float4 a = s4[0], b = s4[1], c = b4[0], d = b4[1];
    sc[0] = a.x; sc[1] = a.y; sc[2] = a.z; sc[3] = a.w; sc[4] = b.x; sc[5] = b.y; sc[6] = b.z; sc[7] = b.w;
    bs[0] = c.x; bs[1] = c.y; bs[2] = c.z; bs[3] = c.w; bs[4] = d.x; bs[5] = d.y; bs[6] = d.z; bs[7] = d.w;
  }
  const int32_t count = p.num_non_padded ? *p.num_non_padded : 0x7fffffff;
  const uint32_t owner = row / p.launch_rows, local = row % p.launch_rows;
  const uint32_t owner_rows = min(p.launch_rows, p.total_rows - owner * p.launch_rows);
  const bool masked = local >= owner_rows || static_cast<int32_t>(local) >= count;
  int16_t* ids = reinterpret_cast<int16_t*>(p.ws + kBalWsIds) + row * 8;
  float* w = reinterpret_cast<float*>(p.ws + kBalWsWeights) + row * 8;
  route_row(sc, bs, masked, ids, w);
}

// XOR partner phases are disjoint within a phase. Each pair occurs once.
// A rank owns 32 primary experts. Each replicated expert has just one alternative,
// with at most two alternatives from a given owner to a given destination.
struct Ep8Routes {
  uint32_t active[8];
  int32_t physical[256];
  int32_t alt[256];
  int32_t members[64][2];
  int16_t ids[64 * 8];
  float weights[64 * 8];
};

SGL_DEVICE void ep8_stage(Ep8Routes& q, const BalancedGateParams& p) {
  const unsigned t = threadIdx.x;
  if (t < 256) {
    q.physical[t] = p.prim_phys[t];
    q.alt[t] = p.alt_phys[t];
  }
  if (t < 8) q.active[t] = 0;
  if (t < 128) q.members[t / 2][t & 1] = p.pair_members[(t / 2) * 4 + (t & 1)];
}

SGL_DEVICE void ep8_choose(Ep8Routes& q, const BalancedGateParams& p) {
  const int rank = threadIdx.x;
  const uint32_t active = q.active[rank];
  int load = __popc(active);
  // All seven availability calculations depend only on the fixed active mask.
  // At least one direction transfers zero between each pair. Nonzero moves
  // only use the original owner's experts, never a peer's incoming experts.
  int e0[7], e1[7], a0[7], cap[7], count[7];
#pragma unroll
  for (int i = 0; i < 7; ++i) {
    const int pair = rank * 8 + (rank ^ (i + 1));
    e0[i] = q.members[pair][0];
    e1[i] = q.members[pair][1];
    a0[i] = (e0[i] >= 0) & ((active >> (e0[i] & 31)) & 1);
    cap[i] = a0[i] + ((e1[i] >= 0) & ((active >> (e1[i] & 31)) & 1));
  }
#pragma unroll
  for (int i = 0; i < 7; ++i) {
    const int packed = __shfl_xor_sync(0xffu, load * 8 + cap[i], i + 1, 8);
    const int peer_cap = packed & 7;
    const int diff = load - (packed >> 3);
    const int delta = min(cap[i], max(-peer_cap, diff / 2));
    load -= delta;
    count[i] = delta;
  }
#pragma unroll
  for (int i = 0; i < 7; ++i) {
    if (count[i] > 0 && a0[i]) q.physical[e0[i]] = q.alt[e0[i]];
    if (count[i] > a0[i]) q.physical[e1[i]] = q.alt[e1[i]];
  }
}

template <int Threads, bool Multi>
SGL_DEVICE void ep8_solve(Ep8Routes& q, const BalancedGateParams& p) {
  const unsigned t = threadIdx.x;
  const auto* g_ids = reinterpret_cast<const int16_t*>(p.ws + kBalWsIds);
  const auto* g_weights = reinterpret_cast<const float*>(p.ws + kBalWsWeights);
  for (unsigned i = t; i < p.total_rows * 8; i += Threads) {
    int e;
    if constexpr (Multi) {
      e = __ldcg(g_ids + i);
      q.ids[i] = e;
      q.weights[i] = __ldcg(g_weights + i);
    } else {
      e = q.ids[i];
    }
    if (e >= 0) atomicOr(q.active + (e >> 5), 1u << (e & 31));
  }
  __syncthreads();
  if (t < 8) ep8_choose(q, p);
  // One elected CTA owns all logical IDs for this step. Independent warps
  // record integer frequencies without participating in replica selection.
  if (p.votes && t >= 32 && t < 96) {
    const unsigned u = t - 32;
    const int mode = p.votes[0];
    if (mode == 1 && u < 32) {
      // One count per active expert. Only its primary owner contributes.
      const unsigned rank = p.first / p.launch_rows;
      if ((q.active[rank] >> u) & 1u) atomicAdd(p.votes + 1 + rank * 32 + u, 1);
    } else if (mode == 2 && u < p.rows_own * 8 && u + p.first * 8 < p.total_rows * 8) {
      // One count per occurrence. Only this rank's rows contribute.
      const int e = q.ids[u + p.first * 8];
      if (e >= 0) atomicAdd(p.votes + 1 + e, 1);
    }
  }
  __syncthreads();
  if (t < p.launch_rows * 8) {
    const unsigned i = t + p.first * 8;
    const bool live = t < p.rows_own * 8 && i < p.total_rows * 8;
    const int e = live ? q.ids[i] : -1;
    p.out_ids[t] = e < 0 ? int64_t{-1} : static_cast<int64_t>(q.physical[e]);
    p.out_weights[t] = live ? q.weights[i] : 0.0f;
  }
}

template <bool PDL, int Threads, bool Multi>
__global__ __launch_bounds__(Threads) void ergo_gate_ep8(const __grid_constant__ BalancedGateParams p) {
  using namespace device;
  PDLWaitPrimary<PDL>();
  const uint32_t route_ctas = Multi ? p.total_rows : 1;
  if (blockIdx.x < route_ctas) {
    __shared__ Ep8Routes q;
    __shared__ bool last;
    ep8_stage(q, p);
    if constexpr (Multi) {
      if (threadIdx.x < 32) route_one(p, blockIdx.x);
      __threadfence();
      __syncthreads();
      if (threadIdx.x == 0) last = atomicAdd(reinterpret_cast<uint32_t*>(p.ws), 1u) == route_ctas - 1;
      __syncthreads();
      if (last) {
        __threadfence();
        if (threadIdx.x == 0) p.ws[0] = 0;
        ep8_solve<Threads, true>(q, p);
      }
    } else {
      const uint32_t lane = threadIdx.x & 31;
      const int32_t count = p.num_non_padded ? *p.num_non_padded : 0x7fffffff;
      for (uint32_t row = threadIdx.x >> 5; row < p.total_rows; row += Threads / 32) {
        float sc[8], bs[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          sc[i] = p.scores[row * 256 + lane * 8 + i];
          bs[i] = p.bias[lane * 8 + i];
        }
        route_row(sc, bs, static_cast<int32_t>(row % p.launch_rows) >= count, q.ids + row * 8,
                  q.weights + row * 8);
      }
      __syncthreads();
      ep8_solve<Threads, false>(q, p);
    }
  } else {
    const uint32_t i = (blockIdx.x - route_ctas) * Threads + threadIdx.x;
    const uint32_t row = i / 1024;
    // The same vector, warp reduction, scale rounding and FP8 conversion as the
    // stock gate (mega_moe_pre_dispatch_kernel<32,...>).
    AlignedVector<bf16x2_t, 4> input;
    AlignedVector<fp8x2_e4m3_t, 4> output;
    input.load(p.x, i);
    float v[8];
    float amax = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const auto [x, y] = cast<fp32x2_t>(input[j]);
      v[2 * j] = x;
      v[2 * j + 1] = y;
      amax = fmaxf(amax, fmaxf(fabsf(x), fabsf(y)));
    }
    amax = fmaxf(warp::reduce_max<4>(amax), 1e-10f);
    const uint32_t exponent = fp8::cast_to_ue8m0(amax / math::FP8_E4M3_MAX);
    const float inv = __uint_as_float((254u - exponent) << 23);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      output[j] = fp8::pack_fp8(v[2 * j] * inv, v[2 * j + 1] * inv);
    }
    output.store(p.q, i);
    if ((i & 3u) == 0) p.sf[row * p.sf_stride + (i % 1024) / 4] = static_cast<uint8_t>(exponent);
  }
  PDLTriggerSecondary<PDL>();
}

template <bool PDL, int Schedule>
struct ErgoGateDispatchXor {
  using View = tvm::ffi::TensorView;
  static void run(const View x, const View scores, const View bias, const View prim_phys, const View alt_phys,
                  const View pair_members, const View workspace, const View q, const View sf, const View out_ids,
                  const View out_weights, int64_t launch_rows, int64_t first, int64_t n_local,
                  const tvm::ffi::Optional<View> num_non_padded, const tvm::ffi::Optional<View> votes,
                  const tvm::ffi::Optional<View> own_scores, int64_t num_ranks) {
    using namespace host;
    auto dev = SymbolicDevice{};
    dev.set_options<kDLGPU>();
    auto m = SymbolicSize{"tokens"};
    auto t = SymbolicSize{"all_rows"};
    auto cap = SymbolicSize{"capacity"};
    TensorMatcher({m, 8192}).with_dtype<bf16_t>().with_device(dev).ensure_alignment(16).verify(x);
    TensorMatcher({t, 256}).with_dtype<float>().with_device(dev).ensure_alignment(16).verify(scores);
    TensorMatcher({256}).with_dtype<float>().with_device(dev).ensure_alignment(16).verify(bias);
    TensorMatcher({256}).with_dtype<int32_t>().with_device(dev).verify(prim_phys);
    TensorMatcher({256}).with_dtype<int32_t>().with_device(dev).verify(alt_phys);
    TensorMatcher({256}).with_dtype<int32_t>().with_device(dev).verify(pair_members);
    TensorMatcher({kBalWsWords}).with_dtype<int32_t>().with_device(dev).ensure_alignment(16).verify(workspace);
    TensorMatcher({cap, 8192}).with_dtype<int8_t, fp8_e4m3_t>().with_device(dev).ensure_alignment(8).verify(q);
    TensorMatcher({cap, 64}).with_strides({-1, 1}).with_dtype<int32_t>().with_device(dev).verify(sf);
    TensorMatcher({cap, 8}).with_dtype<int64_t>().with_device(dev).verify(out_ids);
    TensorMatcher({cap, 8}).with_dtype<float>().with_device(dev).verify(out_weights);
    const auto rows_own = m.unwrap(), total = t.unwrap();
    RuntimeCheck(launch_rows >= 1 && launch_rows <= kBalMaxOwnRows && launch_rows <= cap.unwrap(),
                 "invalid Ergo launch rows");
    RuntimeCheck(num_ranks == 8, "invalid Ergo EP ranks");
    RuntimeCheck(rows_own <= launch_rows && total >= 1 && total <= kBalMaxRows && total <= num_ranks * launch_rows,
                 "invalid Ergo balanced rows");
    RuntimeCheck(first >= 0 && first % launch_rows == 0 && first < num_ranks * launch_rows, "invalid Ergo first row");
    RuntimeCheck(n_local == 36 || n_local == 40, "invalid Ergo local experts");
    RuntimeCheck(sf.stride(0) >= 64 && sf.stride(0) <= 1048576, "invalid Ergo scale stride");
    const int32_t* count = nullptr;
    if (num_non_padded.has_value()) {
      const auto& n = num_non_padded.value();
      RuntimeCheck(is_type<int32_t>(n.dtype()) && n.numel() == 1 && n.device().device_type == kDLCUDA &&
                       n.device().device_id == x.device().device_id,
                   "invalid Ergo padding count");
      count = static_cast<const int32_t*>(n.data_ptr());
    }
    const float* own_ptr = nullptr;
    if (own_scores.has_value()) {
      TensorMatcher({m, 256}).with_dtype<float>().with_device(dev).ensure_alignment(16).verify(own_scores.value());
      own_ptr = static_cast<const float*>(own_scores.value().data_ptr());
    }
    int32_t* votes_ptr = nullptr;
    if (votes.has_value()) {
      TensorMatcher({257}).with_dtype<int32_t>().with_device(dev).verify(votes.value());
      votes_ptr = static_cast<int32_t*>(votes.value().data_ptr());
    }
    const BalancedGateParams p{
        static_cast<const bf16_t*>(x.data_ptr()), static_cast<const float*>(scores.data_ptr()), own_ptr,
        static_cast<const float*>(bias.data_ptr()), count, static_cast<const int32_t*>(prim_phys.data_ptr()),
        static_cast<const int32_t*>(alt_phys.data_ptr()), static_cast<const int32_t*>(pair_members.data_ptr()),
        static_cast<int32_t*>(workspace.data_ptr()), static_cast<fp8_e4m3_t*>(q.data_ptr()),
        static_cast<uint8_t*>(sf.data_ptr()), static_cast<int64_t*>(out_ids.data_ptr()),
        static_cast<float*>(out_weights.data_ptr()), votes_ptr, static_cast<uint32_t>(rows_own),
        static_cast<uint32_t>(launch_rows), static_cast<uint32_t>(total),
        static_cast<uint32_t>(total + (own_ptr != nullptr ? rows_own : 0)), static_cast<uint32_t>(first),
        static_cast<uint32_t>(n_local), static_cast<uint32_t>(num_ranks), static_cast<uint32_t>(sf.stride(0) * 4)};
    RuntimeCheck((num_ranks == 8) && total <= 64 && launch_rows <= 8 && !own_ptr, "invalid EP8 fast shape");
    constexpr bool multi = Schedule == 3;
    constexpr int threads = Schedule == 2 ? 512 : (Schedule == 4 ? 1024 : 256);
    const auto blocks = (multi ? p.total_rows : 1u) + (p.rows_own * 1024) / threads;
    LaunchKernel(blocks, threads, dev.unwrap()).enable_pdl(PDL)(ergo_gate_ep8<PDL, threads, multi>, p);
  }
};
} // namespace sglang::ergo
