// SPDX-License-Identifier: Apache-2.0
// Ergo MegaMoE gate + dispatch with replicated experts (SGLANG_OPT_ERGO_EP_REPLICAS).
//
// Every EP rank holds every token row (attention TP), so this rank can rank the
// top-8 experts of ALL rows of the launch (one CTA per row) with exactly the arithmetic of
// gate_dispatch.cuh (same sigmoid, bias, key encoding, tie order, renormalization
// and scale), count each logical expert's routes over all rows, and then choose
// one physical replica per active logical expert for this step. The choice is a
// deterministic count-level balance over unique experts (balance_and_write), so
// every rank computes the same choice. With own_scores, the choice reads the
// all-row scores (any logits that are identical on every rank) and this rank's
// rows are routed from own_scores (the stock router's logits). Only this rank's own rows are
// written: their logical routes and weights are bit-identical to the stock gate;
// only the expert id is replaced by the physical id of the chosen replica, which
// holds the same weights and the same per-expert gain. The last routing CTA to
// finish (a self-resetting arrival counter) makes the choice and writes this
// rank's rows. Remaining CTAs quantize this rank's own rows exactly like the
// stock gate.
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
  int32_t* stats;                 // optional [16]: per-rank loads, then phase clocks (debug)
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

// This rank's row `local` from own_scores: the routes the stock gate writes.
SGL_DEVICE void route_own(const BalancedGateParams& p, uint32_t local) {
  const uint32_t lane = threadIdx.x & 31u;
  float sc[8], bs[8];
  {
    const float4* s4 = reinterpret_cast<const float4*>(p.own_scores + local * 256 + lane * 8);
    const float4* b4 = reinterpret_cast<const float4*>(p.bias + lane * 8);
    const float4 a = s4[0], b = s4[1], c = b4[0], d = b4[1];
    sc[0] = a.x; sc[1] = a.y; sc[2] = a.z; sc[3] = a.w; sc[4] = b.x; sc[5] = b.y; sc[6] = b.z; sc[7] = b.w;
    bs[0] = c.x; bs[1] = c.y; bs[2] = c.z; bs[3] = c.w; bs[4] = d.x; bs[5] = d.y; bs[6] = d.z; bs[7] = d.w;
  }
  const int32_t count = p.num_non_padded ? *p.num_non_padded : 0x7fffffff;
  const bool masked = static_cast<int32_t>(local) >= count;
  int16_t* ids = reinterpret_cast<int16_t*>(p.ws + kBalWsOwnIds) + local * 8;
  float* w = reinterpret_cast<float*>(p.ws + kBalWsOwnWeights) + local * 8;
  route_row(sc, bs, masked, ids, w);
}

// Runs in the last routing CTA, after every row's routes are in the workspace.
// Count-level balance: all active experts start on their owner; while the most
// loaded rank a (lowest index among ties) can hand replicated experts to a rank b
// with a load at least two lower (the least loaded such rank, lowest index among
// ties), move min(available, (L[a] - L[b]) / 2) of them. Then the first M[a][b]
// active experts of each (owner a, replica b) pair in the fixed order take their
// replica (pair members are listed in that order).
struct BalancedTables {
  int16_t prim[256], alt[256];
  uint8_t ra[256], rb[256];
  int16_t pairs[256];
};

// Warps 1.. of every routing CTA stage the per-expert tables while warp 0 routes;
// only the last CTA to arrive uses them.
SGL_DEVICE void load_tables(const BalancedGateParams& p, BalancedTables& tb) {
  const int32_t n_local = static_cast<int32_t>(p.n_local);
  for (uint32_t e = threadIdx.x - 32; e < 256; e += kBalThreads - 32) {
    const int32_t pr = p.prim_phys[e], al = p.alt_phys[e];
    tb.prim[e] = static_cast<int16_t>(pr);
    tb.alt[e] = static_cast<int16_t>(al);
    tb.ra[e] = static_cast<uint8_t>(pr / n_local);
    tb.rb[e] = al >= 0 ? static_cast<uint8_t>(al / n_local) : 0xFF;
    tb.pairs[e] = static_cast<int16_t>(p.pair_members[e]);
  }
}

SGL_DEVICE void balance_and_write(const BalancedGateParams& p, const BalancedTables& tb) {
  __shared__ int16_t s_ids[kBalMaxRows * 8];
  __shared__ int32_t s_count[256];
  __shared__ uint8_t s_use_alt[256];
  __shared__ int32_t s_load[kBalRanks];
  __shared__ int32_t s_avail[kBalRanks * kBalRanks], s_moves[kBalRanks * kBalRanks];
  __shared__ long long s_t[6];
  const uint32_t tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5;
  if (tid == 0) s_t[0] = clock64();
  // This thread's output entries tid + j * kBalThreads: fetch their routes now.
  const bool own = p.own_scores != nullptr;
  const float* g_w = reinterpret_cast<const float*>(p.ws + (own ? kBalWsOwnWeights : kBalWsWeights));
  const int16_t* g_oid = reinterpret_cast<const int16_t*>(p.ws + (own ? kBalWsOwnIds : kBalWsIds));
  float out_w[kBalOutPerThread];
  int32_t out_e[kBalOutPerThread];
#pragma unroll
  for (uint32_t j = 0; j < kBalOutPerThread; ++j) {
    const uint32_t o = tid + j * kBalThreads, out_local = o >> 3, out_row = p.first + out_local;
    const bool live = o < p.launch_rows * 8 && out_local < p.rows_own && out_row < p.total_rows;
    const uint32_t at = own ? o : out_row * 8 + (o & 7);
    out_w[j] = live ? __ldcg(g_w + at) : 0.0f;
    out_e[j] = live ? __ldcg(g_oid + at) : -1;
  }
  const int16_t* g_ids = reinterpret_cast<const int16_t*>(p.ws + kBalWsIds);
  // Other CTAs' routes: L2 reads (no stale L1 lines), ordered by their fences.
  for (uint32_t i = tid; i < p.total_rows * 8; i += kBalThreads) s_ids[i] = __ldcg(g_ids + i);
  for (uint32_t e = tid; e < 256; e += kBalThreads) {
    s_count[e] = 0;
    s_use_alt[e] = 0;
  }
  if (tid < kBalRanks) s_load[tid] = 0;
  if (tid < kBalRanks * kBalRanks) {
    s_avail[tid] = 0;
    s_moves[tid] = 0;
  }
  __syncthreads();
  if (tid == 0) s_t[1] = clock64();
  for (uint32_t i = tid; i < p.total_rows * 8; i += kBalThreads) {
    const int32_t e = s_ids[i];
    if (e >= 0) atomicAdd(&s_count[e], 1);
  }
  __syncthreads();
  for (uint32_t e = tid; e < 256; e += kBalThreads)
    if (s_count[e] > 0) atomicAdd(&s_load[tb.ra[e]], 1);
  // Active experts of each (owner, replica) pair; a pair holds at most 4.
  if (tid < kBalRanks * kBalRanks) {
    int32_t n = 0;
#pragma unroll
    for (uint32_t m = 0; m < 4; ++m) {
      const int32_t e = tb.pairs[tid * 4 + m];
      n += (e >= 0 && s_count[e] > 0) ? 1 : 0;
    }
    s_avail[tid] = n;
  }
  __syncthreads();
  if (tid == 0) s_t[2] = clock64();
  if (warp == 0) {
    // Lanes 0..7 own one rank's load; a move takes k = min(available, gap / 2)
    // experts from the most loaded rank to the least loaded rank it can reach.
    const bool rank_lane = lane < p.num_ranks;
    int32_t load = rank_lane ? s_load[lane] : 0;
#pragma unroll 1
    for (uint32_t it = 0; it < 64; ++it) {
      const uint32_t kmax = rank_lane ? (static_cast<uint32_t>(load) << 3) | (7u - lane) : 0u;
      const uint32_t best = __reduce_max_sync(0xffffffffu, kmax);
      const uint32_t a = 7u - (best & 7u);
      const int32_t la = static_cast<int32_t>(best >> 3);
      const int32_t av = rank_lane ? s_avail[a * kBalRanks + lane] : 0;
      const uint32_t kmin = av > 0 ? (static_cast<uint32_t>(load) << 3) | lane : 0xffffffffu;
      const uint32_t low = __reduce_min_sync(0xffffffffu, kmin);
      if (low == 0xffffffffu) break;
      const uint32_t b = low & 7u;
      const int32_t lb = static_cast<int32_t>(low >> 3);
      if (lb + 1 >= la) break;
      const int32_t avail_ab = __shfl_sync(0xffffffffu, av, b);
      const int32_t k = min(avail_ab, (la - lb) / 2);
      load += (lane == a ? -k : 0) + (lane == b ? k : 0);
      if (lane == 0) {
        s_moves[a * kBalRanks + b] += k;
        s_avail[a * kBalRanks + b] -= k;
      }
      __syncwarp();
    }
    if (p.stats != nullptr && lane < kBalRanks) p.stats[lane] = rank_lane ? load : 0;
    // Every routing CTA has arrived and only this CTA reads the counter now.
    if (lane == 0) p.ws[0] = 0;
  }
  __syncthreads();
  if (tid == 0) s_t[3] = clock64();
  // The first moves[a][b] active experts of each pair, in the fixed order, move.
  if (tid < kBalRanks * kBalRanks) {
    int32_t left = s_moves[tid];
#pragma unroll
    for (uint32_t m = 0; m < 4; ++m) {
      const int32_t e = tb.pairs[tid * 4 + m];
      if (e >= 0 && s_count[e] > 0) {
        s_use_alt[e] = left > 0 ? 1 : 0;
        --left;
      }
    }
  }
  __syncthreads();
  if (tid == 0) s_t[4] = clock64();
  // This rank's rows: physical ids of the chosen replicas, stock weights.
#pragma unroll
  for (uint32_t j = 0; j < kBalOutPerThread; ++j) {
    const uint32_t o = tid + j * kBalThreads;
    if (o < p.launch_rows * 8) {
      const int32_t e = out_e[j];
      p.out_ids[o] = e >= 0 ? static_cast<int64_t>(s_use_alt[e] ? tb.alt[e] : tb.prim[e]) : int64_t{-1};
      p.out_weights[o] = out_w[j];
    }
  }
  if (p.stats != nullptr && tid == 0) {
    s_t[5] = clock64();
    for (uint32_t k = 1; k < 6; ++k) p.stats[8 + k] = static_cast<int32_t>(s_t[k] - s_t[k - 1]);
  }
}

template <bool PDL>
__global__ __launch_bounds__(kBalThreads) void ergo_gate_dispatch_balanced(const __grid_constant__ BalancedGateParams p) {
  using namespace device;
  PDLWaitPrimary<PDL>();
  if (blockIdx.x < p.route_ctas) {
    __shared__ bool s_last;
    __shared__ BalancedTables s_tables;
    if (threadIdx.x < 32) {
      if (blockIdx.x < p.total_rows) {
        route_one(p, blockIdx.x);
      } else {
        route_own(p, blockIdx.x - p.total_rows);
      }
    } else {
      load_tables(p, s_tables);
    }
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) s_last = atomicAdd(reinterpret_cast<uint32_t*>(p.ws), 1u) == p.route_ctas - 1;
    __syncthreads();
    if (s_last) {
      __threadfence();
      balance_and_write(p, s_tables);
    }
  } else {
    const uint32_t i = (blockIdx.x - p.route_ctas) * kBalThreads + threadIdx.x;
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

template <bool PDL>
struct ErgoGateDispatchBalanced {
  using View = tvm::ffi::TensorView;
  static void run(const View x, const View scores, const View bias, const View prim_phys, const View alt_phys,
                  const View pair_members, const View workspace, const View q, const View sf, const View out_ids,
                  const View out_weights, int64_t launch_rows, int64_t first, int64_t n_local,
                  const tvm::ffi::Optional<View> num_non_padded, const tvm::ffi::Optional<View> stats,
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
    RuntimeCheck(num_ranks >= 2 && num_ranks <= kBalRanks, "invalid Ergo EP ranks");
    RuntimeCheck(rows_own <= launch_rows && total >= 1 && total <= kBalMaxRows && total <= num_ranks * launch_rows,
                 "invalid Ergo balanced rows");
    RuntimeCheck(first >= 0 && first % launch_rows == 0 && first < num_ranks * launch_rows, "invalid Ergo first row");
    RuntimeCheck(n_local >= 32 && n_local <= 128, "invalid Ergo local experts");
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
    int32_t* stats_ptr = nullptr;
    if (stats.has_value()) {
      const auto& s = stats.value();
      RuntimeCheck(is_type<int32_t>(s.dtype()) && s.numel() >= 16, "invalid Ergo balance stats");
      stats_ptr = static_cast<int32_t*>(s.data_ptr());
    }
    const BalancedGateParams p{
        static_cast<const bf16_t*>(x.data_ptr()), static_cast<const float*>(scores.data_ptr()), own_ptr,
        static_cast<const float*>(bias.data_ptr()), count, static_cast<const int32_t*>(prim_phys.data_ptr()),
        static_cast<const int32_t*>(alt_phys.data_ptr()), static_cast<const int32_t*>(pair_members.data_ptr()),
        static_cast<int32_t*>(workspace.data_ptr()), static_cast<fp8_e4m3_t*>(q.data_ptr()),
        static_cast<uint8_t*>(sf.data_ptr()), static_cast<int64_t*>(out_ids.data_ptr()),
        static_cast<float*>(out_weights.data_ptr()), stats_ptr, static_cast<uint32_t>(rows_own),
        static_cast<uint32_t>(launch_rows), static_cast<uint32_t>(total),
        static_cast<uint32_t>(total + (own_ptr != nullptr ? rows_own : 0)), static_cast<uint32_t>(first),
        static_cast<uint32_t>(n_local), static_cast<uint32_t>(num_ranks), static_cast<uint32_t>(sf.stride(0) * 4)};
    const auto blocks = p.route_ctas + (p.rows_own * 1024) / kBalThreads;
    LaunchKernel(blocks, kBalThreads, dev.unwrap()).enable_pdl(PDL)(ergo_gate_dispatch_balanced<PDL>, p);
  }
};

}  // namespace sglang::ergo
