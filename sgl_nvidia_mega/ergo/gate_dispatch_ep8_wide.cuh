// SPDX-License-Identifier: Apache-2.0
// Ergo EP8 predispatch with seven parallel matching phases for up to 512 rows.
// The top-8 gate and the FP8 conversion are those of gate_dispatch_ep8.cuh.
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

namespace sglang::ergo_wide {

inline constexpr uint32_t kBalMaxRows = 512;  // all rows of one launch
inline constexpr uint32_t kBalWsWords = 3841;  // shared with the other balanced gates

struct BalancedGateParams {
  const bf16_t* x;                // [rows_own, 8192] this rank's rows
  const float* scores;            // [total_rows, 256] router logits of every row
  const float* own_scores;        // optional [rows_own, 256]: logits of this rank's written routes
  const float* bias;              // [256]
  const int32_t* num_non_padded;  // optional bound on the routed rows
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
  uint32_t route_ctas;            // routed rows: total_rows, plus rows_own with own_scores
  uint32_t first;                 // this rank's first row (rank * launch_rows)
  uint32_t n_local;               // physical experts per rank
  uint32_t shift;                 // log2 of the MegaMoE M tile, 16 to count distinct experts
  uint32_t sf_stride;
  uint32_t fitted;                // 1: fitted cost of each expert instead of its tile count
  uint32_t global_bound;          // num_non_padded bounds the global row index, else each owner's local one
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

// ---- Wide EP8 selection -------------------------------------------------------------
// Every routing CTA routes `Rows` rows (one per warp) into the workspace. The last CTA
// to arrive counts the routes of each logical expert and assigns each active expert
// wholly to its owner or to its one replica. Load is the number of MegaMoE M tiles
// (ceil(routes / tile)); tile 0 counts distinct experts, as gate_dispatch_ep8.cuh does.
// With `fitted` the load follows measured MegaMoE time: an expert's first tile costs
// about twice each further one, and every 32 routes add a little.

inline constexpr uint32_t kWideThreads = 256;
inline constexpr uint32_t kWideMaxOwnRows = kBalMaxRows / 8;
// Word offsets inside the shared workspace. Word 0 is the arrival counter of every
// balanced gate; the rest holds no state between launches.
inline constexpr uint32_t kWideIds = 4;                             // int16 [512][8]
inline constexpr uint32_t kWideOwnIds = kWideIds + kBalMaxRows * 4;  // int16 [64][8]
static_assert(kWideOwnIds + kWideMaxOwnRows * 4 <= kBalWsWords);

struct WideTables {
  uint32_t count[256];
  int32_t physical[256];
  int32_t alt[256];
  int32_t members[64][2];
  uint32_t load[8];
  int32_t mode;
  bool last;
};

// Which of a pair's two members (weights a, b) the heavier rank hands over to close
// a gap g >= 0. Minimizes |g - 2 * moved| and keeps the earlier option on ties, so
// with unit weights it makes the choices of gate_dispatch_ep8.cuh.
SGL_DEVICE int wide_pick(int g, int a, int b) {
  int best = g, pick = 0;
  int r = abs(g - 2 * a);
  if (r < best) { best = r; pick = 1; }
  r = abs(g - 2 * b);
  if (r < best) { best = r; pick = 2; }
  r = abs(g - 2 * (a + b));
  if (r < best) pick = 3;
  return pick;
}

SGL_DEVICE uint32_t wide_weight(uint32_t count, uint32_t shift, uint32_t fitted) {
  if (fitted) {
    // At most 16 + 7 * 15 + 16 = 137.
    return count ? 16u + 7u * ((count - 1u) >> shift) + ((count + 15u) >> 5) : 0u;
  }
  return (count + (1u << shift) - 1u) >> shift;
}

// Lanes 0..7. Tiles hold at least a sixteenth of the rows, so a member weighs under
// 256 and a rank under 32768: load and both weights fit one word.
SGL_DEVICE void wide_choose(WideTables& q, uint32_t shift, uint32_t fitted) {
  const int rank = threadIdx.x;
  int load = static_cast<int>(q.load[rank]);
  int e0[7], e1[7], a[7], b[7], pick[7];
#pragma unroll
  for (int i = 0; i < 7; ++i) {
    const int pair = rank * 8 + (rank ^ (i + 1));
    e0[i] = q.members[pair][0];
    e1[i] = q.members[pair][1];
  }
#pragma unroll
  for (int i = 0; i < 7; ++i) {
    a[i] = e0[i] >= 0 ? static_cast<int>(wide_weight(q.count[e0[i] & 255], shift, fitted)) : 0;
    b[i] = e1[i] >= 0 ? static_cast<int>(wide_weight(q.count[e1[i] & 255], shift, fitted)) : 0;
  }
#pragma unroll
  for (int i = 0; i < 7; ++i) {
    const int packed = __shfl_xor_sync(0xffu, (load << 16) | (a[i] << 8) | b[i], i + 1, 8);
    const int g = load - (packed >> 16);
    // Both ranks evaluate the heavier one's choice.
    const bool out = g > 0;
    const int ha = out ? a[i] : (packed >> 8) & 255, hb = out ? b[i] : packed & 255;
    const int k = wide_pick(abs(g), ha, hb);
    const int moved = ((k & 1) ? ha : 0) + ((k & 2) ? hb : 0);
    load += out ? -moved : moved;
    pick[i] = out ? k : 0;
  }
#pragma unroll
  for (int i = 0; i < 7; ++i) {
    if (pick[i] & 1) q.physical[e0[i]] = q.alt[e0[i]];
    if (pick[i] & 2) q.physical[e1[i]] = q.alt[e1[i]];
  }
}

SGL_DEVICE void wide_route(const BalancedGateParams& p, uint32_t index, float* w) {
  const uint32_t lane = threadIdx.x & 31u;
  const bool extra = index >= p.total_rows;
  const uint32_t row = extra ? index - p.total_rows : index;
  const float* scores = extra ? p.own_scores : p.scores;
  float sc[8], bs[8];
  {
    const float4* s4 = reinterpret_cast<const float4*>(scores + row * 256 + lane * 8);
    const float4* b4 = reinterpret_cast<const float4*>(p.bias + lane * 8);
    const float4 a = s4[0], b = s4[1], c = b4[0], d = b4[1];
    sc[0] = a.x; sc[1] = a.y; sc[2] = a.z; sc[3] = a.w; sc[4] = b.x; sc[5] = b.y; sc[6] = b.z; sc[7] = b.w;
    bs[0] = c.x; bs[1] = c.y; bs[2] = c.z; bs[3] = c.w; bs[4] = d.x; bs[5] = d.y; bs[6] = d.z; bs[7] = d.w;
  }
  const int32_t count = p.num_non_padded ? *p.num_non_padded : 0x7fffffff;
  const uint32_t bound_row = p.global_bound ? (extra ? p.first + row : row) : (extra ? row : row % p.launch_rows);
  const bool own = extra || (!p.own_scores && row >= p.first && row < p.first + p.rows_own);
  int16_t* dst = reinterpret_cast<int16_t*>(p.ws + (extra ? kWideOwnIds : kWideIds)) + row * 8;
  float* wdst = own ? p.out_weights + (extra ? row : row - p.first) * 8 : w;
  route_row(sc, bs, static_cast<int32_t>(bound_row) >= count, dst, wdst);
}

// Span: rows each thread of the last CTA counts (256 or 512 rows in all).
template <bool PDL, int Rows, int Span>
__global__ __launch_bounds__(kWideThreads) void ergo_gate_ep8_wide(const __grid_constant__ BalancedGateParams p) {
  using namespace device;
  static_assert(Rows >= 1 && Rows <= 6);
  PDLWaitPrimary<PDL>();
  const uint32_t route_ctas = (p.route_ctas + Rows - 1) / Rows;
  const uint32_t t = threadIdx.x;
  if (blockIdx.x < route_ctas) {
    __shared__ WideTables q;
    __shared__ float s_w[Rows][8];
    const uint32_t warp = t >> 5;
    if (warp < Rows) {
      const uint32_t index = blockIdx.x * Rows + warp;
      if (index < p.route_ctas) {
        wide_route(p, index, s_w[warp]);
        __threadfence();
      }
    } else {
      // The other warps stage the tables while the rows are routed.
      const uint32_t u = t - Rows * 32, n = kWideThreads - Rows * 32;
      for (uint32_t e = u; e < 256; e += n) {
        q.physical[e] = p.prim_phys[e];
        q.alt[e] = p.alt_phys[e];
        q.count[e] = 0;
      }
      for (uint32_t e = u; e < 128; e += n) q.members[e / 2][e & 1] = p.pair_members[(e / 2) * 4 + (e & 1)];
      if (u == 0) q.mode = p.votes ? p.votes[0] : 0;
    }
    __syncthreads();
    if (t == 0) q.last = atomicAdd(reinterpret_cast<uint32_t*>(p.ws), 1u) == route_ctas - 1;
    __syncthreads();
    if (q.last) {
      __threadfence();
      if (t == 0) p.ws[0] = 0;
      const auto* g_ids = reinterpret_cast<const uint4*>(p.ws + kWideIds);
      const int16_t* own_ids = p.own_scores ? reinterpret_cast<const int16_t*>(p.ws + kWideOwnIds)
                                            : reinterpret_cast<const int16_t*>(p.ws + kWideIds) + p.first * 8;
      uint4 packed[Span];
      int own[Span];
#pragma unroll
      for (int j = 0; j < Span; ++j) {
        // Consecutive rows of one request share experts: spread them over warps.
        const uint32_t src = (t & 7u) * (32u * Span) + (t >> 3) + 32u * j;
        packed[j] = src < p.total_rows ? __ldcg(g_ids + src) : make_uint4(~0u, ~0u, ~0u, ~0u);
        const uint32_t o = t + kWideThreads * j;
        own[j] = o < p.rows_own * 8 ? __ldcg(own_ids + o) : -1;
      }
      const int mode = q.mode;
#pragma unroll
      for (int j = 0; j < Span; ++j) {
        const uint32_t words[4] = {packed[j].x, packed[j].y, packed[j].z, packed[j].w};
#pragma unroll
        for (int k = 0; k < 8; ++k) {
          const uint32_t e = (words[k / 2] >> (16 * (k & 1))) & 0xffffu;
          if (e < 256u) atomicAdd(q.count + e, 1u);
        }
        // One count per occurrence of this rank's written routes.
        if (mode == 2 && own[j] >= 0) atomicAdd(p.votes + 1 + own[j], 1);
      }
      __syncthreads();
      // Warp r sums the load of rank r's 32 experts.
      const uint32_t shift = p.shift;
      const uint32_t mine = q.count[t];
      const uint32_t sum = __reduce_add_sync(0xffffffffu, wide_weight(mine, shift, p.fitted));
      if ((t & 31u) == 0) q.load[warp] = sum;
      // One count per active expert, from its primary owner.
      if (mode == 1 && mine && warp == p.first / p.launch_rows) atomicAdd(p.votes + 1 + t, 1);
#pragma unroll
      for (int j = 0; j < Span; ++j) {
        const uint32_t o = t + kWideThreads * j;
        if (o < p.launch_rows * 8 && o >= p.rows_own * 8) p.out_weights[o] = 0.0f;
      }
      __syncthreads();
      if (t < 8) wide_choose(q, shift, p.fitted);
      __syncthreads();
#pragma unroll
      for (int j = 0; j < Span; ++j) {
        const uint32_t o = t + kWideThreads * j;
        if (o < p.launch_rows * 8) p.out_ids[o] = own[j] < 0 ? int64_t{-1} : static_cast<int64_t>(q.physical[own[j]]);
      }
    }
  } else {
    const uint32_t i = (blockIdx.x - route_ctas) * kWideThreads + t;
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

template <bool PDL, int Rows>
struct ErgoGateDispatchWide {
  using View = tvm::ffi::TensorView;
  static void run(const View x, const View scores, const View bias, const View prim_phys, const View alt_phys,
                  const View pair_members, const View workspace, const View q, const View sf, const View out_ids,
                  const View out_weights, int64_t launch_rows, int64_t first, int64_t n_local, int64_t tile,
                  const tvm::ffi::Optional<View> num_non_padded, const tvm::ffi::Optional<View> votes,
                  const tvm::ffi::Optional<View> own_scores, int64_t global_bound, int64_t fitted) {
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
    const int64_t rows_own = m.unwrap(), total = t.unwrap();
    RuntimeCheck(launch_rows >= 1 && launch_rows <= kWideMaxOwnRows && launch_rows <= cap.unwrap(),
                 "invalid Ergo launch rows");
    RuntimeCheck(total >= 1 && total <= kBalMaxRows && launch_rows == (total + 7) / 8, "invalid Ergo wide rows");
    RuntimeCheck(first >= 0 && first % launch_rows == 0 && first < 8 * launch_rows, "invalid Ergo first row");
    const int64_t expect = total > first ? (total - first < launch_rows ? total - first : launch_rows) : 0;
    RuntimeCheck(rows_own == expect, "invalid Ergo own rows");
    RuntimeCheck(n_local == 36 || n_local == 40, "invalid Ergo local experts");
    RuntimeCheck(tile == 0 || (tile >= 16 && tile <= 1024 && (tile & (tile - 1)) == 0 && total <= 16 * tile),
                 "invalid Ergo tile");
    RuntimeCheck(!fitted || tile >= 16, "fitted Ergo load needs a tile");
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
        static_cast<uint32_t>(n_local), tile ? static_cast<uint32_t>(__builtin_ctzll(tile)) : 16u, static_cast<uint32_t>(sf.stride(0) * 4), fitted ? 1u : 0u, global_bound ? 1u : 0u};
    const auto blocks = (p.route_ctas + Rows - 1) / Rows + (p.rows_own * 1024) / kWideThreads;
    if (total <= kWideThreads) {
      LaunchKernel(blocks, kWideThreads, dev.unwrap()).enable_pdl(PDL)(ergo_gate_ep8_wide<PDL, Rows, 1>, p);
    } else {
      LaunchKernel(blocks, kWideThreads, dev.unwrap()).enable_pdl(PDL)(ergo_gate_ep8_wide<PDL, Rows, 2>, p);
    }
  }
};
}  // namespace sglang::ergo_wide
