// SPDX-License-Identifier: Apache-2.0
// Ergo EP8 predispatch with per-step replica choice from exchanged routes.
// Each rank routes only its own rows and pushes their eight expert ids to every
// rank as epoch-tagged words. One CTA per rank collects all rows, runs the
// selection of gate_dispatch_ep8_wide.cuh and writes this rank's physical ids.
// The top-8 gate and the FP8 conversion are those of gate_dispatch_ep8.cuh.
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


namespace sglang::ergo_xchg {

inline constexpr uint32_t kThreads = 512;
inline constexpr uint32_t kMaxOwn = 128;  // rows per rank
// Inbox of each rank: [2 parities][8 sources][kMaxOwn rows][2 words].
// A word is (tag << 32) | four 8-bit expert ids. A row without routes sends zeros;
// a routed row's ids are distinct.
inline constexpr uint32_t kHalf = 8 * kMaxOwn * 2;
inline constexpr uint32_t kInboxWords = 2 * kHalf;

struct XchgParams {
  const bf16_t* x;                // [rows_own, 8192]
  const float* scores;            // [rows_own, 256]
  const float* bias;              // [256]
  const int32_t* num_non_padded;  // optional bound
  const int32_t* prim_phys;       // [256]
  const int32_t* alt_phys;        // [256]
  const int32_t* pair_members;    // [64][4]
  fp8_e4m3_t* q;
  uint8_t* sf;
  int64_t* out_ids;
  float* out_weights;
  int32_t* votes;                 // optional [257]
  uint64_t* peer[8];
  uint64_t* mc;                   // multicast alias of the inbox, or null
  uint32_t* epoch;
  uint32_t rank;
  uint32_t rows_own;
  uint32_t launch_rows;
  uint32_t bound_base;            // added to the local row before comparing with the bound
  uint32_t shift;
  uint32_t fitted;
  uint32_t sf_stride;
};

SGL_DEVICE void st_word(uint64_t* p, uint64_t v) {
  asm volatile("st.relaxed.sys.global.u64 [%0], %1;" ::"l"(p), "l"(v) : "memory");
}
SGL_DEVICE void st_all(uint64_t* p, uint64_t v) {
  asm volatile("multimem.st.relaxed.sys.global.b64 [%0], %1;" ::"l"(p), "l"(v) : "memory");
}
SGL_DEVICE uint4 ld_pair(const uint64_t* p) {
  uint4 v;
  asm volatile("ld.relaxed.sys.global.v4.b32 {%0, %1, %2, %3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p) : "memory");
  return v;
}

// Calls pub with this lane's expert (lanes 0..7) before computing the weights.
template <typename Pub>
SGL_DEVICE void route_row(const float (&sc)[8], const float (&bs)[8], float* w_out, Pub pub) {
  using namespace device;
  const uint32_t lane = threadIdx.x & 31u;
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
  pub(index);
  float sum = warp::reduce_sum<1, 8>(weight);
  const float norm = sum > 0.0f ? sum : 1.0f;
  float w;
  asm("div.full.f32 %0, %1, %2;" : "=f"(w) : "f"(weight), "f"(norm));
  if (lane < 8) w_out[lane] = __fmul_rn(w * 2.8284271247461903f, 1.0f);
}


struct XchgTables {
  uint32_t count[256];
  int32_t physical[256];
  int32_t alt[256];
  // [rank][phase][2]: the experts `rank` may hand to rank ^ (phase + 1), and their weights.
  int32_t member[128];
  uint32_t weight[128];
  uint32_t load[8];
  uint32_t own[kMaxOwn * 2];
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
    // At most 16 + 7 * 15 + 32 = 153.
    return count ? 16u + 7u * ((count - 1u) >> shift) + ((count + 15u) >> 5) : 0u;
  }
  return (count + (1u << shift) - 1u) >> shift;
}

// Lanes 0..7. The seven rounds of gate_dispatch_ep8_wide.cuh.
SGL_DEVICE void wide_choose(XchgTables& q) {
  const int rank = threadIdx.x;
  int load = static_cast<int>(q.load[rank]);
  int a[7], b[7], pa[7], pb[7];
#pragma unroll
  for (int i = 0; i < 7; ++i) {
    const int o = (rank * 8 + i) * 2, u = ((rank ^ (i + 1)) * 8 + i) * 2;
    a[i] = q.weight[o];
    b[i] = q.weight[o + 1];
    pa[i] = q.weight[u];
    pb[i] = q.weight[u + 1];
  }
  uint32_t picks = 0;
#pragma unroll
  for (int i = 0; i < 7; ++i) {
    const int g = load - __shfl_xor_sync(0xffu, load, i + 1, 8);
    // Both ranks evaluate the heavier one's choice.
    const bool out = g > 0;
    const int ha = out ? a[i] : pa[i], hb = out ? b[i] : pb[i];
    const int k = wide_pick(abs(g), ha, hb);
    const int moved = ((k & 1) ? ha : 0) + ((k & 2) ? hb : 0);
    load += out ? -moved : moved;
    if (out) picks |= static_cast<uint32_t>(k) << (2 * i);
  }
#pragma unroll
  for (int i = 0; i < 14; ++i) {
    if (picks & (1u << i)) {
      const int e = q.member[rank * 16 + i];
      q.physical[e] = q.alt[e];
    }
  }
}

SGL_DEVICE void publish(const XchgParams& p, uint32_t tag, uint32_t row, uint32_t id) {
  const uint32_t t = threadIdx.x;
  uint32_t w = (id & 255u) << (8 * (t & 3u));
  w |= __shfl_xor_sync(0xffffffffu, w, 1);
  w |= __shfl_xor_sync(0xffffffffu, w, 2);
  const uint32_t w0 = __shfl_sync(0xffffffffu, w, 0), w1 = __shfl_sync(0xffffffffu, w, 4);
  const uint32_t off = (tag & 1u) * kHalf + (p.rank * kMaxOwn + row) * 2 + (t & 1u);
  const uint64_t word = (static_cast<uint64_t>(tag) << 32) | ((t & 1u) ? w1 : w0);
  if (p.mc) {
    if (t < 2) st_all(p.mc + off, word);
  } else if (t < 16) {
    st_word(p.peer[(p.rank + 1 + (t >> 1)) & 7u] + off, word);
  }
}

template <bool PDL, int Span>
__global__ __launch_bounds__(kThreads) void ergo_gate_ep8_xchg(const __grid_constant__ XchgParams p) {
  using namespace device;
  const uint32_t t = threadIdx.x;
  const uint32_t R = p.launch_rows;
  if (blockIdx.x < R) {
    // Routing CTA: warp 0 routes one row and publishes its ids.
    if (t < 32) {
      const uint32_t row = blockIdx.x;
      float sc[8], bs[8];
      const float4* b4 = reinterpret_cast<const float4*>(p.bias + t * 8);
      const float4 c = b4[0], d = b4[1];
      bs[0] = c.x; bs[1] = c.y; bs[2] = c.z; bs[3] = c.w; bs[4] = d.x; bs[5] = d.y; bs[6] = d.z; bs[7] = d.w;
      PDLWaitPrimary<PDL>();
      float4 a = make_float4(0, 0, 0, 0), b = a;
      if (row < p.rows_own) {
        const float4* s4 = reinterpret_cast<const float4*>(p.scores + row * 256 + t * 8);
        a = s4[0];
        b = s4[1];
      }
      const uint32_t tag = *reinterpret_cast<volatile uint32_t*>(p.epoch) + 1u;
      const int32_t count = p.num_non_padded ? *p.num_non_padded : 0x7fffffff;
      const int mode = p.votes ? p.votes[0] : 0;
      sc[0] = a.x; sc[1] = a.y; sc[2] = a.z; sc[3] = a.w; sc[4] = b.x; sc[5] = b.y; sc[6] = b.z; sc[7] = b.w;
      if (row < p.rows_own && static_cast<int32_t>(p.bound_base + row) < count) {
        route_row(sc, bs, p.out_weights + row * 8, [&](uint32_t id) {
          publish(p, tag, row, id);
          if (mode == 2 && t < 8) atomicAdd(p.votes + 1 + id, 1);
        });
      } else {
        publish(p, tag, row, 0u);
        if (t < 8) p.out_weights[row * 8 + t] = 0.0f;
      }
    }
  } else if (blockIdx.x == R) {
    // Collector CTA.
    __shared__ XchgTables q;
    const uint32_t warp = t >> 5;
    PDLWaitPrimary<PDL>();
    if (t < 256) {
      q.physical[t] = p.prim_phys[t];
      q.alt[t] = p.alt_phys[t];
      q.count[t] = 0;
    } else if (t < 384) {
      const uint32_t e = t - 256, r = e >> 4, i = (e >> 1) & 7u;
      q.member[e] = i < 7 ? p.pair_members[(r * 8 + (r ^ (i + 1))) * 4 + (e & 1u)] : -1;
    }
    const int mode = p.votes ? p.votes[0] : 0;
    const uint32_t tag = *reinterpret_cast<volatile uint32_t*>(p.epoch) + 1u;
    const uint64_t* inbox = p.peer[p.rank] + (tag & 1u) * kHalf;
    // Neighboring lanes take rows of different sources.
    const uint32_t src = t & 7u;
    uint4 v[Span];
#pragma unroll
    for (int j = 0; j < Span; ++j) {
      const uint32_t row = (t + kThreads * j) >> 3;
      v[j] = row < R ? ld_pair(inbox + (src * kMaxOwn + row) * 2) : make_uint4(0, tag, 0, tag);
    }
    __syncthreads();
    uint32_t spins = 0;
#pragma unroll
    for (int j = 0; j < Span; ++j) {
      const uint32_t row = (t + kThreads * j) >> 3;
      if (row < R) {
        while (v[j].y != tag || v[j].w != tag) {
          v[j] = ld_pair(inbox + (src * kMaxOwn + row) * 2);
          if (++spins == (1u << 30)) __trap();
        }
        if (v[j].x | v[j].z) {
#pragma unroll
          for (int k = 0; k < 4; ++k) {
            atomicAdd(q.count + ((v[j].x >> (8 * k)) & 255u), 1u);
            atomicAdd(q.count + ((v[j].z >> (8 * k)) & 255u), 1u);
          }
        }
        if (src == p.rank) {
          q.own[row * 2] = v[j].x;
          q.own[row * 2 + 1] = v[j].z;
        }
      }
    }
    // Every routing CTA has read the epoch: this CTA holds all of their words.
    if (t == 0) *p.epoch = tag;
    __syncthreads();
    if (t < 256) {
      const uint32_t mine = q.count[t];
      const uint32_t sum = __reduce_add_sync(0xffffffffu, wide_weight(mine, p.shift, p.fitted));
      if ((t & 31u) == 0) q.load[warp] = sum;
      if (mode == 1 && mine && warp == p.rank) atomicAdd(p.votes + 1 + t, 1);
    } else if (t < 384) {
      const int e = q.member[t - 256];
      q.weight[t - 256] = e >= 0 ? wide_weight(q.count[e & 255], p.shift, p.fitted) : 0u;
    }
    int e[Span];
#pragma unroll
    for (int j = 0; j < Span; ++j) {
      const uint32_t o = t + kThreads * j;
      e[j] = -1;
      if (o < R * 8) {
        const uint32_t a = q.own[(o >> 3) * 2], b = q.own[(o >> 3) * 2 + 1];
        if (a | b) e[j] = (((o & 4u) ? b : a) >> (8 * (o & 3u))) & 255u;
      }
    }
    __syncthreads();
    if (t < 8) wide_choose(q);
    __syncthreads();
#pragma unroll
    for (int j = 0; j < Span; ++j) {
      const uint32_t o = t + kThreads * j;
      if (o < R * 8) p.out_ids[o] = e[j] < 0 ? int64_t{-1} : static_cast<int64_t>(q.physical[e[j]]);
    }
  } else {
    PDLWaitPrimary<PDL>();
    const uint32_t i = (blockIdx.x - R - 1) * kThreads + t;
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
struct ErgoGateDispatchXchg {
  using View = tvm::ffi::TensorView;
  // ctx: host int64 [11] = inbox address of each rank, multicast address or 0, epoch address, rank.
  static void run(const View x, const View scores, const View bias, const View prim_phys, const View alt_phys,
                  const View pair_members, const View ctx, const View q, const View sf, const View out_ids,
                  const View out_weights, int64_t launch_rows, int64_t tile, int64_t fitted, int64_t global_bound,
                  const tvm::ffi::Optional<View> num_non_padded, const tvm::ffi::Optional<View> votes) {
    using namespace host;
    auto dev = SymbolicDevice{};
    dev.set_options<kDLGPU>();
    auto m = SymbolicSize{"tokens"};
    auto cap = SymbolicSize{"capacity"};
    TensorMatcher({m, 8192}).with_dtype<bf16_t>().with_device(dev).ensure_alignment(16).verify(x);
    TensorMatcher({m, 256}).with_dtype<float>().with_device(dev).ensure_alignment(16).verify(scores);
    TensorMatcher({256}).with_dtype<float>().with_device(dev).ensure_alignment(16).verify(bias);
    TensorMatcher({256}).with_dtype<int32_t>().with_device(dev).verify(prim_phys);
    TensorMatcher({256}).with_dtype<int32_t>().with_device(dev).verify(alt_phys);
    TensorMatcher({256}).with_dtype<int32_t>().with_device(dev).verify(pair_members);
    TensorMatcher({cap, 8192}).with_dtype<int8_t, fp8_e4m3_t>().with_device(dev).ensure_alignment(8).verify(q);
    TensorMatcher({cap, 64}).with_strides({-1, 1}).with_dtype<int32_t>().with_device(dev).verify(sf);
    TensorMatcher({cap, 8}).with_dtype<int64_t>().with_device(dev).verify(out_ids);
    TensorMatcher({cap, 8}).with_dtype<float>().with_device(dev).verify(out_weights);
    RuntimeCheck(is_type<int64_t>(ctx.dtype()) && ctx.numel() == 11 && ctx.device().device_type == kDLCPU,
                 "invalid Ergo exchange context");
    const int64_t rows_own = m.unwrap();
    RuntimeCheck(launch_rows >= 1 && launch_rows <= kMaxOwn && launch_rows <= cap.unwrap() && rows_own <= launch_rows,
                 "invalid Ergo launch rows");
    RuntimeCheck(tile == 0 || (tile >= 16 && tile <= 1024 && (tile & (tile - 1)) == 0 && launch_rows <= 2 * tile),
                 "invalid Ergo tile");
    RuntimeCheck(!fitted || tile >= 16, "fitted Ergo load needs a tile");
    RuntimeCheck(sf.stride(0) >= 64 && sf.stride(0) <= 1048576, "invalid Ergo scale stride");
    XchgParams p{};
    if (num_non_padded.has_value()) {
      const auto& n = num_non_padded.value();
      RuntimeCheck(is_type<int32_t>(n.dtype()) && n.numel() == 1 && n.device().device_type == kDLCUDA &&
                       n.device().device_id == x.device().device_id,
                   "invalid Ergo padding count");
      p.num_non_padded = static_cast<const int32_t*>(n.data_ptr());
    }
    if (votes.has_value()) {
      TensorMatcher({257}).with_dtype<int32_t>().with_device(dev).verify(votes.value());
      p.votes = static_cast<int32_t*>(votes.value().data_ptr());
    }
    const auto* c = static_cast<const int64_t*>(ctx.data_ptr());
    for (int r = 0; r < 8; ++r) p.peer[r] = reinterpret_cast<uint64_t*>(c[r]);
    p.mc = reinterpret_cast<uint64_t*>(c[8]);
    p.epoch = reinterpret_cast<uint32_t*>(c[9]);
    RuntimeCheck(c[10] >= 0 && c[10] < 8, "invalid Ergo rank");
    p.rank = static_cast<uint32_t>(c[10]);
    p.x = static_cast<const bf16_t*>(x.data_ptr());
    p.scores = static_cast<const float*>(scores.data_ptr());
    p.bias = static_cast<const float*>(bias.data_ptr());
    p.prim_phys = static_cast<const int32_t*>(prim_phys.data_ptr());
    p.alt_phys = static_cast<const int32_t*>(alt_phys.data_ptr());
    p.pair_members = static_cast<const int32_t*>(pair_members.data_ptr());
    p.q = static_cast<fp8_e4m3_t*>(q.data_ptr());
    p.sf = static_cast<uint8_t*>(sf.data_ptr());
    p.out_ids = static_cast<int64_t*>(out_ids.data_ptr());
    p.out_weights = static_cast<float*>(out_weights.data_ptr());
    p.rows_own = static_cast<uint32_t>(rows_own);
    p.launch_rows = static_cast<uint32_t>(launch_rows);
    p.bound_base = global_bound ? p.rank * p.launch_rows : 0u;
    p.shift = tile ? static_cast<uint32_t>(__builtin_ctzll(tile)) : 16u;
    p.fitted = fitted ? 1u : 0u;
    p.sf_stride = static_cast<uint32_t>(sf.stride(0) * 4);
    const auto blocks = p.launch_rows + 1 + (p.rows_own * 1024) / kThreads;
    if (launch_rows * 8 <= kThreads) {
      LaunchKernel(blocks, kThreads, dev.unwrap()).enable_pdl(PDL)(ergo_gate_ep8_xchg<PDL, 1>, p);
    } else {
      LaunchKernel(blocks, kThreads, dev.unwrap()).enable_pdl(PDL)(ergo_gate_ep8_xchg<PDL, 2>, p);
    }
  }
};
}  // namespace sglang::ergo_xchg
