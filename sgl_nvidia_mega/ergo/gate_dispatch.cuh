// SPDX-License-Identifier: Apache-2.0
// Ergo decode and target verify. Keep SGLang's 32-value quantization groups,
// while spreading each row over several CTAs. The route metadata spans the
// current launch including its padding, independent of the prefill capacity.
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

struct GateDispatchParams {
  const bf16_t* x;
  const float* scores;
  const float* bias;
  const int32_t* num_non_padded;
  fp8_e4m3_t* q;
  uint8_t* sf;
  int64_t* out_ids;
  float* out_weights;
#ifdef SGLANG_ERGO_EP8_OWNER_SLOTS
  // Optional [256] logical -> physical expert id table (EP replica slot layouts).
  const int32_t* phys;
#endif
  uint32_t rows;
  uint32_t launch_rows;
  uint32_t sf_stride;
};

// One warp computes the eight winning IDs, the remaining CTAs independently
// quantize the input. Rank keys use the same ordering as SGLang route_warp.
SGL_DEVICE void route(const GateDispatchParams& p, uint32_t row) {
  using namespace device;
  const uint32_t lane = threadIdx.x;
  if (lane >= 32) return;
  // Match route_warp: a masked input has no routes, but still gets its
  // activation quantized. The separate rank padding has no activation.
  if (row >= p.rows || (p.num_non_padded && row >= static_cast<uint32_t>(*p.num_non_padded))) {
    if (lane < 8) {
      p.out_ids[row * 8 + lane] = -1;
      p.out_weights[row * 8 + lane] = 0.0f;
    }
    return;
  }
  __shared__ uint32_t ranks[32][12];
  __shared__ float vals[32][12];
  uint32_t key[8];
#pragma unroll
  for (uint32_t i = 0; i < 8; ++i) {
    const uint32_t id = lane * 8 + i;
    const float x = activation::sigmoid(p.scores[row * 256 + id]);
    const float rank = x + p.bias[id];
    const auto bits = __float_as_uint((rank == rank) ? rank + 0.0f : -1e30f);
    const auto encoded = bits ^ (static_cast<uint32_t>(static_cast<int32_t>(bits) >> 31) | 0x80000000u);
    ranks[lane][i] = key[i] = encoded;
    vals[lane][i] = x;
  }
  // Keep each lane's eight sorted heads in registers. Equal scores
  // select the lowest lane, then successive IDs in that lane.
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
  __syncwarp();
  float weight = 0.0f;
  uint32_t index = 0;
  if (lane < 8) {
    uint32_t mask = 0;
#pragma unroll
    for (uint32_t i = 0; i < 8; ++i) mask |= (ranks[owner][i] == winning_key ? 1u : 0u) << i;
    for (uint32_t i = 0; i < nth; ++i) mask &= mask - 1;
    const uint32_t which = __ffs(mask) - 1;
    index = owner * 8 + which;
    weight = vals[owner][which];
  }
  // Use the warp router's reduction and div.full, then Ergo's FP32
  // sqrt(8) scale. The unit multiply matches the dispatch epilogue.
  float sum = warp::reduce_sum<1, 8>(weight);
  const float norm = sum > 0.0f ? sum : 1.0f;
  float w;
  asm("div.full.f32 %0, %1, %2;" : "=f"(w) : "f"(weight), "f"(norm));
  if (lane < 8) {
#ifdef SGLANG_ERGO_EP8_OWNER_SLOTS
    p.out_ids[row * 8 + lane] = p.phys ? p.phys[index] : index;
#else
    p.out_ids[row * 8 + lane] = index;
#endif
    p.out_weights[row * 8 + lane] = __fmul_rn(w * 2.8284271247461903f, 1.0f);
  }
}

template <uint32_t Threads, bool PDL>
__global__ __launch_bounds__(Threads) void ergo_gate_dispatch(const __grid_constant__ GateDispatchParams p) {
  using namespace device;
  static_assert(1024 % Threads == 0 && Threads % 32 == 0);
  PDLWaitPrimary<PDL>();

  if (blockIdx.x < p.launch_rows) {
    route(p, blockIdx.x);
  } else {
    const uint32_t i = (blockIdx.x - p.launch_rows) * Threads + threadIdx.x;
    const uint32_t row = i / 1024;
    // The same vector, warp reduction, scale rounding and FP8 conversion
    // as mega_moe_pre_dispatch_kernel<32,...> in the SGLang runtime.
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
struct ErgoGateDispatch {
  using View = tvm::ffi::TensorView;
  static void run(const View x, const View scores, const View bias,
                  const View q, const View sf, const View out_ids, const View out_weights,
#ifdef SGLANG_ERGO_EP8_OWNER_SLOTS
                  int64_t launch_rows, int64_t threads, const tvm::ffi::Optional<View> num_non_padded,
                  const tvm::ffi::Optional<View> phys_ids) {
#else
                  int64_t launch_rows, int64_t threads, const tvm::ffi::Optional<View> num_non_padded) {
#endif
    using namespace host;
    auto dev = SymbolicDevice{};
    dev.set_options<kDLGPU>();
    auto m = SymbolicSize{"tokens"};
    auto cap = SymbolicSize{"capacity"};
    TensorMatcher({m, 8192}).with_dtype<bf16_t>().with_device(dev).ensure_alignment(16).verify(x);
    TensorMatcher({m, 256}).with_dtype<float>().with_device(dev).verify(scores);
    TensorMatcher({256}).with_dtype<float>().with_device(dev).verify(bias);
    TensorMatcher({cap, 8192}).with_dtype<int8_t, fp8_e4m3_t>().with_device(dev).ensure_alignment(8).verify(q);
    TensorMatcher({cap, 64}).with_strides({-1, 1}).with_dtype<int32_t>().with_device(dev).verify(sf);
    TensorMatcher({cap, 8}).with_dtype<int64_t>().with_device(dev).verify(out_ids);
    TensorMatcher({cap, 8}).with_dtype<float>().with_device(dev).verify(out_weights);
    RuntimeCheck(m.unwrap() <= launch_rows && launch_rows <= cap.unwrap() &&
                 launch_rows >= 1 && launch_rows <= 128, "invalid Ergo launch rows");
    RuntimeCheck(sf.stride(0) >= 64 && sf.stride(0) <= 1048576, "invalid Ergo scale stride");
    RuntimeCheck(threads == 128 || threads == 256, "invalid Ergo threads");
    const int32_t* count = nullptr;
    if (num_non_padded.has_value()) {
      const auto& n = num_non_padded.value();
      RuntimeCheck(is_type<int32_t>(n.dtype()) && n.numel() == 1 && n.device().device_type == kDLCUDA &&
                       n.device().device_id == x.device().device_id,
                   "invalid Ergo padding count");
      count = static_cast<const int32_t*>(n.data_ptr());
    }
#ifdef SGLANG_ERGO_EP8_OWNER_SLOTS
    const int32_t* phys = nullptr;
    if (phys_ids.has_value()) {
      const auto& t = phys_ids.value();
      RuntimeCheck(is_type<int32_t>(t.dtype()) && t.numel() == 256 && t.device().device_type == kDLCUDA &&
                       t.device().device_id == x.device().device_id,
                   "invalid Ergo physical id table");
      phys = static_cast<const int32_t*>(t.data_ptr());
    }
#endif
    const GateDispatchParams p{
        static_cast<const bf16_t*>(x.data_ptr()), static_cast<const float*>(scores.data_ptr()),
        static_cast<const float*>(bias.data_ptr()), count, static_cast<fp8_e4m3_t*>(q.data_ptr()),
        static_cast<uint8_t*>(sf.data_ptr()), static_cast<int64_t*>(out_ids.data_ptr()),
#ifdef SGLANG_ERGO_EP8_OWNER_SLOTS
        static_cast<float*>(out_weights.data_ptr()), phys, static_cast<uint32_t>(m.unwrap()),
#else
        static_cast<float*>(out_weights.data_ptr()), static_cast<uint32_t>(m.unwrap()),
#endif
        static_cast<uint32_t>(launch_rows), static_cast<uint32_t>(sf.stride(0) * 4)};
    const auto blocks = p.launch_rows + (p.rows * 1024) / threads;
    const auto fn = threads == 128 ? ergo_gate_dispatch<128, PDL> : ergo_gate_dispatch<256, PDL>;
    LaunchKernel(blocks, threads, dev.unwrap()).enable_pdl(PDL)(fn, p);
  }
};

}  // namespace sglang::ergo
