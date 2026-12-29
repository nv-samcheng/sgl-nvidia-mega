// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// Dual-Half Parallel SM103 CUDA Fused EH Norm Kernel (H=4096 BF16).
//
// Improvements over stock sglang::fused_eh_norm_kernel<4096, true, bf16>:
//   1. Runs enorm (embeds) and hnorm (previous_hidden) CONCURRENTLY in two
//      independent halves of the same CTA (e.g. warps 0..3 for embeds, warps
//      4..7 for previous_hidden), cutting CTA barriers from 4 __syncthreads()
//      (2 sequential passes x 2 barriers) down to ONE single __syncthreads().
//   2. 128-bit uint4 (8x BF16 = 4x bfloat162) vectorized loads/stores with
//      FP32 accumulation and exact BF16 rounding (<= 1 ULP vs FP32 reference).
//   3. The TP4 indexed path folds in token lookup and directly writes the
//      BF16 activation shard used by the local K=2048 GEMM.

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>

#include <cstdint>

namespace {

constexpr int kHidden = 4096;
constexpr int kVecElems = 8;  // 16B uint4 = 8x bf16 = 4x __nv_bfloat162

__device__ __forceinline__ float warp_reduce_sum(float v) {
  v += __shfl_xor_sync(0xffffffffu, v, 16);
  v += __shfl_xor_sync(0xffffffffu, v, 8);
  v += __shfl_xor_sync(0xffffffffu, v, 4);
  v += __shfl_xor_sync(0xffffffffu, v, 2);
  v += __shfl_xor_sync(0xffffffffu, v, 1);
  return v;
}

// kShard = -1 writes the entire normalized row. TP4 needs just the first
// (0) or second (1) 2048 columns, but always reduces all 4096 input values.
template <int kHalfWarps, int kShard = -1>
__device__ __forceinline__ void norm_row(
    const __nv_bfloat16* x_row,
    const __nv_bfloat16* w_ptr,
    __nv_bfloat16* out_row,
    int local_tid,
    float* smem,
    float eps) {
  constexpr int kHalfThreads = kHalfWarps * 32;
  constexpr int kTotalVecs = kHidden / kVecElems;  // 512
  static_assert(kTotalVecs % kHalfThreads == 0);
  constexpr int kVecsPerThread = kTotalVecs / kHalfThreads;

  static_assert(kShard == -1 || ((kShard == 0 || kShard == 1) && kVecsPerThread % 2 == 0));
  constexpr int kOutVecs = kShard == -1 ? kVecsPerThread : kVecsPerThread / 2;
  constexpr int kFirst = kShard == 1 ? kOutVecs : 0;
  const int local_warp = local_tid >> 5;
  const int lane = local_tid & 31;

  const uint4* x_v = reinterpret_cast<const uint4*>(x_row);
  const uint4* w_v = reinterpret_cast<const uint4*>(w_ptr);
  uint4* o_v = reinterpret_cast<uint4*>(out_row);

  uint4 x_reg[kVecsPerThread];
  uint4 w_reg[kOutVecs];
  float sum_sq = 0.0f;

  #pragma unroll
  for (int i = 0; i < kVecsPerThread; ++i) {
    const int vid = local_tid + i * kHalfThreads;
    x_reg[i] = x_v[vid];
    if (i < kOutVecs) {
      w_reg[i] = w_v[vid + kFirst * kHalfThreads];
    }

    const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&x_reg[i]);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      float2 f = __bfloat1622float2(x2[j]);
      sum_sq = fmaf(f.x, f.x, sum_sq);
      sum_sq = fmaf(f.y, f.y, sum_sq);
    }
  }

  sum_sq = warp_reduce_sum(sum_sq);

  if (lane == 0) {
    smem[local_warp] = sum_sq;
  }
  __syncthreads();

  float total_sq = 0.0f;
  #pragma unroll
  for (int w = 0; w < kHalfWarps; ++w) {
    total_sq += smem[w];
  }
  const float rstd = rsqrtf(total_sq * (1.0f / static_cast<float>(kHidden)) + eps);

  #pragma unroll
  for (int i = 0; i < kOutVecs; ++i) {
    const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&x_reg[kFirst + i]);
    const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&w_reg[i]);
    uint4 out_u4;
    __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&out_u4);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      float2 xf = __bfloat1622float2(x2[j]);
      float2 wf = __bfloat1622float2(w2[j]);
      o2[j] = __float22bfloat162_rn(make_float2(xf.x * rstd * wf.x, xf.y * rstd * wf.y));
    }
    const int vid = local_tid + i * kHalfThreads;
    o_v[vid] = out_u4;
  }
}

// Stock dual-half CTA, with the same reduction and independent scratch per half.
template <int kHalfWarps>
__global__ __launch_bounds__(kHalfWarps * 64) void eh_norm_sm103_bf16_kernel(
    const __nv_bfloat16* __restrict__ embeds,
    const __nv_bfloat16* __restrict__ previous_hidden,
    const __nv_bfloat16* __restrict__ enorm_weight,
    const __nv_bfloat16* __restrict__ hnorm_weight,
    __nv_bfloat16* __restrict__ output,
    int64_t embeds_stride,
    int64_t prev_stride,
    int64_t output_stride,
    float eps) {
  const int row = blockIdx.x;
  const int half_id = threadIdx.x / (kHalfWarps * 32);
  __shared__ float smem[2][kHalfWarps];
  norm_row<kHalfWarps>(
      half_id == 0 ? embeds + row * embeds_stride : previous_hidden + row * prev_stride,
      half_id == 0 ? enorm_weight : hnorm_weight,
      output + row * output_stride + half_id * kHidden,
      threadIdx.x % (kHalfWarps * 32), smem[half_id], eps);
}

// Row-parallel eh_proj: ranks 0/1 index E, ranks 2/3 consume H directly.
// One block per row. The id comes from the previous graph node on each replay.
template <int kShard, bool kEarly>
__global__ __launch_bounds__(128) void indexed_eh_tp4_kernel(
    const void* __restrict__ ids, bool ids64,
    const __nv_bfloat16* __restrict__ source, int64_t rows,
    const __nv_bfloat16* __restrict__ weight,
    __nv_bfloat16* __restrict__ output, float eps) {
  // Normal launch after the producer of ids/hidden. The following TGV can
  // prefetch weights, but its DMA_B warp waits before reading this output.
  if constexpr (kEarly) {
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  }
  const int row = blockIdx.x;
  int64_t src = row;
  if (ids != nullptr) {
    src = ids64 ? static_cast<const int64_t*>(ids)[row] : static_cast<const int32_t*>(ids)[row];
    CUDA_KERNEL_ASSERT(src >= 0 && src < rows);
    if (src < 0 || src >= rows) return;
  }
  __shared__ float smem[4];
  norm_row<4, kShard>(source + src * kHidden, weight, output + row * (kHidden / 2),
                      threadIdx.x, smem, eps);
}

}  // namespace

torch::Tensor indexed_eh_tp4(
    torch::Tensor ids, torch::Tensor source, torch::Tensor weight,
    int64_t rank, double eps, bool early) {
  TORCH_CHECK(rank >= 0 && rank < 4, "invalid TP4 rank");
  TORCH_CHECK(ids.is_cuda() && ids.dim() == 1 && ids.is_contiguous() &&
              (ids.scalar_type() == torch::kInt32 || ids.scalar_type() == torch::kInt64),
              "expected contiguous CUDA int32/int64 token ids");
  const int64_t m = ids.numel();
  TORCH_CHECK(m > 0 && m <= 8 && source.dim() == 2 && source.size(1) == kHidden &&
              (rank < 2 ? source.size(0) > 0 : source.size(0) == m) &&
              weight.dim() == 1 && weight.numel() == kHidden, "invalid indexed EH shape");
  for (const auto& t : {source, weight}) {
    TORCH_CHECK(t.device() == ids.device() && t.scalar_type() == torch::kBFloat16 &&
                t.is_contiguous() && reinterpret_cast<uintptr_t>(t.data_ptr()) % 16 == 0,
                "expected contiguous 16B-aligned BF16 tensors on the ids device");
  }
  const c10::cuda::CUDAGuard guard(ids.device());
  auto out = torch::empty({m, kHidden / 2}, source.options());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(ids.device().index());
  const void* idx = rank < 2 ? ids.data_ptr() : nullptr;
  const bool ids64 = ids.scalar_type() == torch::kInt64;
  const auto* x = reinterpret_cast<const __nv_bfloat16*>(source.data_ptr());
  const auto* w = reinterpret_cast<const __nv_bfloat16*>(weight.data_ptr());
  auto* y = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  auto launch = [&]<bool kEarly>() {
    if (rank & 1) {
      indexed_eh_tp4_kernel<1, kEarly><<<m, 128, 0, stream>>>(
          idx, ids64, x, source.size(0), w, y, float(eps));
    } else {
      indexed_eh_tp4_kernel<0, kEarly><<<m, 128, 0, stream>>>(
          idx, ids64, x, source.size(0), w, y, float(eps));
    }
  };
  if (early) {
    launch.operator()<true>();
  } else {
    launch.operator()<false>();
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

void eh_norm_sm103_run(
    torch::Tensor embeds,
    torch::Tensor previous_hidden,
    torch::Tensor enorm_weight,
    torch::Tensor hnorm_weight,
    torch::Tensor output,
    double eps,
    int64_t half_warps) {
  TORCH_CHECK(embeds.is_cuda() && embeds.scalar_type() == torch::kBFloat16, "embeds must be CUDA bf16");
  TORCH_CHECK(previous_hidden.is_cuda() && previous_hidden.scalar_type() == torch::kBFloat16, "prev must be CUDA bf16");
  TORCH_CHECK(enorm_weight.is_cuda() && enorm_weight.scalar_type() == torch::kBFloat16, "enorm_weight must be CUDA bf16");
  TORCH_CHECK(hnorm_weight.is_cuda() && hnorm_weight.scalar_type() == torch::kBFloat16, "hnorm_weight must be CUDA bf16");
  TORCH_CHECK(output.is_cuda() && output.scalar_type() == torch::kBFloat16, "output must be CUDA bf16");
  TORCH_CHECK(embeds.dim() == 2 && embeds.size(1) == kHidden, "embeds must be [M, 4096]");
  TORCH_CHECK(previous_hidden.sizes() == embeds.sizes(), "previous_hidden shape mismatch");
  TORCH_CHECK(output.size(0) == embeds.size(0) && output.size(1) == kHidden * 2, "output must be [M, 8192]");
  TORCH_CHECK(embeds.stride(1) == 1 && previous_hidden.stride(1) == 1 && output.stride(1) == 1,
              "inner stride must be 1");

  const int M = static_cast<int>(embeds.size(0));
  if (M == 0) {
    return;
  }

  cudaStream_t stream = at::cuda::getCurrentCUDAStream(embeds.device().index());
  const auto* e_ptr = reinterpret_cast<const __nv_bfloat16*>(embeds.data_ptr());
  const auto* p_ptr = reinterpret_cast<const __nv_bfloat16*>(previous_hidden.data_ptr());
  const auto* ew_ptr = reinterpret_cast<const __nv_bfloat16*>(enorm_weight.data_ptr());
  const auto* hw_ptr = reinterpret_cast<const __nv_bfloat16*>(hnorm_weight.data_ptr());
  auto* o_ptr = reinterpret_cast<__nv_bfloat16*>(output.data_ptr());

  const int64_t se = embeds.stride(0);
  const int64_t sp = previous_hidden.stride(0);
  const int64_t so = output.stride(0);
  const float eps_f = static_cast<float>(eps);

  if (half_warps == 2) {
    eh_norm_sm103_bf16_kernel<2><<<M, 128, 0, stream>>>(e_ptr, p_ptr, ew_ptr, hw_ptr, o_ptr, se, sp, so, eps_f);
  } else if (half_warps == 4) {
    eh_norm_sm103_bf16_kernel<4><<<M, 256, 0, stream>>>(e_ptr, p_ptr, ew_ptr, hw_ptr, o_ptr, se, sp, so, eps_f);
  } else if (half_warps == 8) {
    eh_norm_sm103_bf16_kernel<8><<<M, 512, 0, stream>>>(e_ptr, p_ptr, ew_ptr, hw_ptr, o_ptr, se, sp, so, eps_f);
  } else {
    TORCH_CHECK(false, "eh_norm_sm103: half_warps must be 2, 4, or 8");
  }
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("indexed_eh_tp4", &indexed_eh_tp4, "GLM TP4 rank-local indexed EH RMSNorm");
  m.def("eh_norm_sm103_run", &eh_norm_sm103_run, "SM103 dual-half parallel fused EH RMSNorm (H=4096 BF16)");
}
