// SPDX-License-Identifier: Apache-2.0
#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace {
constexpr int kHidden = 8192;
constexpr int kTop = 8;
constexpr int kTiles = kHidden / 128;

// Unit gain exposes the BF16 FC2 values before the expert gain. Reconstruct
// the payload and each tile's reduction independently of peer write order.
__global__ void prepare(const __nv_bfloat16* fc2, const float* gain, const int* ids,
                        __nv_bfloat16* payload, float* partials) {
    const int route = blockIdx.y;
    const int expert = ids[route];
    const int start = (blockIdx.x * blockDim.x + threadIdx.x) * 8;
    float acc = 0;
    for (int i = start; i < start + 8; ++i) {
        const int index = route * kHidden + i;
        const float x = expert < 0 ? 0.f : __bfloat162float(fc2[index]);
        acc = __fmaf_rn(x, x, acc);
        payload[index] = __float2bfloat16_rn(expert < 0 ? 0.f : __fmul_rn(x, gain[expert * kHidden + i]));
    }
    for (int d = 1; d < 16; d <<= 1)
        acc = __fadd_rn(acc, __shfl_xor_sync(0xffffffff, acc, d));
    if (threadIdx.x % 16 == 0)
        partials[route * kTiles + start / 128] = acc;
}

__device__ float add_ftz(float a, float b) {
    float result;
    asm("add.rn.ftz.f32 %0, %1, %2;" : "=f"(result) : "f"(a), "f"(b));
    return result;
}

// Arm 0 replays the actual atomic totals, 1 fixes tile order, 2 reverses it
// as a sensitivity control. The three arms use the same slot-ordered FMA.
__global__ void combine(const __nv_bfloat16* payload, const float* partials, const float* totals,
                        const float* weights, const int* ids, float eps, __nv_bfloat16* out) {
    __shared__ float scale[kTop];
    const int token = blockIdx.x;
    const int mode = blockIdx.y;
    if (threadIdx.x < kTop) {
        const int route = token * kTop + threadIdx.x;
        float sum = 0;
        if (mode == 0) {
            sum = totals[route];
        } else {
            for (int i = 0; i < kTiles; ++i)
                sum = add_ftz(sum, partials[route * kTiles + (mode == 1 ? i : kTiles - 1 - i)]);
        }
        scale[threadIdx.x] = weights[route] * rsqrtf(sum / kHidden + eps);
    }
    __syncthreads();
    for (int col = threadIdx.x; col < kHidden; col += blockDim.x) {
        float acc = 0;
        for (int i = 0; i < kTop; ++i) {
            const int route = token * kTop + i;
            if (ids[route] >= 0)
                acc = __fmaf_rn(__bfloat162float(payload[route * kHidden + col]), scale[i], acc);
        }
        out[(mode * gridDim.x + token) * kHidden + col] = __float2bfloat16_rn(acc);
    }
}
}  // namespace

extern "C" cudaError_t reference(const __nv_bfloat16* fc2, const float* gain, const int* ids,
                                const float* weights, const float* totals, __nv_bfloat16* payload,
                                float* partials, __nv_bfloat16* out, int n, float eps, cudaStream_t stream) {
    prepare<<<dim3(8, n * kTop), 128, 0, stream>>>(fc2, gain, ids, payload, partials);
    const auto result = cudaGetLastError();
    if (result != cudaSuccess) return result;
    combine<<<dim3(n, 3), 256, 0, stream>>>(payload, partials, totals, weights, ids, eps, out);
    return cudaGetLastError();
}
