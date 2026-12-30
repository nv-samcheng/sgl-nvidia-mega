// SPDX-License-Identifier: Apache-2.0
// GLM5-Next, TP4. Four lanes cooperate on one BF16-to-NVFP4 scale group.
// A warp covers 128 channels. The launch has 144 CTAs per six-row group.

using U = unsigned int;
using B = unsigned short;

__device__ __forceinline__ float decode(B h) {
    return __uint_as_float(U(h) << 16);
}

__device__ __forceinline__ float rcp(float x) {
    float y;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ float activate(B g, B u) {
    float gate = fminf(10.f, decode(g));
    float up = fminf(10.f, fmaxf(-10.f, decode(u)));
    float e;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e) : "f"(-1.4426950408889634f * gate));
    B result;
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(result) : "f"(gate * rcp(1.f + e) * up));
    return decode(result);
}

extern "C" __global__ void glm53_act_fp4(
        const B* __restrict__ gu, const float* __restrict__ global_scale,
        B* __restrict__ packed, unsigned char* __restrict__ sf) {
    const U lane = threadIdx.x;
    const U row = blockIdx.y * 6 + blockIdx.x / 24;
    const U col = blockIdx.x % 24 * 128 + lane * 4;
    const U s = col / 16;
    const float scale = *global_scale;
    asm volatile("griddepcontrol.wait;" ::: "memory");
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    const B* a = gu + row * 6144 + col;
    struct __align__(8) V { B x[4]; };
    const V gate = *reinterpret_cast<const V*>(a);
    const V up = *reinterpret_cast<const V*>(a + 3072);
    // Three CTAs in the first six-row group zero any remaining padding in a 128x4 tile.
    // Grouping by swizzled row permits coalesced stores.
    U* tile = reinterpret_cast<U*>(sf + blockIdx.x / 3 * 512);
    for (U i = blockIdx.x % 3 * 32 + lane; i < 128; i += 96) {
        if (blockIdx.y == 0 && (i % 4 != 0 || i >= 24 * gridDim.y)) tile[i] = 0;
    }
    float f[4];
    float m = 0.f;
#pragma unroll
    for (U i=0; i<4; ++i) {
        f[i] = activate(gate.x[i], up.x[i]);
        m = fmaxf(m, fabsf(f[i]));
    }
    m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 1));
    m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2));
    const float sfv = scale * (m * rcp(6.0f));
    B sf2;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(sf2) : "f"(0.f), "f"(sfv));
    if (lane % 4 == 0)
        sf[(s / 4) * 512 + row * 16 + s % 4] = (unsigned char)sf2;
    U h;
    float sf32;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h) : "h"(sf2));
    asm("cvt.f32.f16 %0, %1;" : "=f"(sf32) : "h"(B(h)));
    const float factor = sf32 == 0.f ? 0.f : rcp(sf32 * rcp(scale));
    B pair;
    asm("{.reg .b8 b0,b1; "
        "cvt.rn.satfinite.e2m1x2.f32 b0, %2, %1;"
        "cvt.rn.satfinite.e2m1x2.f32 b1, %4, %3;"
        "mov.b16 %0, {b0,b1};}" : "=h"(pair)
        : "f"(f[0]*factor), "f"(f[1]*factor), "f"(f[2]*factor), "f"(f[3]*factor));
    packed[(row * 3072 + col) / 4] = pair;
}
