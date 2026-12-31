// SPDX-License-Identifier: Apache-2.0
#if GLM53_C1_TP == 0
// GLM5-Next, TP4. Four lanes cooperate on one BF16-to-NVFP4 scale group.
// A warp covers 128 channels. The launch has 144 CTAs per six-row group.
#else
// GLM5-Next, TP4: clamped BF16 SwiGLU + block-16 E2M1 with a swizzled E4M3 scale.
// Specialization for 6 x 3072, one fragment per thread and 4 fragments per row per CTA.
// The 128x4 scale tile uses the same [32,4,4] ordering as FlashInfer mm_fp4.
#endif  // GLM53_C1_TP

using U = unsigned int;
using B = unsigned short;

__device__ __forceinline__ float decode(B h) {
    return __uint_as_float(U(h) << 16);
}

#if GLM53_C1_TP != 0
__device__ __forceinline__ float activate(B g, B u) {
    float gate = fminf(10.f, decode(g));
    float up = fminf(10.f, fmaxf(-10.f, decode(u)));
    float e, s;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e) : "f"(-1.4426950408889634f * gate));
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(s) : "f"(1.0f + e));
    B result;
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(result) : "f"(gate * s * up));
    return decode(result);
}

#endif  // GLM53_C1_TP
__device__ __forceinline__ float rcp(float x) {
    float y;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

#if GLM53_C1_TP == 0
__device__ __forceinline__ float activate(B g, B u) {
    float gate = fminf(10.f, decode(g));
    float up = fminf(10.f, fmaxf(-10.f, decode(u)));
    float e;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e) : "f"(-1.4426950408889634f * gate));
    B result;
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(result) : "f"(gate * rcp(1.f + e) * up));
    return decode(result);
#else
__device__ __forceinline__ U pack(const float* f, float factor) {
    U v;
    asm("{.reg .b8 b0,b1,b2,b3; "
        "cvt.rn.satfinite.e2m1x2.f32 b0, %2, %1;"
        "cvt.rn.satfinite.e2m1x2.f32 b1, %4, %3;"
        "cvt.rn.satfinite.e2m1x2.f32 b2, %6, %5;"
        "cvt.rn.satfinite.e2m1x2.f32 b3, %8, %7;"
        "mov.b32 %0, {b0,b1,b2,b3};}"
        : "=r"(v)
        : "f"(f[0]*factor), "f"(f[1]*factor), "f"(f[2]*factor), "f"(f[3]*factor),
          "f"(f[4]*factor), "f"(f[5]*factor), "f"(f[6]*factor), "f"(f[7]*factor));
    return v;
#endif  // GLM53_C1_TP
}

extern "C" __global__ void glm53_act_fp4(
        const B* __restrict__ gu, const float* __restrict__ global_scale,
#if GLM53_C1_TP == 0
        B* __restrict__ packed, unsigned char* __restrict__ sf) {
    const U lane = threadIdx.x;
    const U row = blockIdx.y * 6 + blockIdx.x / 24;
    const U col = blockIdx.x % 24 * 128 + lane * 4;
    const U s = col / 16;
#else
        uint2* __restrict__ packed, unsigned char* __restrict__ sf) {
    const U t = threadIdx.x;
    const U row = t / 4;
    const U s = blockIdx.x * 4 + t % 4;
    unsigned char* tile = sf + blockIdx.x * 512;
#endif  // GLM53_C1_TP
    const float scale = *global_scale;
    asm volatile("griddepcontrol.wait;" ::: "memory");
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#if GLM53_C1_TP == 0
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
#else
    // All 122 pad rows are explicitly zeroed. No data races with real scales.
    for (U i = t; i < 128; i += blockDim.x) {
        if (i >= 6)
            reinterpret_cast<U*>(tile)[(i % 32) * 4 + i / 32] = 0;
    }
    if (row >= 6) return;
    const B* a = gu + row * 6144 + s * 16;
    const B* b = a + 3072;
    struct __align__(32) V { B x[16]; };
    V gate = *reinterpret_cast<const V*>(a);
    V up = *reinterpret_cast<const V*>(b);
    float f[16];
#endif  // GLM53_C1_TP
    float m = 0.f;
#pragma unroll
#if GLM53_C1_TP == 0
    for (U i=0; i<4; ++i) {
#else
    for (U i=0;i<16;i++) {
#endif  // GLM53_C1_TP
        f[i] = activate(gate.x[i], up.x[i]);
        m = fmaxf(m, fabsf(f[i]));
    }
#if GLM53_C1_TP == 0
    m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 1));
    m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2));
#endif  // GLM53_C1_TP
    const float sfv = scale * (m * rcp(6.0f));
#if GLM53_C1_TP == 0
    B sf2;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(sf2) : "f"(0.f), "f"(sfv));
    if (lane % 4 == 0)
        sf[(s / 4) * 512 + row * 16 + s % 4] = (unsigned char)sf2;
#else
    B pair;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(pair) : "f"(0.f), "f"(sfv));
#endif  // GLM53_C1_TP
    U h;
    float sf32;
#if GLM53_C1_TP == 0
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h) : "h"(sf2));
#else
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h) : "h"(pair));
#endif  // GLM53_C1_TP
    asm("cvt.f32.f16 %0, %1;" : "=f"(sf32) : "h"(B(h)));
#if GLM53_C1_TP != 0
    tile[row * 16 + t % 4] = (unsigned char)pair;
#endif  // GLM53_C1_TP
    const float factor = sf32 == 0.f ? 0.f : rcp(sf32 * rcp(scale));
#if GLM53_C1_TP == 0
    B pair;
    asm("{.reg .b8 b0,b1; "
        "cvt.rn.satfinite.e2m1x2.f32 b0, %2, %1;"
        "cvt.rn.satfinite.e2m1x2.f32 b1, %4, %3;"
        "mov.b16 %0, {b0,b1};}" : "=h"(pair)
        : "f"(f[0]*factor), "f"(f[1]*factor), "f"(f[2]*factor), "f"(f[3]*factor));
    packed[(row * 3072 + col) / 4] = pair;
}
#else
    packed[row * 192 + s] = make_uint2(pack(f, factor), pack(f + 8, factor));
}
#endif  // GLM53_C1_TP
