# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Persistent KDA half-layer kernel for the GLM-5.3-Flash ReplaySSM verify at batch 1 (H33, opt-in).

One launch replaces the served verify chain of a KDA layer
    fused_qkvbfg_a_proj GEMM -> KdaClusterSplit (LMK2: f_b, conv, recurrence, rings, g_b, gated norm) -> o_proj GEMM
for B_req = 1 and T = draft tokens in {5, 6}, local heads 16 (TP4) or 32 (TP2):

    y[T, 4096] = o_proj( gated_norm( KDA_verify( conv( qkvbfg(x) ) ) ) )

with the same side effects as the served kernel: the ReplaySSM rings (raw k, raw v after conv+SiLU in BF16,
log-decay gate and sigmoid beta in FP32) at the request's ring row and the per-token conv windows at the
scratch row; the committed SSM state and conv state are only read.

Grid = #SM CTAs (1 per SM, all co-resident; 320 threads), fine-grained flags only (no grid barrier):
  stream CTAs [0, NS): one TMA ring of 16 x 1024 BF16 sub-items carries this CTA's qkvbfg tiles (full K) and then
      its o_proj m-tiles, so the o_proj weights land in SMEM while the core runs. The first STAGES sub-items are
      loaded before griddepcontrol.wait. Tile epilogue: BF16 round of the GEMM output (as the separate GEMM's
      BF16 output), causal conv(4) + SiLU (q, k, v), sigmoid (beta), raw f_a / g_a; ring + conv-window writes;
      Lamport-tagged FP32 P rows [o0 o1 o2 tag][o3 o4 o5 tag] (the NaN tag carries the generation).
  core CTAs [NS, NS + NCORE): NH / NCORE heads each. f_b and g_b on tensor cores (BF16 round of the projection
      as F.linear's output), the safe gate decay = exp(lb * sigmoid(exp(A_log) * (f + dt_bias))), L2 norm of
      q, k, then the chunked closed form of the T-token gated delta rule; gated RMSNorm; On in BF16.
      o_proj starts when every head is done.

Numerics: BF16 weights/activations, FP32 accumulation and FP32 state, every reduction in a fixed order
(deterministic); the same formulas and BF16 rounding points as the separate-kernel path, so outputs differ
from it only by accumulation order (GEMM split, the chunked form of the recurrence).
"""

from __future__ import annotations

from sgl_nvidia_mega import agentx

import ctypes
import functools
import logging
import os
from typing import Optional

import torch

logger = logging.getLogger(__name__)

KDA_PERSIST_ENV = "SGLANG_NVIDIA_MEGA_KDA_PERSIST"

DK, DV, HID = 128, 128, 4096
KC = 1024
NKC = HID // KC
THREADS = 320
SUPPORTED_HEADS = (8, 16, 32)
SUPPORTED_TOKENS = (5, 6, 7)   # H101: 7 = MTP 6 (K6) verify, PB+GOFF builds only
T7_FLAGS = ("PB", "GOFF")      # added to any T=7 build (both bit-exact equivalents of the base)
T7_REFUSED = ("PAIR", "LON", "DYNT", "ASYNCEPI", "C32")

SOURCE = r"""
typedef unsigned int u32;
typedef unsigned long long u64;
typedef long long i64;
typedef unsigned short u16;
#ifndef NH
#define NH 16
#endif
#if defined(EXITF2) && !defined(EXITF)
#define EXITF
#endif
#ifndef TT
#define TT 6
#endif
// Counters are layer-wide. Every width sharing this layer must use
// the same ticket protocol, including T=5 eager and T=7 verification.
#if GLM53_C1_TP == 8
#if (NH == 8 || NH == 16) && defined(ONE_TICKET) && defined(EXITF2) && !defined(PAIR) && !defined(LON) && !defined(NOTICKET)
#define SINGLE_TICKET
#endif
#ifdef PAIR
#define NCORE (2 * NH)      /* H90: a 2-CTA cluster per head (V rows, AB entries and norm tokens split) */
#elif defined(C32)
#define NCORE 32
#elif NH == 8
#define NCORE 8            /* H80: TP8, one head per core CTA */
#else
#define NCORE 16
#endif
#elif GLM53_C1_TP == 16
#if (NH == 4 || NH == 8 || NH == 16) && defined(ONE_TICKET) && defined(EXITF2) && !defined(PAIR) && !defined(LON) && !defined(NOTICKET)
#define SINGLE_TICKET
#endif
#ifdef PAIR
#define NCORE (2 * NH)      /* H90: a 2-CTA cluster per head (V rows, AB entries and norm tokens split) */
#elif defined(C32)
#define NCORE 32
#elif defined(SPLIT_HEAD)
#if !defined(EARLY_QK) || !defined(HEAD_OUT) || !defined(VBG) || !defined(SKIP4) || !defined(SMALL_GRID)
#error "TP16 SPLIT_HEAD requires compact M6 with early Q/K"
#endif
static_assert(TT == 6 && NH == 4 && NCTA == 136 && GLM53_C1_TP == 16);
#define NCORE 8
#elif NH == 4
#define NCORE 4
#elif NH == 8
#define NCORE 8            /* H80: TP8, one head per core CTA */
#else
#define NCORE 16
#endif
#else
#if NH == 16 && defined(ONE_TICKET) && defined(EXITF2) && !defined(PAIR) && !defined(LON) && !defined(NOTICKET)
#define SINGLE_TICKET
#endif
#ifdef PAIR
#define NCORE (2 * NH)      /* H90: a 2-CTA cluster per head (V rows, AB entries and norm tokens split) */
#elif defined(C32)
#define NCORE 32
#elif NH == 8
#define NCORE 8            /* H80: TP8, one head per core CTA */
#else
#define NCORE 16
#endif
#endif  // GLM53_C1_TP
#ifdef PAIR
#define HPC 1
#define HDONE (2 * NH)      /* heads-done units per launch (each pair CTA adds 1) */
#define CORE_H0(b) (((b) - NS) >> 1)
#elif defined(SPLIT_HEAD)
#define HPC 1
#define HDONE NH
#define CORE_H0(b) (((b) - NS) >> 1)
#define CORE_PART(b) (((b) - NS) & 1)
#else
#define HPC (NH / NCORE)
#define HDONE NH
#define CORE_H0(b) (((b) - NS) * HPC)
#endif
#define HID 4096
#define DV 128
#define DK 128
#define DD (NH * 128)
#define NQKV (3 * DD + NH + 256)
#define KC 1024
#define NKC (HID / KC)
#if GLM53_C1_TP == 16
#if NH == 4
#if !defined(HEAD_OUT) || !defined(DUAL_O_PRELOAD) || TT != 6 || !defined(NCTA) || NCTA < 132 || NCTA > 260
#error "Four-head KDA requires the M6 fused static schedule"
#endif
#define NKO 1
#else
#define NKO (DD / KC)
#endif
#else
#define NKO (DD / KC)
#endif  // GLM53_C1_TP
#ifdef PACKED_AB
// Per source s store B_ss, A_(s+1)s, B_(s+1)s, ... in reduction order.
// Column s has 2*(TT-s)-1 entries; the previous columns have s*(2*TT-s).
#define B_INDEX(t,s) ((s) * (2 * TT - (s)) + 2 * ((t) - (s)))
#define A_INDEX(t,s) (B_INDEX(t,s) - 1)
#else
#define B_INDEX(t,s) (NRED + (t) * TC + (s))
#define A_INDEX(t,s) ((t) * TC + (s))
#endif
#if NQKV % 16
/* H80 (NH = 8): NQKV = 3336 is not a multiple of 16: the last tile is half rows past the weight (clamped loads,
   no epilogue); beta / f_a / g_a share tiles (the epilogue is per row). */
#if GLM53_C1_TP == 16
#define NINPUT ((NQKV + 15) / 16)
#if NH == 4
#ifdef SKIP4
#if !defined(PARALLEL_X) || !defined(HEAD_OUT) || !defined(SINGLE_TICKET) || !defined(DUAL_O_PRELOAD) || !defined(PARALLEL_EPI) || TT != 6
#error "SKIP4 requires the full TP16 six-row schedule"
#endif
// Only 113 CTAs have input rows. The remaining CTAs load the output
// tiles into slots 0 and 1 at parity 0 without issuing an X transfer.
#define NTILE NINPUT
#else
// Excess CTAs read a clamped row and never publish projection packets.
#define NTILE (NCTA - NCORE)
#endif
#else
#define NTILE NINPUT
#endif
#else
#define NTILE ((NQKV + 15) / 16)
#endif  // GLM53_C1_TP
#define ROW_OK(r) ((r) < NQKV)
#define SRC_ROW(r) ((r) < NQKV ? (r) : NQKV - 1)
#else
#define NTILE (NQKV / 16)
#define ROW_OK(r) true
#define SRC_ROW(r) (r)
#endif
#define ROWB (KC * 2 + 16)
#define STB (16 * ROWB)
#ifndef STAGES
#define STAGES 4
#endif
#if defined(DUAL_O_PRELOAD) && !defined(DUAL_O)
#define DUAL_O
#endif
#ifdef DUAL_O
#if GLM53_C1_TP == 8
#if (NH != 8 && NH != 16) || TT != 6 || STAGES != 4 || defined(DYNT) || defined(ASYNCEPI) || defined(PAIR) || defined(LON)
#error "DUAL_O needs static TP4/TP8 T6 S4 and the shared On TMA"
#endif
#elif GLM53_C1_TP == 16
#if (NH != 4 && NH != 8 && NH != 16) || TT != 6 || STAGES != 4 || defined(DYNT) || defined(ASYNCEPI) || defined(PAIR) || defined(LON)
#error "DUAL_O needs static TP4/TP8 T6 S4 and the shared On TMA"
#endif
#else
#if NH != 16 || TT != 6 || STAGES != 4 || defined(DYNT) || defined(ASYNCEPI) || defined(PAIR) || defined(LON)
#error "DUAL_O needs static TP4 T6 S4 and the shared On TMA"
#endif
#endif  // GLM53_C1_TP
#endif
#define ROW_BETA (3 * DD)
#define ROW_FA (3 * DD + NH)
#define ROW_GA (3 * DD + NH + 128)
#define MT (HID / 16)
#define WRS 136
#define XRS (HID + 8)
#define NAB (TT * TT)        /* TT(TT-1)/2 A_ts (s<t) + TT(TT+1)/2 B_ts (s<=t) */
#define NABH ((NAB + 1) / 2)
/* H101: token capacity of the per-head SMEM blocks (TC) and float4s per tagged P row (PQ, 3 tokens + tag each).
   TT <= 6 keeps the original layout (TC 6, PQ 2: every constant below folds to its old value). T=7 (MTP 6 verify)
   is built for the served TP8/TP4 options only. */
#if TT > 6
#define TC 8
#define PQ 3
#if !defined(PB) || !defined(GOFF) || defined(PAIR) || defined(LON) || defined(DYNT) || defined(ASYNCEPI) || defined(C32)
#error "persistent KDA at T=7 needs PB and GOFF (no PAIR / LON / DYNT / ASYNCEPI / C32)"
#endif
#else
#define TC 6
#define PQ 2
#endif
#define PRW (4 * PQ)
#define NRED (TC * TC)

#ifdef AB_FOLD4
// At off=16, lane i and lane i+16 need the same value. Compute
// column A in the low half and B in the high half without changing
// the floating point tree. The same exchange works again at off=8.
static __device__ __forceinline__ float combine_cols(float a, float b, int bit, int lane) {
  const bool hi = lane & bit;
  float other = __shfl_xor_sync(0xffffffffu, hi ? a : b, bit);
  return __fadd_rn(hi ? b : a, other);
}
static __device__ __forceinline__ int assign_col(int i) {
  // TT=6 has 11,9,7,5,3,1 entries in its six source columns.
  // One warp group processes 11+7, the other 9+5+3+1.
  return i < 11 ? i : (i < 18 ? i+9 : (i < 27 ? i-7 : i));
}
#endif

static __device__ __forceinline__ u32 smem_u32(const void* p) {
  u64 a; asm("cvta.to.shared.u64 %0, %1;" : "=l"(a) : "l"((u64)p)); return (u32)a;
}
static __device__ __forceinline__ int ld_acquire(const int* p) {
  int v; asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v;
}
static __device__ __forceinline__ void red_release_add(int* p, int v) {
  asm volatile("red.release.gpu.global.add.s32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
}
static __device__ __forceinline__ void st_release(int* p, int v) {
  asm volatile("st.release.gpu.global.s32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
}
static __device__ __forceinline__ void spin_ge(const int* p, int target) {
#ifdef SINGLE_TICKET
#if GLM53_C1_TP >= 8
  // ctl[32] increments exactly NH times per launch, even for padding.
#else
  // ctl[32] increments exactly 16 times per launch, even for padding.
#endif  // GLM53_C1_TP
  // No later generation can start before this one exits. Compare modulo
  // 2^22 launches to match both the ticket cycle and Lamport tags.
#if GLM53_C1_TP >= 8
  while ((((u32)ld_acquire(p) ^ (u32)target) & ((NH << 22u) - 1u)) != 0) {
#else
  while ((((u32)ld_acquire(p) ^ (u32)target) & 0x3ffffffu) != 0) {
#endif  // GLM53_C1_TP
    // The six-token folded path immediately polls for the next head.
#ifndef AB_FOLD4
    __nanosleep(32);
#endif
  }
#else
  while (ld_acquire(p) < target) { __nanosleep(32); }
#endif
}
// H90 tear fix: ptxas narrows a v4 tagged load to scalar loads when lanes are dead (e.g. T=5 drops .x/.z),
// so the tag no longer guards the data. Fold every lane into the tag test through a runtime zero ptxas cannot
// fold (dynamic smem < 2 GB), which keeps the load one 16-B LDG.128; values are unchanged.
static __device__ __forceinline__ u32 rt_zero() { u32 v; asm("mov.u32 %0, %%dynamic_smem_size;" : "=r"(v)); return v >> 31; }
static __device__ __forceinline__ u32 tagw(const float4 v, u32 z0) {
  return __float_as_uint(v.w) ^ ((__float_as_uint(v.x) | __float_as_uint(v.y) | __float_as_uint(v.z)) & z0);
}
// Match the scalar PTAG stores, including q rows reused for output. A
// vector PTX load can otherwise become separate component accesses.
#if GLM53_C1_TP == 8 || (GLM53_C1_TP == 16 && NH == 4 && defined(VBG))
#if defined(VBG) && (!defined(HEAD_OUT) || !defined(PB) || !defined(GOFF) || !defined(FAST_POLL) || VBG != 1)
#error "VBG requires the fused six-row gate and tagged projection schedule"
#endif
#endif  // GLM53_C1_TP
#ifdef HEAD_OUT
#define LOAD_PACKET(v, p) do { uint4 _u; \
  asm volatile("{ .reg .b128 x; ld.relaxed.gpu.global.b128 x, [%4]; mov.b128 {%0,%1,%2,%3}, x; }" \
               : "=r"(_u.x), "=r"(_u.y), "=r"(_u.z), "=r"(_u.w) : "l"(p) : "memory"); \
  (v) = make_float4(__uint_as_float(_u.x), __uint_as_float(_u.y), __uint_as_float(_u.z), __uint_as_float(_u.w)); } while (0)
#else
#define LOAD_PACKET(v, p) asm volatile("ld.relaxed.gpu.global.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(p) : "memory")
#endif
static __device__ __forceinline__ float4 ld_tag4(const float* p, u32 tag) {
  float4 v; const u32 z0 = rt_zero();
  do { LOAD_PACKET(v, p); }
  while (tagw(v, z0) != tag);
  return v;
}
static __device__ __forceinline__ float ld_tag1(const float* p, int t, u32 tag) {
  const float4 a = ld_tag4(p + (t >= 3 ? 4 : 0), tag); const int c = t % 3; return c == 0 ? a.x : (c == 1 ? a.y : a.z);
}
#define PTAG (0x7fc00000u | ((u32)(gen + 1) & 0x3fffffu))
#define LDP2(A, B, p) do { const float4 _a = ld_tag4((p), PTAG), _b = ld_tag4((p) + 4, PTAG); \
    A = make_float4(_a.x, _a.y, _a.z, _b.x); B = make_float4(_b.y, _b.z, 0.f, 0.f); } while (0)
#define LDP1(p, t) ld_tag1((p), (t), PTAG)
static __device__ __forceinline__ float bf2f(u16 h) { return __uint_as_float(((u32)h) << 16); }
static __device__ __forceinline__ u16 f2bf(float f) { u16 h; asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(h) : "f"(f)); return h; }
static __device__ __forceinline__ float bfr(float f) { return bf2f(f2bf(f)); }
static __device__ __forceinline__ u32 pack2(float lo, float hi) { return (u32)f2bf(lo) | ((u32)f2bf(hi) << 16); }
// sigmoid as the served kernel (fast exp, refined reciprocal, div.rn fallback for extreme denominators)
static __device__ __forceinline__ float sigm(float x) {
  const float den = 1.f + __expf(-x);
  float r;
  asm("{ .reg .f32 rr,er,ne; .reg .b32 bits; .reg .pred regular;\n"
      "mov.b32 bits,%1; add.u32 bits,bits,0x01800000; and.b32 bits,bits,0x7f800000;\n"
      "setp.gt.u32 regular,bits,0x01ffffff; rcp.approx.ftz.f32 rr,%1;\n"
      "fma.rn.f32 er,%1,rr,0fbf800000; neg.f32 ne,er; fma.rn.f32 %0,rr,ne,rr;\n"
      "@!regular div.rn.f32 %0,0f3f800000,%1; }" : "=f"(r) : "f"(den));
  return r;
}
static __device__ __forceinline__ float rsqrt_fast(float x) { float r; asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x)); return r; }
static __device__ __forceinline__ void wait_parity(u32 bar, u32 par) {
  u32 done = 0;
  while (!done) asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }" : "=r"(done) : "r"(bar), "r"(par) : "memory");
}
#define MMA(c, a0, a1, a2, a3, b0, b1) \
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};" \
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1))
#define LDM4(a0, a1, a2, a3, addr) \
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(addr))
#define SYNC() asm volatile("bar.sync 1, 256;" ::: "memory")
static __device__ __forceinline__ void ffma2(float& d0, float& d1, float a0, float a1, float b0, float b1) {
  asm("{ .reg .b64 ra, rb, rd; mov.b64 ra, {%2, %3}; mov.b64 rb, {%4, %5}; mov.b64 rd, {%0, %1}; fma.rn.f32x2 rd, ra, rb, rd; mov.b64 {%0, %1}, rd; }"
      : "+f"(d0), "+f"(d1) : "f"(a0), "f"(a1), "f"(b0), "f"(b1));
}
#if GLM53_C1_TP >= 8
#if defined(FB) || defined(GB)
#if GLM53_C1_TP == 8
#if NH != 8 || TT != 6 || !defined(PAR_INIT) || !defined(GOFF) || !defined(SINGLE_TICKET)
#error "Gate copy needs the local packet6sync schedule"
#endif
#else
#if NH != 4 || TT != 6 || !defined(PAR_INIT) || !defined(GOFF) || !defined(SINGLE_TICKET)
#error "Gate copy needs the local packet6sync schedule"
#endif
#endif  // GLM53_C1_TP
// PAR_INIT creates four one-arrival full barriers before the CTA role
// is known. A recurrent CTA never enters the projection stage loop.
// Barriers 0 and 1 therefore serve F and G copies independently.
static __device__ __forceinline__ u32 gate_bar(unsigned char* smem, int i) {
  return smem_u32(smem + STAGES * STB + 2 * 8 * 16 * 8 * 4 + TT * XRS * 2 + i * 8);
}
template<int BURST>
static __device__ __forceinline__ void gate_issue(
    const u16* src, u16* dst, int h, u32 bar, int lane) {
  static_assert(BURST == 1 || BURST == 16 || BURST == 128);
  // 128 copies use the original rows and scatter to the 136-wide
  // layout. The two bulk cases use the same prepacked weights.
  constexpr int STRIDE = BURST == 128 ? 128 : WRS;
  constexpr int BYTES = 128 * STRIDE * 2 / BURST;
  if (!lane)
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
                 :: "r"(bar), "r"((u32)(128 * STRIDE * 2)) : "memory");
  __syncwarp();
#pragma unroll
  for (int i = lane; i < BURST; i += 32)
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                 :: "r"(smem_u32(dst + i * (128 / BURST) * WRS)),
                    "l"((u64)(src + (h * 128 + i * (128 / BURST)) * STRIDE)), "r"((u32)BYTES), "r"(bar) : "memory");
}
#endif
#endif  // GLM53_C1_TP
// ---- H90 helpers ----
static __device__ __forceinline__ float4 ldr4(const float* p) {
  float4 v;
  LOAD_PACKET(v, p);
  return v;
}
static __device__ __forceinline__ u32 ldr_u32(const u32* p) {
  u32 v; asm volatile("ld.relaxed.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v;
}
#if GLM53_C1_TP == 4
#if defined(F16_GATE) || defined(FAST_POLL) || defined(HEAD_OUT) || defined(BOTH_OUT) || defined(PAR_INIT) || defined(RELEASE_EARLY)
#if TT != 6 || NH != 16 || STAGES != 4 || !defined(DUAL_O_PRELOAD) || !defined(PARALLEL_EPI) || !defined(AB_FOLD4) || !defined(SINGLE_TICKET) || !defined(GOFF) || !defined(PB) || !defined(COALESCED_GATE)
#error "TP4 persistent KDA schedule requires the six-token fused build"
#endif
#endif
#elif GLM53_C1_TP == 8
#if defined(F16_GATE) || defined(FAST_POLL) || defined(HEAD_OUT) || defined(BOTH_OUT) || defined(PAR_INIT) || defined(RELEASE_EARLY)
#if TT != 6 || (NH != 8 && NH != 16) || STAGES != 4 || !defined(DUAL_O_PRELOAD) || !defined(PARALLEL_EPI) || !defined(AB_FOLD4) || !defined(SINGLE_TICKET) || !defined(GOFF) || !defined(PB) || !defined(COALESCED_GATE)
#error "TP4/TP8 persistent KDA schedule requires the six-token fused build"
#endif
#endif
#elif GLM53_C1_TP == 16
#if defined(F16_GATE) || defined(FAST_POLL) || defined(HEAD_OUT) || defined(BOTH_OUT) || defined(PAR_INIT) || defined(RELEASE_EARLY)
#if TT != 6 || (NH != 4 && NH != 8 && NH != 16) || STAGES != 4 || !defined(DUAL_O_PRELOAD) || !defined(PARALLEL_EPI) || !defined(AB_FOLD4) || !defined(SINGLE_TICKET) || !defined(GOFF) || !defined(PB) || !defined(COALESCED_GATE)
#error "TP4/TP8 persistent KDA schedule requires the six-token fused build"
#endif
#endif
#else
#if defined(ASYNC_F) || defined(ASYNC_G) || defined(F16_GATE) || defined(FAST_POLL) || defined(HEAD_OUT) || defined(BOTH_OUT) || defined(PAR_INIT) || defined(RELEASE_EARLY)
#if TT != 6 || NH != 16 || STAGES != 4 || !defined(DUAL_O_PRELOAD) || !defined(PARALLEL_EPI) || !defined(AB_FOLD4) || !defined(SINGLE_TICKET) || !defined(GOFF) || !defined(PB) || !defined(COALESCED_GATE)
#error "TP4 persistent KDA schedule requires the six-token fused build"
#endif
#endif
#endif  // GLM53_C1_TP
// PB: K tagged float4 rows polled together (all loads in flight at once, then only the stale ones re-read)
template <int K>
static __device__ __forceinline__ void poll4(float4 (&v)[K], const float* const (&p)[K], u32 tag) {
#pragma unroll
  for (int k = 0; k < K; ++k) v[k] = ldr4(p[k]);
  const u32 z0 = rt_zero();
  for (;;) {
#ifdef FAST_POLL
    // Combine tag mismatches without a short-circuit dependency chain.
    u32 stale = 0;
#pragma unroll
    for (int k = 0; k < K; ++k) stale |= tagw(v[k], z0) ^ tag;
    if (stale == 0) return;
#else
    bool ok = true;
#pragma unroll
    for (int k = 0; k < K; ++k) ok = ok && (tagw(v[k], z0) == tag);
    if (ok) return;
#endif
#pragma unroll
    for (int k = 0; k < K; ++k) if (tagw(v[k], z0) != tag) v[k] = ldr4(p[k]);
  }
}
static __device__ __forceinline__ float comp3(const float4 v, int c) { return c == 0 ? v.x : (c == 1 ? v.y : v.z); }
// LON: BF16 sentinel of an On slot not written yet this generation (cvt.rn never yields 0xFFFF)
#define ON_SENT 0xFFFFu
static __device__ __forceinline__ bool on_ok(u32 v) { return (v & 0xFFFFu) != ON_SENT && (v >> 16) != ON_SENT; }
#ifdef PAIR
static __device__ __forceinline__ u32 cl_rank() { u32 r; asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r)); return r; }
static __device__ __forceinline__ u32 mapa_u32(u32 a, u32 rank) { u32 r; asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(rank)); return r; }
static __device__ __forceinline__ void st_async_f32(u32 raddr, float v, u32 rbar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.b32 [%0], %1, [%2];" :: "r"(raddr), "r"(__float_as_uint(v)), "r"(rbar) : "memory");
}
static __device__ __forceinline__ void wait_cl(u32 bar) {
  u32 done = 0;
  while (!done) asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }" : "=r"(done) : "r"(bar), "r"(0u) : "memory");
}
/* permuted chunked-form operand layout: channel e = 4*e4 + c4 -> ((e4*2 + (c4&1))*6 + t)*2 + (c4>>1), so the thread
   owning the even (x,z) or odd (y,w) accumulator chain of float4 group e4 reads [t, t+1] x [lo, hi] in one LDS.128 */
#define PIDX(e, t) (((((e) >> 2) * 2 + ((e) & 1)) * 6 + (t)) * 2 + (((e) >> 1) & 1))
#endif

#ifdef PROF
#define TSW(k) do { u64 _t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(_t)); ts[(u64)bid * 16 + (k)] = _t; } while (0)
#define TS(k) do { if (threadIdx.x == 0) { u64 _t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(_t)); ts[(u64)bid * 16 + (k)] = _t; } } while (0)
#else
#define TS(k) do {} while (0)
#define TSW(k) do {} while (0)
#endif

// order index -> 16-row tile id: f_a, g_a, then k,q per head, then beta, then v chunk-major
#define T_FA (ROW_FA / 16)
#define T_GA (ROW_GA / 16)
#define T_BETA (ROW_BETA / 16)
#define NBT (NH / 16)
static __device__ __forceinline__ int tile_of(int o) {
#if NH % 16
  /* H80: beta + f_a + g_a rows [3*DD, NQKV) first (they share tiles), then k,q per head, then v chunk-major */
#if GLM53_C1_TP == 16
  if (o >= NINPUT) return NINPUT;
  if (o < NINPUT - T_BETA) return T_BETA + o;
  o -= NINPUT - T_BETA;
#else
  if (o < NTILE - T_BETA) return T_BETA + o;
  o -= NTILE - T_BETA;
#endif  // GLM53_C1_TP
  if (o < NH * 16) { int h = o >> 4, r = o & 15; return r < 8 ? (DD / 16) + h * 8 + r : h * 8 + (r - 8); }
  o -= NH * 16;
  { int c = o / NH, h = o % NH; return (2 * DD) / 16 + h * 8 + c; }
#endif
  if (o < 8) return T_FA + o;
  o -= 8;
  if (o < 8) return T_GA + o;
  o -= 8;
  if (o < NH * 16) { int h = o >> 4, r = o & 15; return r < 8 ? (DD / 16) + h * 8 + r : h * 8 + (r - 8); }
  o -= NH * 16;
  if (o < NBT) return T_BETA + o;
  o -= NBT;
  { int c = o / NH, h = o % NH; return (2 * DD) / 16 + h * 8 + c; }
}

struct Args {
  const u16* W;        // [NQKV, HID] bf16 fused qkvbfg weight
  const u16* X;        // [TT, HID] bf16
  const u16* Wfb;      // [DD, 128] bf16
  const u16* Wgb;      // [DD, 128] bf16
  const float* convw;  // [3*DD, 4] fp32
  const u16* cst;      // conv state (channel-first view [S, 3*DD, 3]) bf16
  i64 cs_slot, cs_ch, cs_t;
  const float* alog;   // [NH]
  const float* dtb;    // [DD]
  const float* normw;  // [128] fp32
  const float* state;  // [S, NH, DV, DK] fp32 (inner contiguous)
  i64 st_slot;
  const u16* Wo;       // [HID, DD] bf16
  const int* slots;    // [1] committed state slot
  const int* srows;    // [1] scratch row (conv window)
  const int* rrows;    // [1] ring row
  u16* cwin; i64 cw_row, cw_t, cw_ch, cw_i;     // conv window view [rows, Q, 3*DD, 3] bf16
  u16* rawv; i64 rv_row, rv_h, rv_t;            // [S_ring, NH, L, 128] bf16
  u16* rawk; i64 rk_row, rk_h, rk_t;
  float* ringg; i64 rg_row, rg_h, rg_t;         // [S_ring, NH, L, 128] fp32
  float* ringb; i64 rb_row, rb_h, rb_t;         // [S_ring, NH, L] fp32
  float lower_bound, eps;
  float* P;            // [NQKV, 8] fp32 scratch
  u16* On;             // [TT, DD] bf16 scratch (LON: [3][6][DD], buffer gen % 3, sentinel-cleared one ahead)
  u16* Y;              // [TT, HID] bf16 out
  int* ctl;            // [0] gen, [1] done, [32] heads done
  int NS;
  u64* ts;
#if GLM53_C1_TP >= 8
#if GLM53_C1_TP == 8
#if defined(MCAST8)
#if TT != 6 || NH != 8 || !defined(HEAD_OUT) || !defined(ONE_TICKET)
#error "TP8 multicast requires the 6-row persistent packet kernel"
#endif
  u32* dest;
  u64 slot_words;
  const u32* steps;
#endif
#else
#if defined(MCAST16)
#if TT != 6 || NH != 4 || !defined(HEAD_OUT) || !defined(ONE_TICKET)
#error "TP16 multicast requires the 6-row persistent packet kernel"
#endif
  u32* dest;
  u64 slot_words;
  const u32* steps;
#endif
#endif  // GLM53_C1_TP
#endif  // GLM53_C1_TP
};

#ifdef HEAD_OUT
// Each head owns 128 q rows with two 128-bit packets per row.
// Only this head's core CTA consumes the corresponding q rows. Its RMS
// barrier follows all q reads, so the CTA can reuse the first 128 packets.
// The low 22 bits identify the generation. A set sign bit marks output.
// Every width including padded launches writes fresh q tags with sign zero
// to this entire range. A packet left by the previous launch has a distinct
// generation even when the 22-bit counter wraps. Padded readers bypass P.
#if GLM53_C1_TP >= 8
// Each output warp reads channels for its one or two heads and synchronizes before
#else
// Each output warp reads channels for its two heads and synchronizes before
#endif  // GLM53_C1_TP
// reloading the transposed halfwords in the original tensor-core order.
#define OTAG (PTAG ^ 0x80000000u)
#ifdef SPLIT_HEAD
// SPLIT_HEAD runs only at M6. P reserves twelve floats per channel for
// up to seven tokens. M6 uses eight for the input packets. Keep the input
// packets immutable until both CTAs finish and write disjoint tagged
// outputs in the remaining storage, including on every padded launch.
static_assert(NQKV * 8 + 2 * DD * 4 <= NQKV * 12);
#define SPLIT_DST(PTR,h,c,p) ((PTR) + NQKV * 8 + (((p) * DD + (h) * 128 + (c)) * 4))
#endif
static __device__ __forceinline__ uint4 read128(const float* src) {
  uint4 u;
  asm volatile("{ .reg .b128 r; ld.relaxed.gpu.global.b128 r, [%4]; mov.b128 {%0,%1,%2,%3}, r; }"
    : "=r"(u.x),"=r"(u.y),"=r"(u.z),"=r"(u.w) : "l"(src) : "memory");
  return u;
}
static __device__ __forceinline__ void write128(float* dst, u32 x, u32 y, u32 z, u32 tag) {
  asm volatile("{ .reg .b128 r; mov.b128 r, {%1,%2,%3,%4}; st.relaxed.gpu.global.b128 [%0], r; }"
    :: "l"(dst),"r"(x),"r"(y),"r"(z),"r"(tag) : "memory");
}
template<int count>
static __device__ __forceinline__ void read_out(const Args& a, int gen, u16* xs, int head, int lane, bool padded) {
#if GLM53_C1_TP == 8
  static_assert(TT == 6 && (NH == 8 || NH == 16) && HPC == 1);
#elif GLM53_C1_TP == 16
  static_assert(TT == 6 && (NH == 4 || NH == 8 || NH == 16) && HPC == 1);
#else
  static_assert(TT == 6 && NH == 16 && HPC == 1);
#endif  // GLM53_C1_TP
#ifdef SPLIT_HEAD
  static_assert(count == 4 && DD == 512);
  uint4 packets[count * 2] = {};
  if (!padded) {
    const float* src[count * 2];
#pragma unroll
    for (int i = 0; i < count * 2; ++i) {
      src[i] = SPLIT_DST(a.P, head, lane + 32 * (i % count), i / count);
      packets[i] = read128(src[i]);
    }
    for (;;) {
      u32 stale = 0;
#pragma unroll
      for (int i = 0; i < count * 2; ++i) stale |= packets[i].w ^ OTAG;
      if (!stale) break;
#pragma unroll
      for (int i = 0; i < count * 2; ++i) if (packets[i].w != OTAG) packets[i] = read128(src[i]);
    }
  }
#pragma unroll
  for (int i = 0; i < count; ++i) {
    // All unused payload words are zero. Keep them live because the
    // SM103 PTX assembler can otherwise split a b128 read into independent
    // 32-bit tag and data loads. Verify the final load width in SASS.
    const uint4 lead = packets[i], trail = packets[i + count];
    ((uint4*)xs)[head * 128 + lane + 32 * i] =
        make_uint4(lead.x, lead.y, trail.x | trail.y | trail.z, lead.z);
  }
#else
  uint4 r[count];
#pragma unroll
  for (int i = 0; i < count; ++i) r[i] = uint4{};
  if (!padded) {
    const float* rows[count];
#pragma unroll
    for (int i = 0; i < count; ++i) {
      const int h = head + (i / 4) * 8, c = lane + 32 * (i % 4);
      rows[i] = a.P + h * 128 * 8 + 4 * c;
    }
#pragma unroll
    for (int i = 0; i < count; ++i) r[i] = read128(rows[i]);
    for (;;) {
      // Combine tag mismatches without a short-circuit dependency chain.
    u32 stale = 0;
#pragma unroll
      for (int i = 0; i < count; ++i) stale |= r[i].w ^ OTAG;
      if (!stale) break;
#pragma unroll
      for (int i = 0; i < count; ++i) if (r[i].w != OTAG) r[i] = read128(rows[i]);
    }
  }
#pragma unroll
  for (int i = 0; i < count; ++i) {
    const int h = head + (i / 4) * 8, c = lane + 32 * (i % 4);
#if GLM53_C1_TP == 0
    u16* dst = xs + h * 128 + c;
    constexpr int pitch = DD + 8;
    dst[0] = (u16)r[i].x; dst[pitch] = (u16)(r[i].x >> 16);
    dst[2 * pitch] = (u16)r[i].y; dst[3 * pitch] = (u16)(r[i].y >> 16);
    dst[4 * pitch] = (u16)r[i].z; dst[5 * pitch] = (u16)(r[i].z >> 16);
#else
#ifdef O_TRANSPOSE
    // One naturally aligned record per channel. The tag has served its
    // purpose, and the last two columns feed the unused MMA columns.
    const uint4 packet = make_uint4(r[i].x, r[i].y, r[i].z, 0u);
    ((uint4*)xs)[h * 128 + c] = packet;
#else
    u16* dst = xs + h * 128 + c;
    constexpr int pitch = DD + 8;
    dst[0] = (u16)r[i].x; dst[pitch] = (u16)(r[i].x >> 16);
    dst[2 * pitch] = (u16)r[i].y; dst[3 * pitch] = (u16)(r[i].y >> 16);
    dst[4 * pitch] = (u16)r[i].z; dst[5 * pitch] = (u16)(r[i].z >> 16);
#endif
#endif  // GLM53_C1_TP
  }
#endif  // SPLIT_HEAD
  __syncwarp();
}
#endif
#ifdef DUAL_O
#if GLM53_C1_TP >= 8
// S4: after ntl complete four-slot projection passes, the output tiles
// occupy NKO consecutive slots each, starting at 0 and NKO. TP8 has
// one 1024-column chunk per tile, TP4 two. There is no producer reuse.
#else
// S4, K=2048: tile 0 occupies slots 0,1 and tile 1 occupies 2,3. The
// producer stops after those slots, so no more empty arrivals are needed.
#endif  // GLM53_C1_TP
// Each warp runs two independent MMA chains in the original K order.
template<bool TWO>
static __device__ __forceinline__ void project_tail(
    const Args& a, int bid, int gen, int ntl, unsigned char* smem,
    u64* full, u64* obar, u16* xs, bool padded) {
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int g = lane >> 2, q = lane & 3;
  constexpr int pitch = DD + 8;
#ifndef HEAD_OUT
  if (tid == 0) {
    spin_ge(a.ctl + 32, HDONE * (gen + 1));
    asm volatile("fence.proxy.async.global;" ::: "memory");
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    const u32 ob = smem_u32(obar);
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
                 :: "r"(ob), "r"((u32)(TT * DD * 2)) : "memory");
    for (int r = 0; r < TT; ++r)
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                   :: "r"(smem_u32(xs + r * pitch)), "l"((u64)(a.On + (u64)r * DD)), "r"((u32)(DD * 2)), "r"(ob) : "memory");
  }
#endif
#if GLM53_C1_TP == 16
  float c0[4] = {}, c1[4] = {};
#if defined(MCAST16)
  // project_tail follows griddepcontrol.wait. The preceding boundary has
  // incremented every active row, possibly across a 32-bit wrap.
  u32 step;
  const int rt = (tid >> 4) & 7;
  asm volatile("ld.acquire.gpu.global.u32 %0, [%1];"
               : "=r"(step) : "l"(a.steps + (rt < TT ? rt : 0)) : "memory");
#endif
#if NH == 4
  // W_o and On each have four complete 128-channel slices. The other
  // four warps post zero partials and join the same CTA reduction.
  if (warp < 4) {
#endif
#endif  // GLM53_C1_TP
  const u32 base = smem_u32(smem + (lane & 15) * ROWB + (warp * 128 + (lane >> 4) * 8) * 2);
  const u32 par = (u32)(ntl & 1);
#if GLM53_C1_TP == 8
#if defined(MCAST8)
  // project_tail follows griddepcontrol.wait. The preceding boundary has
  // incremented every active row, possibly across a 32-bit wrap.
  u32 step;
  const int rt = (tid >> 4) & 7;
  asm volatile("ld.acquire.gpu.global.u32 %0, [%1];"
               : "=r"(step) : "l"(a.steps + (rt < TT ? rt : 0)) : "memory");
#endif
#endif  // GLM53_C1_TP
#ifdef DUAL_O_PRELOAD
  // Pull the first K chunk of each tile to registers during the On wait.
  uint4 w0[8], w1[8];
  wait_parity(smem_u32(full), par);
#if GLM53_C1_TP >= 8
  if (TWO) wait_parity(smem_u32(full + NKO), par);
#else
  if (TWO) wait_parity(smem_u32(full + 2), par);
#endif  // GLM53_C1_TP
#pragma unroll
  for (int s = 0; s < 8; ++s) {
    LDM4(w0[s].x, w0[s].y, w0[s].z, w0[s].w, base + s * 32);
#if GLM53_C1_TP >= 8
    if (TWO) LDM4(w1[s].x, w1[s].y, w1[s].z, w1[s].w, base + NKO * STB + s * 32);
  }
#else
    if (TWO) LDM4(w1[s].x, w1[s].y, w1[s].z, w1[s].w, base + 2 * STB + s * 32);
  }
#endif  // GLM53_C1_TP
#endif
#ifdef HEAD_OUT
#if GLM53_C1_TP >= 8
  read_out<4 * NKO>(a, gen, xs, warp, lane, padded);
#else
  read_out<8>(a, gen, xs, warp, lane, padded);
#endif  // GLM53_C1_TP
#else
  wait_parity(smem_u32(obar), 0u);
#endif
  u64* ts = a.ts;
  (void)ts;
  TS(5);
#if GLM53_C1_TP == 8
  float c0[4] = {}, c1[4] = {};
#pragma unroll
  for (int k = 0; k < NKO; ++k) {
#elif GLM53_C1_TP == 16

#pragma unroll
  for (int k = 0; k < NKO; ++k) {
#else
  float c0[4] = {}, c1[4] = {};
#pragma unroll
  for (int k = 0; k < 2; ++k) {
#endif  // GLM53_C1_TP
#ifdef DUAL_O_PRELOAD
    if (k != 0)
#endif
    {
      wait_parity(smem_u32(full + k), par);
#if GLM53_C1_TP == 4
      if (TWO) wait_parity(smem_u32(full + k + 2), par);
    }
#ifdef O_TRANSPOSE
    // Read row-major [channel,token] records directly into the right
    // operand of row.col m16n8k16. Lane 4*t+q receives two channels at
    // 2*q and 2*q+1 for token t, then the corresponding pair at +8.
    // Each warp owns two disjoint 128-channel blocks of xs.
    const u32 head_base = smem_u32(xs + (k * 8 + warp) * 128 * 8);
#ifdef O_TRANSPOSE_X4
    u32 right[4];
#endif
#endif
#elif GLM53_C1_TP == 0
      if (TWO) wait_parity(smem_u32(full + k + 2), par);
    }
#else
      if (TWO) wait_parity(smem_u32(full + k + NKO), par);
    }
#ifdef O_TRANSPOSE
    // Read row-major [channel,token] records directly into the right
    // operand of row.col m16n8k16. Lane 4*t+q receives two channels at
    // 2*q and 2*q+1 for token t, then the corresponding pair at +8.
    // Each warp owns NKO disjoint 128-channel blocks of xs.
    const u32 head_base = smem_u32(xs + (k * 8 + warp) * 128 * 8);
#ifdef O_TRANSPOSE_X4
    u32 right[4];
#endif
#endif
#endif  // GLM53_C1_TP
#pragma unroll
    for (int s = 0; s < 8; ++s) {
      uint4 u, v;
#ifdef DUAL_O_PRELOAD
      if (k == 0) {
        u = w0[s];
        if (TWO) v = w1[s];
      } else
#endif
      {
        const u32 addr = base + k * STB + s * 32;
        LDM4(u.x, u.y, u.z, u.w, addr);
#if GLM53_C1_TP == 4
        if (TWO) LDM4(v.x, v.y, v.z, v.w, addr + 2 * STB);
      }
#ifdef O_TRANSPOSE
#ifdef O_TRANSPOSE_X4
      if (!(s & 1))
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
          : "=r"(right[0]), "=r"(right[1]), "=r"(right[2]), "=r"(right[3])
          : "r"(head_base + (s * 16 + lane) * 16) : "memory");
      const u32 b0 = right[(s & 1) * 2], b1 = right[(s & 1) * 2 + 1];
#else
      u32 b0, b1;
      asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];"
          : "=r"(b0), "=r"(b1) : "r"(head_base + (s * 16 + (lane & 15)) * 16) : "memory");
#endif
#else
      u32 b0 = 0, b1 = 0;
      if (g < TT) {
        const u32* xr = (const u32*)(xs + g * pitch + (k * 8 + warp) * 128 + 16 * s);
        b0 = xr[q]; b1 = xr[q + 4];
      }
#endif
#elif GLM53_C1_TP == 0
        if (TWO) LDM4(v.x, v.y, v.z, v.w, addr + 2 * STB);
      }
      u32 b0 = 0, b1 = 0;
      if (g < TT) {
        const u32* xr = (const u32*)(xs + g * pitch + (k * 8 + warp) * 128 + 16 * s);
        b0 = xr[q]; b1 = xr[q + 4];
      }
#else
        if (TWO) LDM4(v.x, v.y, v.z, v.w, addr + NKO * STB);
      }
#ifdef O_TRANSPOSE
#ifdef O_TRANSPOSE_X4
      if (!(s & 1))
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
          : "=r"(right[0]), "=r"(right[1]), "=r"(right[2]), "=r"(right[3])
          : "r"(head_base + (s * 16 + lane) * 16) : "memory");
      const u32 b0 = right[(s & 1) * 2], b1 = right[(s & 1) * 2 + 1];
#else
      u32 b0, b1;
      asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];"
          : "=r"(b0), "=r"(b1) : "r"(head_base + (s * 16 + (lane & 15)) * 16) : "memory");
#endif
#else
      u32 b0 = 0, b1 = 0;
      if (g < TT) {
        const u32* xr = (const u32*)(xs + g * pitch + (k * 8 + warp) * 128 + 16 * s);
        b0 = xr[q]; b1 = xr[q + 4];
      }
#endif
#endif  // GLM53_C1_TP
      MMA(c0, u.x, u.y, u.z, u.w, b0, b1);
      if (TWO) MMA(c1, v.x, v.y, v.z, v.w, b0, b1);
    }
  }
#if GLM53_C1_TP == 16
#if NH == 4
  }
#endif
#endif  // GLM53_C1_TP
  // The upper half of X is free after the QKV loop. Using it avoids
  // racing the QKV reduction on padded rows that publish On early.
  // XOR permutation keeps both the MMA scatter and the final row-major
  // gather conflict-free. A half warp stores 16 adjacent BF16 channels.
#if GLM53_C1_TP == 4
#ifdef O_TRANSPOSE
  // No warp may overwrite a peer's late activation read. Reuse only
  // bytes after the [2048,8] packed rows, still inside the X buffer.
  static_assert(8 * DD + 4096 <= TT * XRS && TT == 6 && NH == 16);
  float* out = (float*)(xs + 8 * DD);
#else
  float* out = (float*)(xs + TT * pitch);
#endif
#elif GLM53_C1_TP == 8
#ifdef O_TRANSPOSE
  // No warp may overwrite a peer's late activation read. Reuse only
  // bytes after the [DD,8] packed rows, still inside the X buffer.
  static_assert(8 * DD + 4096 <= TT * XRS && TT == 6 && (NH == 8 || NH == 16));
  float* out = (float*)(xs + 8 * DD);
#else
  float* out = (float*)(xs + TT * pitch);
#endif
#elif GLM53_C1_TP == 16
#ifdef O_TRANSPOSE
  // No warp may overwrite a peer's late activation read. Reuse only
  // bytes after the [DD,8] packed rows, still inside the X buffer.
  static_assert(8 * DD + 4096 <= TT * XRS && TT == 6 && (NH == 4 || NH == 8 || NH == 16));
  float* out = (float*)(xs + 8 * DD);
#else
  float* out = (float*)(xs + TT * pitch);
#endif
#else
  float* out = (float*)(xs + TT * pitch);
#endif  // GLM53_C1_TP
  const int idx = warp * 128 + q * 32 + (q * 8 ^ g);
  out[idx] = c0[0]; out[idx ^ 16] = c0[1];
  out[idx ^ 8] = c0[2]; out[idx ^ 24] = c0[3];
  if (TWO) {
    float* hi = out + 1024;
    hi[idx] = c1[0]; hi[idx ^ 16] = c1[1];
    hi[idx ^ 8] = c1[2]; hi[idx ^ 24] = c1[3];
  }
  SYNC();
  const int tile = tid >> 7, tk = (tid >> 4) & 7, row = tid & 15;
  if ((TWO || tile == 0) && tk < TT) {
    const int src = tile * 1024 + ((tid & 127) ^ ((tk >> 1) * 8));
    float sum = 0.f;
#pragma unroll
#if GLM53_C1_TP == 8
    for (int w = 0; w < 8; ++w) sum += out[src + w * 128];
#if defined(MCAST8)
    const u32 z = f2bf(sum);
    const int ch = (bid + tile * a.NS) * 16 + row;
    a.Y[tk * HID + ch] = (u16)z;
    // One half warp owns each token. Both halves take the same branch.
    // The ring uses negative zero as the not-yet-arrived sentinel.
    const u32 remote = z == 0x8000u ? 0u : z;
    const u32 word = remote | (__shfl_xor_sync(0xffffffffu, remote, 1) << 16);
    const u64 off = (step & 3u) * a.slot_words + tk * (HID / 2) + (ch >> 1);
    const u32 w1 = __shfl_xor_sync(0xffffffffu, word, 2);
    const u32 w2 = __shfl_xor_sync(0xffffffffu, word, 4);
    const u32 w3 = __shfl_xor_sync(0xffffffffu, word, 6);
    if (!(row & 7))
        asm volatile("multimem.st.relaxed.sys.global.v4.bf16x2 [%0], {%1,%2,%3,%4};"
                     :: "l"(a.dest + off), "r"(word), "r"(w1), "r"(w2), "r"(w3) : "memory");
#else
    a.Y[tk * HID + (bid + tile * a.NS) * 16 + row] = f2bf(sum);
#endif
#elif GLM53_C1_TP == 16
    for (int w = 0; w < (NH == 4 ? 4 : 8); ++w) sum += out[src + w * 128];
#if defined(MCAST16)
    const u32 z = f2bf(sum);
    const int ch = (bid + tile * a.NS) * 16 + row;
    a.Y[tk * HID + ch] = (u16)z;
    // One half warp owns each token. Both halves take the same branch.
    // The ring uses negative zero as the not-yet-arrived sentinel.
    const u32 remote = z == 0x8000u ? 0u : z;
    const u32 word = remote | (__shfl_xor_sync(0xffffffffu, remote, 1) << 16);
    const u64 off = (step & 3u) * a.slot_words + tk * (HID / 2) + (ch >> 1);
    const u32 w1 = __shfl_xor_sync(0xffffffffu, word, 2);
    const u32 w2 = __shfl_xor_sync(0xffffffffu, word, 4);
    const u32 w3 = __shfl_xor_sync(0xffffffffu, word, 6);
    if (!(row & 7))
        asm volatile("multimem.st.relaxed.sys.global.v4.bf16x2 [%0], {%1,%2,%3,%4};"
                     :: "l"(a.dest + off), "r"(word), "r"(w1), "r"(w2), "r"(w3) : "memory");
#else
    a.Y[tk * HID + (bid + tile * a.NS) * 16 + row] = f2bf(sum);
#endif
#else
    for (int w = 0; w < 8; ++w) sum += out[src + w * 128];
    a.Y[tk * HID + (bid + tile * a.NS) * 16 + row] = f2bf(sum);
#endif  // GLM53_C1_TP
  }
}
#endif

extern "C" __global__ void __launch_bounds__(320, 1) kda_persist(const Args a) {
  extern __shared__ __align__(128) unsigned char smem[];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int NS = a.NS;
  int* ctl = a.ctl;
#ifdef PAIR
  // H90: launched in clusters of 2. One ticket per cluster (ctl[4], modulo the cluster count): the first NH
  // clusters to arrive become the core pairs of heads 0..NH-1, the rest stream (stream bid = 2*(c-NH) + rank).
  // s_mb: [0] AB entries from the partner, [1] O rows for this CTA's norm tokens from the partner.
  __shared__ int s_ticket;
  __shared__ __align__(8) u64 s_mb[2];
  const u32 crank = cl_rank();
  if (tid == 0) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(smem_u32(s_mb)) : "memory");
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(smem_u32(s_mb + 1)) : "memory");
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    if (crank == 0) {
      const int t = (int)atomicInc((unsigned*)(ctl + 4), gridDim.x / 2 - 1);
      s_ticket = t;
      asm volatile("st.shared::cluster.s32 [%0], %1;" :: "r"(mapa_u32(smem_u32(&s_ticket), 1u)), "r"(t) : "memory");
    }
  }
  __syncwarp();
  asm volatile("barrier.cluster.arrive.release.aligned;\n\tbarrier.cluster.wait.acquire.aligned;" ::: "memory");
  const int bid = s_ticket < NH ? NS + 2 * s_ticket + (int)crank : 2 * (s_ticket - NH) + (int)crank;
#elif !defined(NOTICKET)
  // Roles by arrival order, not blockIdx: when a co-running kernel (the AR+mHC cluster kernel, 221 regs x 256
  // threads) holds part of the SMs, the CTAs that become resident first take the core roles (their weight preload
  // runs under the boundary), and the rest stream. ctl[2] counts modulo gridDim.x, so it needs no reset.
  __shared__ int s_ticket;
#ifdef EXITF
#ifdef DYNT
#error "EXITF drops the exit-time reset of the DYNT claim counter ctl[3]"
#endif
  // H129 EXITF: thread 0 reads the generation, then takes its ticket with an acq_rel RMW (the read is ordered before
  // it). The CTA that takes the last ticket (gridDim.x - 1) therefore knows that every CTA of this launch has read the
  // generation, and bumps it right away; nothing else in the launch reads ctl[0] again. This replaces the exit-time
  // fence + exit counter + reset + release chain on the last CTA (~1-2 us of serialized L2 round trips at the grid
  // tail, before the dependent kernel's griddepcontrol.wait can release). The next launch of this layer comes after
  // this grid completed (an AR+mHC boundary with its own griddepcontrol.wait sits between), so no fence is needed.
  __shared__ int s_gen;
#ifdef PAR_INIT
  // Initialize stream barriers while thread 0 acquires the role ticket.
  // Core CTAs never use this high end of the allocation.
  if (warp == 2 && lane < 2 * STAGES + NKC + 1) {
    u64* bars = (u64*)(smem + STAGES * STB + 2 * 8 * 16 * 8 * 4 + TT * XRS * 2);
    u32 n = lane >= STAGES && lane < 2 * STAGES ? 8u : 1u;
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(smem_u32(bars + lane)), "r"(n) : "memory");
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  }
#endif
  if (tid == 0) {
#ifdef SINGLE_TICKET
    // A full grid consumes exactly NCTA tickets. Tag 0x7fc00000..0x7fffffff
    // wraps after 2^22 grids; wrap the ticket word at the same boundary.
    // Both quotient and remainder use a JIT-time constant divisor.
    static_assert(NCTA < 1024, "ticket counter limit");
    const u32 ticket = atomicInc((u32*)(ctl + 2), (NCTA << 22u) - 1u);
    s_gen = ticket / NCTA;
    s_ticket = ticket % NCTA;
#else
    unsigned t;
#ifdef EXITF2
    // H129 EXITF2: an acquire load orders the ticket RMW after the generation read without the acq_rel RMW's fence
    // (EXITF's acq_rel cost every CTA ~0.3-0.7 us at entry, on the late CTAs' critical path)
    int g0;
    asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(g0) : "l"(ctl) : "memory");
    t = atomicInc((unsigned*)(ctl + 2), gridDim.x - 1);
#else
    const int g0 = *(volatile int*)ctl;
    asm volatile("atom.acq_rel.gpu.global.inc.u32 %0, [%1], %2;" : "=r"(t) : "l"(ctl + 2), "r"(gridDim.x - 1) : "memory");
#endif
    s_gen = g0; s_ticket = (int)t;
    if ((int)t == (int)gridDim.x - 1) asm volatile("st.relaxed.gpu.global.s32 [%0], %1;" :: "l"(ctl), "r"(g0 + 1) : "memory");
#endif
  }
#else
  if (tid == 0) s_ticket = (int)atomicInc((unsigned*)(ctl + 2), gridDim.x - 1);
#endif
  __syncthreads();
  const int ncore_ctas = (int)gridDim.x - NS;
#if GLM53_C1_TP >= 8
#ifdef START
  // Start the beta + F projections before assigning the recurrent CTAs.
  static_assert(START == 9 && STAGES == 4 && TT == 6 && HPC == 1);
  const int bid = s_ticket < START ? s_ticket :
        (s_ticket < START + ncore_ctas ? NS + s_ticket - START : s_ticket - ncore_ctas);
#else
  const int bid = s_ticket < ncore_ctas ? NS + s_ticket : s_ticket - ncore_ctas;
#endif
#else
  const int bid = s_ticket < ncore_ctas ? NS + s_ticket : s_ticket - ncore_ctas;
#endif  // GLM53_C1_TP
#else
  const int bid = blockIdx.x;
#endif
  float* P = a.P;
  u64* ts = a.ts;
#if defined(EXITF) && !defined(PAIR) && !defined(NOTICKET)
  const int gen = s_gen;
#else
  const int gen = *(volatile int*)ctl;
#endif
  const int g = lane >> 2, q = lane & 3;
  (void)ts;
  TS(0);

  if (bid < NS) {
    // ======================= stream CTA =======================
    float* red = (float*)(smem + STAGES * STB);                  // [2][8 warps][16][8]
    u16* xs = (u16*)(smem + STAGES * STB + 2 * 8 * 16 * 8 * 4);  // [TT][XRS]
    u64* full = (u64*)(smem + STAGES * STB + 2 * 8 * 16 * 8 * 4 + TT * XRS * 2);
    u64* empty = full + STAGES;
    u64* xbar = empty + STAGES;                                 // [NKC]
    u64* obar = xbar + NKC;
    float* ps = (float*)(obar + 2);                             // [16][8] tile sums for the epilogue
    const int nto = bid < MT ? (MT - bid + NS - 1) / NS : 0;
#ifdef DYNT
    // qkvbfg tiles are claimed from ctl[3] (in tile_of priority order) by the producer, so the CTAs resident first
    // take more of them; tq[jt & 7] = (jt << 16) | tile, tile 0xffff ends the tile phase (an empty ring slot).
    volatile int* tq = (volatile int*)(ps + 16 * 8);
    const int ntl = 0x7fffffff;
#else
#ifdef SKIP4
    static_assert(NH == 4 && NINPUT <= NCTA - NCORE);
    const int ntl = int(bid < NINPUT);
#else
    const int ntl = (NTILE - bid + NS - 1) / NS;
#endif
    const int my = ntl * NKC, tot = my + nto * NKO;
#endif
#ifndef PAR_INIT
    if (tid == 0) {
      for (int b = 0; b < STAGES; ++b) {
        asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(smem_u32(full + b)) : "memory");
        asm volatile("mbarrier.init.shared::cta.b64 [%0], 8;" :: "r"(smem_u32(empty + b)) : "memory");
      }
      for (int kc = 0; kc < NKC; ++kc) asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(smem_u32(xbar + kc)) : "memory");
      asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(smem_u32(obar)) : "memory");
#ifdef DYNT
      for (int i = 0; i < 8; ++i) tq[i] = -1;
#endif
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    }
    __syncthreads();
#endif
    if (warp == 8) {
      // ---- producer: lanes 0..15 each copy one 2 KB row of a 16 x 1024 sub-item ----
#ifdef DYNT
      int jt = 0, kc = 0, tcur = 0, jo = 0;
      bool xdone = false, tiles = true;
      for (int j = 0;; ++j) {
        const int b = j % STAGES;
        if (!tiles && jo >= nto * NKO) break;
        if (j >= STAGES) wait_parity(smem_u32(empty + b), (u32)(((j / STAGES) - 1) & 1));
        const u32 fb = smem_u32(full + b);
        if (tiles && kc == 0) {
          int o = 0;
          if (lane == 0) o = atomicAdd(ctl + 3, 1);
          o = __shfl_sync(0xffffffffu, o, 0);
          if (o >= NTILE) {
            tiles = false;
            if (jt > 0 && !xdone) {  // fewer sub-items than STAGES: X was not requested yet
              xdone = true;
              asm volatile("griddepcontrol.wait;" ::: "memory");
              if (lane < NKC) {
                const u32 xb = smem_u32(xbar + lane);
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(xb), "r"((u32)(TT * KC * 2)) : "memory");
                for (int r = 0; r < TT; ++r)
                  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                               :: "r"(smem_u32(xs + r * XRS + lane * KC)), "l"((u64)(a.X + (u64)r * HID + lane * KC)), "r"((u32)(KC * 2)), "r"(xb) : "memory");
              }
            }
            if (lane == 0) { tq[jt & 7] = (jt << 16) | 0xffff; asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(fb) : "memory"); }
            __syncwarp();
            continue;
          }
          tcur = tile_of(o);
          if (lane == 0) tq[jt & 7] = (jt << 16) | tcur;
        }
        const u16* src;
        if (tiles) src = a.W + (u64)SRC_ROW(tcur * 16 + lane) * HID + kc * KC;
        else { const int task = bid + (jo / NKO) * NS; src = a.Wo + (u64)(task * 16 + lane) * DD + (jo % NKO) * KC; ++jo; }
        if (lane == 0) asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(fb), "r"((u32)(16 * KC * 2)) : "memory");
        __syncwarp();
        if (lane < 16)
          asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                       :: "r"(smem_u32(smem + b * STB + lane * ROWB)), "l"((u64)src), "r"((u32)(KC * 2)), "r"(fb) : "memory");
        if (tiles && ++kc == NKC) { kc = 0; ++jt; }
        if (!xdone && tiles && j == STAGES - 1) {
          xdone = true;
          asm volatile("griddepcontrol.wait;" ::: "memory");
          if (lane < NKC) {
            const u32 xb = smem_u32(xbar + lane);
            asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(xb), "r"((u32)(TT * KC * 2)) : "memory");
            for (int r = 0; r < TT; ++r)
              asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                           :: "r"(smem_u32(xs + r * XRS + lane * KC)), "l"((u64)(a.X + (u64)r * HID + lane * KC)), "r"((u32)(KC * 2)), "r"(xb) : "memory");
          }
        }
      }
#else
      for (int j = 0; j < tot; ++j) {
        const int b = j % STAGES;
        if (j >= STAGES) wait_parity(smem_u32(empty + b), (u32)(((j / STAGES) - 1) & 1));
        const u16* src;
        if (j < my) { const int t = tile_of(bid + (j / NKC) * NS); src = a.W + (u64)SRC_ROW(t * 16 + lane) * HID + (j % NKC) * KC; }
        else { const int jo = j - my, task = bid + (jo / NKO) * NS; src = a.Wo + (u64)(task * 16 + lane) * DD + (jo % NKO) * KC; }
#if GLM53_C1_TP == 16
        const int cols = NH == 4 && j >= my ? DD : KC;
#endif  // GLM53_C1_TP
        const u32 fb = smem_u32(full + b);
#if GLM53_C1_TP == 16
        if (lane == 0) asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(fb), "r"((u32)(16 * cols * 2)) : "memory");
#else
        if (lane == 0) asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(fb), "r"((u32)(16 * KC * 2)) : "memory");
#endif  // GLM53_C1_TP
        __syncwarp();
        if (lane < 16)
          asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
#if GLM53_C1_TP == 16
                       :: "r"(smem_u32(smem + b * STB + lane * ROWB)), "l"((u64)src), "r"((u32)(cols * 2)), "r"(fb) : "memory");
#else
                       :: "r"(smem_u32(smem + b * STB + lane * ROWB)), "l"((u64)src), "r"((u32)(KC * 2)), "r"(fb) : "memory");
#endif  // GLM53_C1_TP
#ifndef PARALLEL_X
        if (j == (STAGES < tot ? STAGES : tot) - 1) {
          asm volatile("griddepcontrol.wait;" ::: "memory");
          if (lane < NKC) {
            const u32 xb = smem_u32(xbar + lane);
            asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(xb), "r"((u32)(TT * KC * 2)) : "memory");
            for (int r = 0; r < TT; ++r)
              asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                           :: "r"(smem_u32(xs + r * XRS + lane * KC)), "l"((u64)(a.X + (u64)r * HID + lane * KC)), "r"((u32)(KC * 2)), "r"(xb) : "memory");
          }
        }
#endif
      }
#endif
      return;
    }
    // padded request (slot < 0): rings / conv windows untouched, output 0 (as the served kernel)
    int slot = -1, srow = -1, rrow = -1;
#define READ_ROWS() do { slot = __ldcg(a.slots); srow = __ldcg(a.srows); rrow = __ldcg(a.rrows); } while (0)
    // tile epilogue for one 16-row tile (rows t16*16 + r): BF16 round, conv(4)+SiLU / sigmoid / raw,
    // ring + conv-window side effects, tagged P store. `sum6` = this lane's row's TT token sums.
#if TT > 6
#define SEQ_EXT , raw_[6], raw_[7]
#define P_EXT_STORE pr[2] = make_float4(out_[6], 0.f, 0.f, __uint_as_float(PTAG));
#else
#define SEQ_EXT
#define P_EXT_STORE
#endif
#define EPI_ROW(ROW, SUMS, CW, CH) do { \
      const int row_ = (ROW); float raw_[TC], out_[TC]; if (!ROW_OK(row_)) break; \
      _Pragma("unroll") for (int k = 0; k < TC; ++k) { raw_[k] = k < TT ? bfr(SUMS[k]) : 0.f; out_[k] = 0.f; } \
      if (row_ < 3 * DD) { \
        const float seq_[TC + 3] = {CH[0], CH[1], CH[2], raw_[0], raw_[1], raw_[2], raw_[3], raw_[4], raw_[5] SEQ_EXT}; \
        _Pragma("unroll") for (int t = 0; t < TT; ++t) { \
          float y = __fmaf_rn(seq_[t], CW[0], seq_[t + 1] * CW[1]); \
          y = __fmaf_rn(seq_[t + 2], CW[2], y); y = __fmaf_rn(seq_[t + 3], CW[3], y); \
          out_[t] = y * sigm(y); \
        } \
        if (!padded) { \
          u16* cwp = a.cwin + srow * a.cw_row + (i64)row_ * a.cw_ch; \
          _Pragma("unroll") for (int t = 0; t < TT; ++t) \
            _Pragma("unroll") for (int i = 0; i < 3; ++i) cwp[t * a.cw_t + i * a.cw_i] = f2bf(seq_[t + i + 1]); \
          if (row_ >= DD) { \
            const int sec_ = row_ >= 2 * DD, ch_ = row_ - (sec_ ? 2 * DD : DD), h_ = ch_ >> 7, c_ = ch_ & 127; \
            u16* rp = sec_ ? a.rawv + rrow * a.rv_row + h_ * a.rv_h + c_ : a.rawk + rrow * a.rk_row + h_ * a.rk_h + c_; \
            const i64 rt = sec_ ? a.rv_t : a.rk_t; \
            _Pragma("unroll") for (int t = 0; t < TT; ++t) rp[t * rt] = f2bf(out_[t]); \
          } \
        } \
      } else if (row_ < ROW_FA) { \
        _Pragma("unroll") for (int t = 0; t < TT; ++t) out_[t] = sigm(raw_[t]); \
        if (!padded) { float* bp = a.ringb + rrow * a.rb_row + (row_ - ROW_BETA) * a.rb_h; \
          _Pragma("unroll") for (int t = 0; t < TT; ++t) bp[t * a.rb_t] = out_[t]; } \
      } else { \
        _Pragma("unroll") for (int t = 0; t < TT; ++t) out_[t] = raw_[t]; \
      } \
      float4* pr = (float4*)(P + (u64)row_ * PRW); \
      pr[0] = make_float4(out_[0], out_[1], out_[2], __uint_as_float(PTAG)); pr[1] = make_float4(out_[3], out_[4], out_[5], __uint_as_float(PTAG)); \
      P_EXT_STORE \
    } while (0)
#ifdef PARALLEL_EPI
#if GLM53_C1_TP == 8
#if (NH != 8 && NH != 16) || TT != 6 || defined(DYNT) || defined(ASYNCEPI)
#error "PARALLEL_EPI requires static TP4/TP8 KDA with TT=6 and synchronous epilogue"
#endif
#elif GLM53_C1_TP == 16
#if (NH != 4 && NH != 8 && NH != 16) || TT != 6 || defined(DYNT) || defined(ASYNCEPI)
#error "PARALLEL_EPI requires static TP4/TP8 KDA with TT=6 and synchronous epilogue"
#endif
#else
#if NH != 16 || TT != 6 || defined(DYNT) || defined(ASYNCEPI)
#error "PARALLEL_EPI requires static TP4 KDA with TT=6 and synchronous epilogue"
#endif
#endif  // GLM53_C1_TP
#define EPI_CHANNEL (tid >> 3)
#define EPI_THREADS 128
#else
#define EPI_CHANNEL (lane & 15)
#define EPI_THREADS 16
#endif
#define EPI_CONST(T_, CW, CH) do { const int _row = (T_) * 16 + EPI_CHANNEL; \
      CW[0] = CW[1] = CW[2] = CW[3] = 0.f; CH[0] = CH[1] = CH[2] = 0.f; \
      if (_row < 3 * DD) { const float4 _w = __ldg((const float4*)(a.convw + _row * 4)); CW[0] = _w.x; CW[1] = _w.y; CW[2] = _w.z; CW[3] = _w.w; \
        if (!padded) { const u16* _c = a.cst + slot * a.cs_slot + (i64)_row * a.cs_ch; \
          CH[0] = bf2f(__ldcg(_c)); CH[1] = bf2f(__ldcg(_c + a.cs_t)); CH[2] = bf2f(__ldcg(_c + 2 * a.cs_t)); } } } while (0)
    if (warp == 9) {
#ifdef PARALLEL_X
#ifdef SKIP4
      // read_out reuses xs. Without a projection there is no XLOAD
      // wait or QKV reduction barrier to order those shared writes.
      if (ntl == 0) return;
#endif
      // The projection uses 4 x 1024 BF16 activation columns. Assign a lane
      // to each (token, K chunk) so X and the weight ring have independent
      // producers. Each xbar still tracks all tokens of one K chunk.
      asm volatile("griddepcontrol.wait;" ::: "memory");
      if (lane < NKC) {
        const u32 xb = smem_u32(xbar + lane);
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
                     :: "r"(xb), "r"((u32)(TT * KC * 2)) : "memory");
      }
      __syncwarp();
      if (lane < TT * NKC) {
        const int r = lane / NKC, k = lane % NKC;
        asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                     :: "r"(smem_u32(xs + r * XRS + k * KC)), "l"((u64)(a.X + (u64)r * HID + k * KC)),
                        "r"((u32)(KC * 2)), "r"(smem_u32(xbar + k)) : "memory");
      }
#endif
#ifdef ASYNCEPI
      // ---- epilogue warp: per tile, 8-warp reduction + epilogue; barrier 3/5: partials ready, 4/6: red freed ----
      asm volatile("griddepcontrol.wait;" ::: "memory");
      READ_ROWS();
      const bool padded = slot < 0 || srow < 0 || rrow < 0;
      for (int jt = 0; jt < ntl; ++jt) {
#ifdef DYNT
        int e;
        do { e = tq[jt & 7]; } while ((e >> 16) != jt);
        if ((e & 0xffff) == 0xffff) break;
        const int t = e & 0xffff;
#else
        const int t = tile_of(bid + jt * NS);
#endif
        float cw[4], chs[3];
        EPI_CONST(t, cw, chs);
        if (jt & 1) asm volatile("bar.sync 5, 288;" ::: "memory"); else asm volatile("bar.sync 3, 288;" ::: "memory");
        const float* rb = red + (jt & 1) * (8 * 16 * 8);
        {
          const int r = lane >> 1, k0 = (lane & 1) * 4;
          float s4[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
          for (int w = 0; w < 8; ++w) {
            const float4 v = *(const float4*)(rb + (w * 16 + r) * 8 + k0);
            s4[0] += v.x; s4[1] += v.y; s4[2] += v.z; s4[3] += v.w;
          }
          *(float4*)(ps + r * 8 + k0) = make_float4(s4[0], s4[1], s4[2], s4[3]);
        }
        __syncwarp();
#ifdef DYNT
        // the tile count is unknown here: free red for tile jt+2 unconditionally (trailing arrivals are unmatched)
        if (jt & 1) asm volatile("bar.arrive 6, 288;" ::: "memory"); else asm volatile("bar.arrive 4, 288;" ::: "memory");
#else
        if (jt < ntl - 2) { if (jt & 1) asm volatile("bar.arrive 6, 288;" ::: "memory"); else asm volatile("bar.arrive 4, 288;" ::: "memory"); }
#endif
        if (lane < 16) {
          const float* sp = ps + lane * 8;
          EPI_ROW(t * 16 + lane, sp, cw, chs);
        }
        __syncwarp();
        if (lane == 0 && jt == 0) TSW(2);
#ifdef DYNT
        if (lane == 0) TSW(3);
#else
        if (lane == 0 && jt == ntl - 1) TSW(3);
#endif
      }
#endif
      return;
    }
    asm volatile("griddepcontrol.wait;" ::: "memory");
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    TS(1);
#ifndef ASYNCEPI
    READ_ROWS();
    const bool padded = slot < 0 || srow < 0 || rrow < 0;
#endif
    u32 b0[NKC][8], b1[NKC][8];
#define XLOAD(KK) do { wait_parity(smem_u32(xbar + (KK)), 0u); _Pragma("unroll") for (int s = 0; s < 8; ++s) { \
      if (g < TT) { const u32* xr = (const u32*)(xs + g * XRS + (KK) * KC + warp * 128 + 16 * s); b0[KK][s] = xr[q]; b1[KK][s] = xr[4 + q]; } \
      else { b0[KK][s] = 0u; b1[KK][s] = 0u; } } } while (0)
#ifndef ASYNCEPI
    float cw[4], chs[3];
#ifndef DYNT
#ifdef PARALLEL_EPI
    if (tid < EPI_THREADS)
#endif
    EPI_CONST(tile_of(bid), cw, chs);
#endif
#endif
#ifndef DUAL_O
    u32 xo0[NKO][8], xo1[NKO][8];
#endif
    float c[4] = {0.f, 0.f, 0.f, 0.f};
#ifdef DUAL_O
    for (int j = 0; j < my; ++j) {
#else
#ifdef DYNT
    int my = 0x7fffffff, tot = 0x7fffffff, ntl_d = 0, tcur = 0;
#else
    const int ntl_d = ntl;
#endif
    for (int j = 0; j < tot; ++j) {
#endif
      const int b = j % STAGES;
      wait_parity(smem_u32(full + b), (u32)((j / STAGES) & 1));
      const u32 abase = smem_u32(smem + b * STB + (lane & 15) * ROWB + (warp * 128 + (lane >> 4) * 8) * 2);
      if (j < my) {
        const int jt = j / NKC, kc = j % NKC;
#ifdef DYNT
        if (kc == 0) {
          const int e = tq[jt & 7];
          if ((e & 0xffff) == 0xffff) {  // end of the tile phase: an empty slot
            __syncwarp();
            if (lane == 0) asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(smem_u32(empty + b)) : "memory");
            my = j + 1; tot = my + nto * NKO; ntl_d = jt;
            continue;
          }
          tcur = e & 0xffff;
#ifndef ASYNCEPI
          if (tid < 16) EPI_CONST(tcur, cw, chs);
#endif
        }
#endif
        if (j == 0) TS(9);
#ifdef RELEASE_EARLY
        // Retain this weight stage in registers. After all eight warps
        // have read it, the producer can refill it concurrently with MMA.
        uint4 w[8];
#pragma unroll
        for (int s = 0; s < 8; ++s)
          LDM4(w[s].x, w[s].y, w[s].z, w[s].w, abase + 32 * s);
        __syncwarp();
        if (lane == 0) asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(smem_u32(empty + b)) : "memory");
#define MMA_KC(KK) _Pragma("unroll") for (int s = 0; s < 8; ++s) { MMA(c,w[s].x,w[s].y,w[s].z,w[s].w,b0[KK][s],b1[KK][s]); }
#else
#define MMA_KC(KK) _Pragma("unroll") for (int s = 0; s < 8; ++s) { u32 a0, a1, a2, a3; LDM4(a0, a1, a2, a3, abase + 32 * s); \
          MMA(c, a0, a1, a2, a3, b0[KK][s], b1[KK][s]); }
#endif
        if (jt == 0) {
          switch (kc) { case 0: XLOAD(0); if (j == 0) TS(8); MMA_KC(0) break; case 1: XLOAD(1); if (j == 1) TS(10); MMA_KC(1) break;
                        case 2: XLOAD(2); MMA_KC(2) break; default: XLOAD(3); if (j == 3) TS(11); MMA_KC(3) break; }
        } else {
          switch (kc) { case 0: MMA_KC(0) break; case 1: MMA_KC(1) break; case 2: MMA_KC(2) break; default: MMA_KC(3) break; }
        }
#ifndef RELEASE_EARLY
        __syncwarp();
        if (lane == 0) asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(smem_u32(empty + b)) : "memory");
#endif
        if (kc == NKC - 1) {
          if (jt == 0) TS(12);
#ifdef ASYNCEPI
          if (jt >= 2) { if (jt & 1) asm volatile("bar.sync 6, 288;" ::: "memory"); else asm volatile("bar.sync 4, 288;" ::: "memory"); }
          {
            float* rb = red + (jt & 1) * (8 * 16 * 8);
            rb[(warp * 16 + g) * 8 + 2 * q] = c[0]; rb[(warp * 16 + g) * 8 + 2 * q + 1] = c[1];
            rb[(warp * 16 + g + 8) * 8 + 2 * q] = c[2]; rb[(warp * 16 + g + 8) * 8 + 2 * q + 1] = c[3];
            c[0] = c[1] = c[2] = c[3] = 0.f;
            if (jt & 1) asm volatile("bar.arrive 5, 288;" ::: "memory"); else asm volatile("bar.arrive 3, 288;" ::: "memory");
          }
#else
          float* rb = red + (jt & 1) * (8 * 16 * 8);
          rb[(warp * 16 + g) * 8 + 2 * q] = c[0]; rb[(warp * 16 + g) * 8 + 2 * q + 1] = c[1];
          rb[(warp * 16 + g + 8) * 8 + 2 * q] = c[2]; rb[(warp * 16 + g + 8) * 8 + 2 * q + 1] = c[3];
          c[0] = c[1] = c[2] = c[3] = 0.f;
          SYNC();
          if (tid < 128) {
#ifdef DYNT
            const int t = tcur;
#else
            const int t = tile_of(bid + jt * NS);
#endif
            const int r = tid >> 3, tk = tid & 7;
            float s = 0.f;
#pragma unroll
            for (int w = 0; w < 8; ++w) s += rb[(w * 16 + r) * 8 + tk];
#ifdef PARALLEL_EPI
            // Each aligned eight-lane group owns one channel. Keep both spare
            // lanes in every shuffle. All 16 channels of a tile have one role.
            const int row = t * 16 + r;
            const float raw = bfr(s);
            float out = raw;
            float x1 = 0.f, x2 = 0.f;
            if (row < 3 * DD) {
              const float p1 = __shfl_up_sync(0xffffffffu, raw, 1, 8);
              const float p2 = __shfl_up_sync(0xffffffffu, raw, 2, 8);
              const float p3 = __shfl_up_sync(0xffffffffu, raw, 3, 8);
              x1 = tk == 0 ? chs[2] : p1;
              x2 = tk == 0 ? chs[1] : (tk == 1 ? chs[2] : p2);
              const float x3 = tk == 0 ? chs[0] : (tk == 1 ? chs[1] : (tk == 2 ? chs[2] : p3));
              float y = __fmaf_rn(x3, cw[0], x2 * cw[1]);
              y = __fmaf_rn(x1, cw[2], y);
              y = __fmaf_rn(raw, cw[3], y);
              out = y * sigm(y);
            } else if (row < ROW_FA) {
              out = sigm(raw);
            }
            const float next1 = __shfl_down_sync(0xffffffffu, out, 1, 8);
            const float next2 = __shfl_down_sync(0xffffffffu, out, 2, 8);
#if GLM53_C1_TP >= 8
            // H8 has 3336 rows. Threads for the last 8 clamped
            // loads must still shuffle, but cannot publish tagged rows.
            if (ROW_OK(row) && (tk == 0 || tk == 3)) {
#else
            if (tk == 0 || tk == 3) {
#endif  // GLM53_C1_TP
              float4* pr = (float4*)P + row * 2 + (tk == 3);
#ifdef HEAD_OUT
              write128((float*)pr, __float_as_uint(out), __float_as_uint(next1), __float_as_uint(next2), PTAG);
#else
              *pr = make_float4(out, next1, next2, __uint_as_float(PTAG));
#endif
            }
            // Only tagged P is needed for the core CTA. Complete all
            // cache stores before the kernel exits as on the original path.
            if (row < 3 * DD) {
              if (!padded && tk < TT) {
                u16* dst = a.cwin + srow * a.cw_row + (i64)row * a.cw_ch + tk * a.cw_t;
                dst[0] = f2bf(x2);
                dst[a.cw_i] = f2bf(x1);
                dst[2 * a.cw_i] = f2bf(raw);
                if (row >= DD) {
                  const bool v = row >= 2 * DD;
                  const int ch = row - (v ? 2 * DD : DD), h = ch >> 7, c0 = ch & 127;
                  u16* rp = v ? a.rawv + rrow * a.rv_row + h * a.rv_h + c0
                              : a.rawk + rrow * a.rk_row + h * a.rk_h + c0;
                  rp[tk * (v ? a.rv_t : a.rk_t)] = f2bf(out);
                }
              }
            } else if (row < ROW_FA) {
              if (!padded && tk < TT)
                a.ringb[rrow * a.rb_row + (row - ROW_BETA) * a.rb_h + tk * a.rb_t] = out;
            }
#else
            ps[r * 8 + tk] = s;
            asm volatile("bar.sync 2, 128;" ::: "memory");
            if (tid < 16) {
              const float* sp = ps + tid * 8;
              EPI_ROW(t * 16 + tid, sp, cw, chs);
            }
#endif
            if (jt == 0) TS(13);
          }
#ifndef DYNT
          if (jt + 1 < ntl && tid < EPI_THREADS) EPI_CONST(tile_of(bid + (jt + 1) * NS), cw, chs);
          if (jt == ntl - 1) TS(3);
#else
          TS(3);
#endif
          if (jt == 0) TS(2);
#endif
        }
#ifndef DUAL_O
      } else {
        // ---- o_proj sub-item: task ti, K chunk kco; warp w covers head h = kco*8 + w ----
        const int jo = j - my, ti = jo / NKO, kco = jo % NKO;
        if (jo == 0) {
#define ORS (DD + 8)
#ifdef LON
          // H90: each warp polls its own heads' On rows (Lamport sentinel, buffer gen % 3) straight into registers:
          // no heads-done flag, no TMA round trip, and a warp starts as soon as its heads are normed.
          {
            const u16* onb = a.On + (u64)(gen % 3) * 6 * DD;
#pragma unroll
            for (int k2 = 0; k2 < NKO; ++k2)
#pragma unroll
              for (int s = 0; s < 8; ++s) {
                if (g < TT) { const u32* xr = (const u32*)(onb + (u64)g * DD + (k2 * 8 + warp) * 128 + 16 * s); xo0[k2][s] = ldr_u32(xr + q); xo1[k2][s] = ldr_u32(xr + 4 + q); }
                else { xo0[k2][s] = 0u; xo1[k2][s] = 0u; }
              }
            for (;;) {
              bool ok = true;
#pragma unroll
              for (int k2 = 0; k2 < NKO; ++k2)
#pragma unroll
                for (int s = 0; s < 8; ++s) ok = ok && on_ok(xo0[k2][s]) && on_ok(xo1[k2][s]);
              if (ok) break;
#pragma unroll
              for (int k2 = 0; k2 < NKO; ++k2)
#pragma unroll
                for (int s = 0; s < 8; ++s) {
                  const u32* xr = (const u32*)(onb + (u64)g * DD + (k2 * 8 + warp) * 128 + 16 * s);
                  if (!on_ok(xo0[k2][s])) xo0[k2][s] = ldr_u32(xr + q);
                  if (!on_ok(xo1[k2][s])) xo1[k2][s] = ldr_u32(xr + 4 + q);
                }
            }
            __syncwarp();
            TS(5);
          }
#else
          if (tid == 0) {
            spin_ge(ctl + 32, HDONE * (gen + 1));
            asm volatile("fence.proxy.async.global;" ::: "memory");
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
            const u32 ob = smem_u32(obar);
            asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(ob), "r"((u32)(TT * DD * 2)) : "memory");
            for (int r = 0; r < TT; ++r)
              asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                           :: "r"(smem_u32(xs + r * ORS)), "l"((u64)(a.On + (u64)r * DD)), "r"((u32)(DD * 2)), "r"(ob) : "memory");
          }
          wait_parity(smem_u32(obar), 0u);
          TS(5);
#pragma unroll
          for (int k2 = 0; k2 < NKO; ++k2)
#pragma unroll
            for (int s = 0; s < 8; ++s) {
              if (g < TT) { const u32* xr = (const u32*)(xs + g * ORS + (k2 * 8 + warp) * 128 + 16 * s); xo0[k2][s] = xr[q]; xo1[k2][s] = xr[4 + q]; }
              else { xo0[k2][s] = 0u; xo1[k2][s] = 0u; }
            }
#endif
        }
#define MMA_KO(KK) _Pragma("unroll") for (int s = 0; s < 8; ++s) { u32 a0, a1, a2, a3; LDM4(a0, a1, a2, a3, abase + 32 * s); \
          MMA(c, a0, a1, a2, a3, xo0[KK][s], xo1[KK][s]); }
        switch (kco) { case 0: MMA_KO(0) break;
#if NKO > 1
          case 1: MMA_KO(1) break;
#endif
#if NKO > 2
          case 2: MMA_KO(2) break;
#endif
#if NKO > 3
          default: MMA_KO(3) break;
#endif
        }
        __syncwarp();
        if (lane == 0) asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(smem_u32(empty + b)) : "memory");
        if (kco == NKO - 1) {
          float* rb = red + ((ntl_d + ti) & 1) * (8 * 16 * 8);
          // red reuse vs the epilogue's last tiles: every P row was consumed before heads-done (data dependency)
          rb[(warp * 16 + g) * 8 + 2 * q] = c[0]; rb[(warp * 16 + g) * 8 + 2 * q + 1] = c[1];
          rb[(warp * 16 + g + 8) * 8 + 2 * q] = c[2]; rb[(warp * 16 + g + 8) * 8 + 2 * q + 1] = c[3];
          c[0] = c[1] = c[2] = c[3] = 0.f;
          SYNC();
          if (tid < 128) {
            const int r = tid >> 3, tk = tid & 7, row = (bid + ti * NS) * 16 + r;
            if (tk < TT) {
              float s = 0.f;
#pragma unroll
              for (int w = 0; w < 8; ++w) s += rb[(w * 16 + r) * 8 + tk];
              a.Y[(u64)tk * HID + row] = f2bf(s);
            }
          }
        }
#endif
      }
    }
#ifdef DUAL_O
    if (nto == 2) project_tail<true>(a, bid, gen, ntl, smem, full, obar, xs, padded);
    else if (nto == 1) project_tail<false>(a, bid, gen, ntl, smem, full, obar, xs, padded);
#endif
    TS(7);
  } else if (warp < 8 && CORE_H0(bid) < NH) {
    // ======================= core CTA: heads h0 .. h0+HPC-1 (PAIR: half of head h0) =======================
    const int h0 = CORE_H0(bid);
#ifdef SPLIT_HEAD
    const int part_out = CORE_PART(bid);
    const bool tail = part_out != 0;
#endif
    float* s_fa = (float*)smem;                       // [TT][128]
    float* s_ga = s_fa + TC * 128;                    // [TT][128]
    float* hb = s_ga + TC * 128;                      // per-head blocks
#define HBLK (5 * TC * 128 + 2 * TC * 128 + TC * 128 + 128 + 2 * NRED + 8 + 4 * NRED * 1)
#define S_DEC(hh) (hb + (hh) * HBLK)
#define S_OG(hh)  (S_DEC(hh) + TC * 128)
#define S_K(hh)   (S_OG(hh) + TC * 128)
#define S_Q(hh)   (S_K(hh) + TC * 128)
#define S_O(hh)   (S_Q(hh) + TC * 128)
#define S_KQD(hh) (S_O(hh) + TC * 128)                /* [TT][128] k-part, then [TT][128] q-part at +TT*128 */
#define S_KR(hh)  (S_KQD(hh) + 2 * TC * 128)
#define S_DC5(hh) (S_KR(hh) + TC * 128)
#define S_AB(hh)  (S_DC5(hh) + 128)                   /* [2*NRED]: A at t*TC+s, B at NRED+t*TC+s */
#define S_BETA(hh) (S_AB(hh) + 2 * NRED)
#define S_RED(hh) (S_BETA(hh) + 8)                    /* [4][NRED] */
    u16* s_wfb = (u16*)(hb + HPC * HBLK);             // [HPC][128][WRS]
    u16* s_wgb = s_wfb + HPC * 128 * WRS;
    (void)s_wgb; (void)s_ga;
#ifdef LON
    u16* onb = a.On + (u64)(gen % 3) * 6 * DD;
    u16* onc = a.On + (u64)((gen + 1) % 3) * 6 * DD;
#else
    u16* onb = a.On;
#endif
#if GLM53_C1_TP == 4
    for (int i = tid; i < HPC * 128 * 16; i += 256) {
      const int r = i >> 4, cc = i & 15;
      *(uint4*)(s_wfb + r * WRS + cc * 8) = __ldg((const uint4*)(a.Wfb + ((u64)h0 * 128 + r) * 128) + cc);
#ifndef GOFF
      *(uint4*)(s_wgb + r * WRS + cc * 8) = __ldg((const uint4*)(a.Wgb + ((u64)h0 * 128 + r) * 128) + cc);
#endif
    }
#elif GLM53_C1_TP == 0
#ifdef ASYNC_F
    // One group per eight aligned 16-byte copies. Issue the gate
    // weights before waiting on state and tagged activation inputs.
#pragma unroll
    for (int group = 0; group < 1; ++group) {
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        const int i = tid + 256 * (8 * group + k);
        const int r = i >> 4, cc = i & 15;
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
            :: "r"(smem_u32(s_wfb + r * WRS + cc * 8)),
               "l"((u64)(a.Wfb + (h0 * 128 + r) * 128 + cc * 8)) : "memory");
      }
      asm volatile("cp.async.commit_group;" ::: "memory");
    }
#else
    for (int i = tid; i < HPC * 128 * 16; i += 256) {
      const int r = i >> 4, cc = i & 15;
      *(uint4*)(s_wfb + r * WRS + cc * 8) = __ldg((const uint4*)(a.Wfb + ((u64)h0 * 128 + r) * 128) + cc);
#ifndef GOFF
      *(uint4*)(s_wgb + r * WRS + cc * 8) = __ldg((const uint4*)(a.Wgb + ((u64)h0 * 128 + r) * 128) + cc);
#endif
    }
#endif
#else
#ifdef FB
    const u32 fbar = gate_bar(smem, 0);
    if (warp == 0) gate_issue<FB>(a.Wfb, s_wfb, h0, fbar, lane);
#else
    for (int i = tid; i < HPC * 128 * 16; i += 256) {
      const int r = i >> 4, cc = i & 15;
      *(uint4*)(s_wfb + r * WRS + cc * 8) = __ldg((const uint4*)(a.Wfb + ((u64)h0 * 128 + r) * 128) + cc);
#ifndef GOFF
      *(uint4*)(s_wgb + r * WRS + cc * 8) = __ldg((const uint4*)(a.Wgb + ((u64)h0 * 128 + r) * 128) + cc);
#endif
    }
#endif
#endif  // GLM53_C1_TP
    float dtr[HPC][2], Ah[HPC], nw[4];
#pragma unroll
    for (int hh = 0; hh < HPC; ++hh) {
      dtr[hh][0] = __ldg(a.dtb + (h0 + hh) * 128 + warp * 16 + g); dtr[hh][1] = __ldg(a.dtb + (h0 + hh) * 128 + warp * 16 + g + 8);
      Ah[hh] = __expf(__ldg(a.alog + h0 + hh));
    }
#pragma unroll
    for (int e = 0; e < 4; ++e) nw[e] = __ldg(a.normw + lane + 32 * e);
#ifdef SL2PF
    {
      // H90: L2 prefetch of this CTA's committed state rows before the dependency wait. The slot read here may be
      // stale (written by an earlier kernel of this step): a prefetch only moves lines into L2, so a wrong slot only
      // wastes it; the state itself is read after the wait as before.
      const int slot_pf = *(volatile const int*)a.slots;
      if (slot_pf >= 0) {
        const char* base = (const char*)(a.state + (u64)slot_pf * a.st_slot + (u64)h0 * DV * DK);
        for (int i = tid; i < HPC * DV * DK * 4 / 128; i += 256) asm volatile("prefetch.global.L2 [%0];" :: "l"(base + (u64)i * 128));
      }
    }
#endif
    TS(1);
    asm volatile("griddepcontrol.wait;" ::: "memory");
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    TS(2);
    const int slot = __ldcg(a.slots), srow = __ldcg(a.srows), rrow = __ldcg(a.rrows);
    const bool padded = slot < 0 || srow < 0 || rrow < 0;
#ifdef PAIR
    // ---------------- H90 pair: this CTA = rank cr of head h0 ----------------
    const int cr = (bid - NS) & 1;
    const int tk0 = cr * 3, ntk = cr == 0 ? (TT < 3 ? TT : 3) : TT - 3;   // this CTA's norm tokens
    const u32 peer = (u32)(cr ^ 1);
    if (padded) {
      for (int i = tid; i < ntk * 128; i += 256) {
        const int t = tk0 + i / 128, cc = i % 128;
        onb[(u64)t * DD + h0 * 128 + cc] = 0;
      }
#ifdef LON
      for (int i = tid; i < 3 * 128; i += 256) onc[(u64)(tk0 + i / 128) * DD + h0 * 128 + (i % 128)] = (u16)ON_SENT;
#endif
      SYNC();
#ifndef LON
      if (tid == 0) red_release_add(ctl + 32, 1);
#endif
    } else {
    const int cntA = cr == 0 ? NABH : NAB - NABH, cntB = NAB - cntA;   // own / partner AB entries
    if (tid == 0) {
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(smem_u32(s_mb)), "r"((u32)(cntB * 4)) : "memory");
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(smem_u32(s_mb + 1)), "r"((u32)(ntk * 64 * 4)) : "memory");
    }
    // thread = (V row jl of this CTA's 64, K-interleave half, accumulator comp: even (x,z) / odd (y,w) lanes of a float4)
    const int comp = tid & 1, half = (tid >> 1) & 1, jl = tid >> 2, j = cr * 64 + jl;
    float S[32];
    {
      const float4* sp = (const float4*)(a.state + (u64)slot * a.st_slot + ((u64)h0 * DV + j) * DK);
#pragma unroll
      for (int i = 0; i < 16; ++i) { const float4 v = __ldcg(sp + 2 * i + half); S[2 * i] = comp ? v.y : v.x; S[2 * i + 1] = comp ? v.w : v.z; }
    }
    TS(3);
    {
      const float* pp[3]; float4 r[3];
#pragma unroll
      for (int i = 0; i < 3; ++i) { const int idx = tid + 256 * i, ii = idx < TT * 128 ? idx : tid; pp[i] = P + (u64)(ROW_FA + (ii & 127)) * 8 + ((ii >> 7) >= 3 ? 4 : 0); }
      poll4<3>(r, pp, PTAG);
#pragma unroll
      for (int i = 0; i < 3; ++i) { const int idx = tid + 256 * i; if (idx < TT * 128) s_fa[idx] = comp3(r[i], (idx >> 7) % 3); }
    }
    SYNC();
    TS(4);
    {
      float cf[4] = {0.f, 0.f, 0.f, 0.f};
      const u32 fb = smem_u32(s_wfb + (warp * 16 + (lane & 15)) * WRS + (lane >> 4) * 8);
#pragma unroll
      for (int ks = 0; ks < 8; ++ks) {
        u32 a0, a1, a2, a3, x0 = 0u, x1 = 0u;
        if (g < TT) { const int e = ks * 16 + 2 * q; x0 = pack2(s_fa[g * 128 + e], s_fa[g * 128 + e + 1]); x1 = pack2(s_fa[g * 128 + e + 8], s_fa[g * 128 + e + 9]); }
        LDM4(a0, a1, a2, a3, fb + 32 * ks);
        MMA(cf, a0, a1, a2, a3, x0, x1);
      }
      float* gp = a.ringg + rrow * a.rg_row + h0 * a.rg_h;
#pragma unroll
      for (int r = 0; r < 4; ++r) {
        const int ch = warp * 16 + g + (r >> 1) * 8, t = 2 * q + (r & 1);
        if (t < TT) {
          const float gv = sigm(Ah[0] * (bfr(cf[r]) + dtr[0][r >> 1]));
          const float ld = a.lower_bound * gv;
          S_DEC(0)[t * 128 + ch] = __expf(ld);
          if (cr == 0) gp[t * a.rg_t + ch] = ld;
        }
      }
    }
    TS(5);
    TS(6);
    {
      const int cc = tid & 127, isk = tid >> 7;
      const int ch = (isk ? DD : 0) + h0 * 128 + cc;
      const float* pp[2] = {P + (u64)ch * 8, P + (u64)ch * 8 + 4}; float4 r[2];
      poll4<2>(r, pp, PTAG);
      float* dst = isk ? S_K(0) : S_Q(0);
      const float vv[6] = {r[0].x, r[0].y, r[0].z, r[1].x, r[1].y, r[1].z};
#pragma unroll
      for (int t = 0; t < TT; ++t) dst[t * 128 + cc] = vv[t];
    }
    SYNC();
    for (int task = warp; task < 2 * TT; task += 8) {
      const int tk = task;
      float* v = (tk < TT ? S_Q(0) : S_K(0)) + (tk % TT) * 128;
      float ss = 0.f;
#pragma unroll
      for (int e = 0; e < 4; ++e) { const float a_ = v[lane + 32 * e]; ss += a_ * a_; }
#pragma unroll
      for (int off = 16; off; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
      const float inv = rsqrt_fast(ss + 1e-6f) * (tk < TT ? 0.08838834764831845f : 1.f);
#pragma unroll
      for (int e = 0; e < 4; ++e) v[lane + 32 * e] *= inv;
    }
    SYNC();
    TS(7);
    {
      // chunked form: per channel e: Dc_t k_t, Dc_t q_t (permuted, part 0) and this CTA's AB entries (half sp each)
      const int e = tid & 127, sp = tid >> 7;
      float* kdp = S_KQD(0); float* qdp = S_KQD(0) + 6 * 128;
      float dd[TT], kk[TT], qq[TT], dc = 1.f;
#pragma unroll
      for (int t = 0; t < TT; ++t) { dd[t] = S_DEC(0)[t * 128 + e]; kk[t] = S_K(0)[t * 128 + e]; qq[t] = S_Q(0)[t * 128 + e]; }
#pragma unroll
      for (int t = 0; t < TT; ++t) { dc *= dd[t]; if (sp == 0) { kdp[PIDX(e, t)] = dc * kk[t]; qdp[PIDX(e, t)] = dc * qq[t]; } }
      float ab[NAB];
      int n = 0;
#pragma unroll
      for (int s0 = 0; s0 < TT; ++s0) {
        float r = 1.f;
#pragma unroll
        for (int t = s0; t < TT; ++t) {
          if (t > s0) r *= dd[t];
          const float ks = kk[s0] * r;
          if (t > s0) ab[n++] = ks * kk[t];
          ab[n++] = ks * qq[t];
        }
      }
      const int nq = (cntA + 1) / 2, lo = cr * NABH + sp * nq, hi = sp ? cr * NABH + cntA : lo + nq;
#pragma unroll
      for (int idx = 0; idx < NAB; ++idx) {
        if (idx >= lo && idx < hi) {
          float v = ab[idx];
#pragma unroll
          for (int off = 16; off; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
          if (lane == 0) S_RED(0)[(warp & 3) * 36 + idx] = v;
        }
      }
    }
    SYNC();
    TS(13);
    if (tid < cntA) {
      const int i = cr * NABH + tid;
      const float v = (S_RED(0)[i] + S_RED(0)[36 + i]) + (S_RED(0)[72 + i] + S_RED(0)[108 + i]);
      int n = 0, slot_ = 0;
      for (int s0 = 0; s0 < TT; ++s0)
        for (int t = s0; t < TT; ++t) {
          if (t > s0) { if (n == i) slot_ = t * 6 + s0; ++n; }
          if (n == i) slot_ = 36 + t * 6 + s0; ++n;
        }
      S_AB(0)[slot_] = v;
      st_async_f32(mapa_u32(smem_u32(S_AB(0) + slot_), peer), v, mapa_u32(smem_u32(s_mb), peer));
    }
    TS(14);
    // U_t, O_t: this thread's accumulator chain (comp) over its K half, then comp and half partners (same order)
    float U[TT], O[TT];
    {
#pragma unroll
      for (int t = 0; t < TT; ++t) { U[t] = 0.f; O[t] = 0.f; }
      const float* kdp = S_KQD(0); const float* qdp = S_KQD(0) + 6 * 128;
#pragma unroll
      for (int i = 0; i < 16; ++i) {
        const float s0 = S[2 * i], s1 = S[2 * i + 1];
        const float4* kp4 = (const float4*)(kdp + ((2 * i + half) * 2 + comp) * 12);
        const float4* qp4 = (const float4*)(qdp + ((2 * i + half) * 2 + comp) * 12);
#pragma unroll
        for (int tp = 0; tp < 3; ++tp) {
          if (2 * tp < TT) {
            const float4 kv = kp4[tp], qv = qp4[tp];
            ffma2(U[2 * tp], O[2 * tp], s0, s0, kv.x, qv.x); ffma2(U[2 * tp], O[2 * tp], s1, s1, kv.y, qv.y);
            if (2 * tp + 1 < TT) { ffma2(U[2 * tp + 1], O[2 * tp + 1], s0, s0, kv.z, qv.z); ffma2(U[2 * tp + 1], O[2 * tp + 1], s1, s1, kv.w, qv.w); }
          }
        }
      }
#pragma unroll
      for (int t = 0; t < TT; ++t) {
        const float u = U[t] + __shfl_xor_sync(0xffffffffu, U[t], 1), o = O[t] + __shfl_xor_sync(0xffffffffu, O[t], 1);
        U[t] = u + __shfl_xor_sync(0xffffffffu, u, 2); O[t] = o + __shfl_xor_sync(0xffffffffu, o, 2);
      }
    }
    TS(11);
    SYNC();
    wait_cl(smem_u32(s_mb));
    TS(8);
    {
      const int ch = 2 * DD + h0 * 128 + j;
      const float* pp[4] = {P + (u64)ch * 8, P + (u64)ch * 8 + 4, P + (u64)(ROW_BETA + h0) * 8, P + (u64)(ROW_BETA + h0) * 8 + 4};
      float4 r[4];
      poll4<4>(r, pp, PTAG);
      const float vv[6] = {r[0].x, r[0].y, r[0].z, r[1].x, r[1].y, r[1].z};
      const float bt[6] = {r[2].x, r[2].y, r[2].z, r[3].x, r[3].y, r[3].z};
      const float* ab = S_AB(0);
      float dl[TT];
      const u32 ro = mapa_u32(smem_u32(S_O(0) + j), peer), rbar = mapa_u32(smem_u32(s_mb + 1), peer);
#pragma unroll
      for (int t = 0; t < TT; ++t) {
        float ut = U[t];
#pragma unroll
        for (int s0 = 0; s0 < t; ++s0) ut += dl[s0] * ab[t * 6 + s0];
        dl[t] = (vv[t] - ut) * bt[t];
        float ot = O[t];
#pragma unroll
        for (int s0 = 0; s0 <= t; ++s0) ot += dl[s0] * ab[36 + t * 6 + s0];
        if ((tid & 3) == 0) {
          if ((t >= 3) == (cr == 1)) S_O(0)[t * 128 + j] = ot;
          else st_async_f32(ro + (u32)(t * 128 * 4), ot, rbar);
        }
      }
    }
#ifdef GOFF
    asm volatile("bar.sync 7, 320;" ::: "memory");
#else
    SYNC();
#endif
    wait_cl(smem_u32(s_mb + 1));
    TS(9);
    for (int task = warp; task < ntk; task += 8) {
      const int t = tk0 + task;
      float ss = 0.f;
#pragma unroll
      for (int e = 0; e < 4; ++e) { const float a_ = S_O(0)[t * 128 + lane + 32 * e]; ss += a_ * a_; }
#pragma unroll
      for (int off = 16; off; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
      const float inv = rsqrt_fast(ss * (1.f / 128.f) + a.eps);
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const int cc = lane + 32 * e;
        onb[(u64)t * DD + h0 * 128 + cc] = f2bf(S_O(0)[t * 128 + cc] * inv * nw[e] * S_OG(0)[t * 128 + cc]);
      }
    }
    TS(15);
#ifdef LON
    for (int i = tid; i < 3 * 128; i += 256) onc[(u64)(tk0 + i / 128) * DD + h0 * 128 + (i % 128)] = (u16)ON_SENT;
#else
    SYNC();
    if (tid == 0) red_release_add(ctl + 32, 1);
#endif
    TS(10);
    }
#else
    // ---------------- SPLIT_HEAD uses two independent CTAs per head, otherwise one CTA per HPC heads ----------------
    const int j = tid >> 1, half = tid & 1;
    if (padded) {
#if GLM53_C1_TP != 4
#if GLM53_C1_TP == 0
#ifdef ASYNC_F
      asm volatile("cp.async.wait_group 0;" ::: "memory");
#endif
#else
#ifdef FB
      wait_parity(fbar, 0u);
#endif
#endif  // GLM53_C1_TP
#endif  // GLM53_C1_TP
      for (int i = tid; i < TT * HPC * 128; i += 256) {
        const int t = i / (HPC * 128), cc = i % (HPC * 128);
#ifdef SPLIT_HEAD
        if (!tail)
#endif
        onb[(u64)t * DD + h0 * 128 + cc] = 0;
      }
#ifdef SPLIT_HEAD
      if (tid < 128) write128(SPLIT_DST(P,h0,tid,part_out), 0u, 0u, 0u, OTAG);
#endif
#ifdef LON
      for (int i = tid; i < 6 * HPC * 128; i += 256) onc[(u64)(i / (HPC * 128)) * DD + h0 * 128 + i % (HPC * 128)] = (u16)ON_SENT;
#endif
      SYNC();
#ifndef LON
#ifdef SPLIT_HEAD
      if (!tail)
#endif
      if (tid == 0) red_release_add(ctl + 32, HPC);
#endif
    } else {
#ifdef EARLY_QK
    // The stream CTA publishes two tagged packets per Q or K channel.
    // The early read is usable only after checking both generation tags.
    static_assert(TT == 6 && HPC == 1 && ((NH == 4 && GLM53_C1_TP == 16) ||
                                               (NH == 8 && GLM53_C1_TP == 8)));
    const int qk_row = ((tid & 128) ? DD : 0) + h0 * 128 + (tid & 127);
    const float* qk_src = P + (u64)qk_row * 8;
    float4 early0, early1;
#endif
    // committed state rows (V row j, K interleave half) in registers, read after the dependency wait
    float S[HPC][64];
#pragma unroll
    for (int hh = 0; hh < HPC; ++hh) {
      const float4* sp = (const float4*)(a.state + (u64)slot * a.st_slot + ((u64)(h0 + hh) * DV + j) * DK);
#pragma unroll
      for (int i = 0; i < 16; ++i) { float4 v = __ldcg(sp + 2 * i + half); S[hh][4*i] = v.x; S[hh][4*i+1] = v.y; S[hh][4*i+2] = v.z; S[hh][4*i+3] = v.w; }
#ifdef SEARLY
      // H90: pin the state loads here (no sinking to the U/O use); emits no instruction, so no wait
#pragma unroll
      for (int i = 0; i < 64; ++i) asm volatile("" :: "f"(S[hh][i]));
#endif
    }
    TS(3);
#ifdef COALESCED_GATE
    // Each tagged vector carries up to three BF16-rounded values. A lane
    // reads each vector once, then scatters it to the shared F rows.
    {
      const int ch = tid & 127, part = tid >> 7;
      const float4 v = ld_tag4(P + (u64)(ROW_FA + ch) * PRW + part * 4, PTAG);
#pragma unroll
      for (int k = 0; k < 3; ++k) {
        const int t = 3 * part + k;
#ifdef F16_GATE
        ((u16*)s_fa)[t * WRS + ch] = f2bf(comp3(v, k));
#else
        if (t < TT) s_fa[t * 128 + ch] = comp3(v, k);
#endif
      }
#if TT > 6
      if (tid < 128)
        s_fa[6 * 128 + ch] = ld_tag4(P + (u64)(ROW_FA + ch) * PRW + 8, PTAG).x;
#endif
    }
#elif defined(PB) && TT > 6
    {
      // H101 T=7: 7 x 128 f_a values over 256 threads (4 rounds), PQ = 3 float4s per row
      const float* pp[4]; float4 r[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int idx = tid + 256 * i, ii = idx < TT * 128 ? idx : tid;
        pp[i] = P + (u64)(ROW_FA + (ii & 127)) * PRW + ((ii >> 7) / 3) * 4;
      }
      poll4<4>(r, pp, PTAG);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int idx = tid + 256 * i;
        if (idx < TT * 128) s_fa[idx] = comp3(r[i], (idx >> 7) % 3);
      }
    }
#elif defined(PB)
    {
#ifdef GOFF
      const float* pp[3]; float4 r[3];
#else
      const float* pp[6]; float4 r[6];
#endif
#pragma unroll
      for (int i = 0; i < 3; ++i) {
        const int idx = tid + 256 * i, ii = idx < TT * 128 ? idx : tid, o4 = (ii >> 7) >= 3 ? 4 : 0;
        pp[i] = P + (u64)(ROW_FA + (ii & 127)) * 8 + o4;
#ifndef GOFF
        pp[3 + i] = P + (u64)(ROW_GA + (ii & 127)) * 8 + o4;
#endif
      }
#ifdef GOFF
      poll4<3>(r, pp, PTAG);
#else
      poll4<6>(r, pp, PTAG);
#endif
#pragma unroll
      for (int i = 0; i < 3; ++i) {
        const int idx = tid + 256 * i;
        if (idx < TT * 128) {
          s_fa[idx] = comp3(r[i], (idx >> 7) % 3);
#ifndef GOFF
          s_ga[idx] = comp3(r[3 + i], (idx >> 7) % 3);
#endif
        }
      }
    }
#else
    {
      float v[3], w[3];
#pragma unroll
      for (int i = 0; i < 3; ++i) { const int idx = tid + 256 * i; if (idx < TT * 128) { v[i] = LDP1(P + (u64)(ROW_FA + (idx & 127)) * 8, idx >> 7); w[i] = LDP1(P + (u64)(ROW_GA + (idx & 127)) * 8, idx >> 7); } }
#pragma unroll
      for (int i = 0; i < 3; ++i) { const int idx = tid + 256 * i; if (idx < TT * 128) { s_fa[idx] = v[i]; s_ga[idx] = w[i]; } }
    }
#endif
#if GLM53_C1_TP != 4
#if GLM53_C1_TP == 0
#ifdef ASYNC_F
    asm volatile("cp.async.wait_group 0;" ::: "memory");
#endif
#else
#ifdef FB
    wait_parity(fbar, 0u);
#endif
#endif  // GLM53_C1_TP
#endif  // GLM53_C1_TP
    SYNC();
    TS(4);
#ifdef EARLY_QK
    // Issue these loads with no spin before the independent forget gate MMA.
    early0 = ldr4(qk_src);
    early1 = ldr4(qk_src + 4);
#endif
    // forget gate on tensor cores: warp w -> channels 16w..16w+15 of each head, tokens as N
#pragma unroll
    for (int hh = 0; hh < HPC; ++hh) {
      float cf[4] = {0.f, 0.f, 0.f, 0.f};
      const u32 fb = smem_u32(s_wfb + (hh * 128 + warp * 16 + (lane & 15)) * WRS + (lane >> 4) * 8);
#pragma unroll
      for (int ks = 0; ks < 8; ++ks) {
        u32 a0, a1, a2, a3, x0 = 0u, x1 = 0u;
#ifdef F16_GATE
        if (g < TT) {
          const u32* ga = (const u32*)((const u16*)s_fa + g * WRS + ks * 16);
          x0 = ga[q]; x1 = ga[q + 4];
        }
#else
        if (g < TT) { const int e = ks * 16 + 2 * q; x0 = pack2(s_fa[g * 128 + e], s_fa[g * 128 + e + 1]); x1 = pack2(s_fa[g * 128 + e + 8], s_fa[g * 128 + e + 9]); }
#endif
        LDM4(a0, a1, a2, a3, fb + 32 * ks);
        MMA(cf, a0, a1, a2, a3, x0, x1);
      }
      float* gp = a.ringg + rrow * a.rg_row + (h0 + hh) * a.rg_h;
#pragma unroll
      for (int r = 0; r < 4; ++r) {
        const int ch = warp * 16 + g + (r >> 1) * 8, t = 2 * q + (r & 1);
        if (t < TT) {
          const float gv = sigm(Ah[hh] * (bfr(cf[r]) + dtr[hh][r >> 1]));
          const float ld = a.lower_bound * gv;
          S_DEC(hh)[t * 128 + ch] = __expf(ld);
#ifdef SPLIT_HEAD
          if (!tail)
#endif
          gp[t * a.rg_t + ch] = ld;
        }
      }
    }
#ifndef GOFF
    // output gate (tensor cores): sigmoid(BF16(g_a . g_b))
#pragma unroll
    for (int hh = 0; hh < HPC; ++hh) {
      float cg[4] = {0.f, 0.f, 0.f, 0.f};
      const u32 gb = smem_u32(s_wgb + (hh * 128 + warp * 16 + (lane & 15)) * WRS + (lane >> 4) * 8);
#pragma unroll
      for (int ks = 0; ks < 8; ++ks) {
        u32 a0, a1, a2, a3, y0 = 0u, y1 = 0u;
        if (g < TT) { const int e = ks * 16 + 2 * q; y0 = pack2(s_ga[g * 128 + e], s_ga[g * 128 + e + 1]); y1 = pack2(s_ga[g * 128 + e + 8], s_ga[g * 128 + e + 9]); }
        LDM4(a0, a1, a2, a3, gb + 32 * ks);
        MMA(cg, a0, a1, a2, a3, y0, y1);
      }
#pragma unroll
      for (int r = 0; r < 4; ++r) {
        const int ch = warp * 16 + g + (r >> 1) * 8, t = 2 * q + (r & 1);
        if (t < TT) S_OG(hh)[t * 128 + ch] = sigm(bfr(cg[r]));
      }
    }
#endif
    TS(5);
    TS(6);
#pragma unroll
    for (int hh = 0; hh < HPC; ++hh) {   // q (tid < 128) / k (tid >= 128) channel, post conv+SiLU from the stream epilogue
      const int cc = tid & 127, isk = tid >> 7;
      const int ch = (isk ? DD : 0) + (h0 + hh) * 128 + cc;
#if defined(PB) && TT > 6
      const float* pp[3] = {P + (u64)ch * PRW, P + (u64)ch * PRW + 4, P + (u64)ch * PRW + 8}; float4 r[3];
      poll4<3>(r, pp, PTAG);
      const float vv[TC] = {r[0].x, r[0].y, r[0].z, r[1].x, r[1].y, r[1].z, r[2].x, 0.f};
#elif defined(PB)
      const float* pp[2] = {P + (u64)ch * 8, P + (u64)ch * 8 + 4}; float4 r[2];
#ifdef EARLY_QK
      const u32 z = rt_zero();
      if (((tagw(early0, z) ^ PTAG) | (tagw(early1, z) ^ PTAG)) == 0) {
        r[0] = early0;
        r[1] = early1;
      } else {
        poll4<2>(r, pp, PTAG);
      }
#else
      poll4<2>(r, pp, PTAG);
#endif
      const float vv[6] = {r[0].x, r[0].y, r[0].z, r[1].x, r[1].y, r[1].z};
#else
      float4 v0, v1; LDP2(v0, v1, P + (u64)ch * 8);
      const float vv[6] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y};
#endif
      float* dst = isk ? S_K(hh) : S_Q(hh);
#pragma unroll
      for (int t = 0; t < TT; ++t) dst[t * 128 + cc] = vv[t];
    }
    SYNC();
#ifdef EARLY_QK
    // A warp handles the two independent reductions of one token.
    // Keep the channel order and XOR tree of each original norm.
    if (warp < TT) {
      float* qrow = S_Q(0) + warp * 128;
      float* krow = S_K(0) + warp * 128;
      float qs = 0.f, ks = 0.f, qv[4], kv[4];
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        qv[e] = qrow[lane + 32 * e];
        kv[e] = krow[lane + 32 * e];
        qs += qv[e] * qv[e];
        ks += kv[e] * kv[e];
      }
#pragma unroll
      for (int off = 16; off; off >>= 1) {
        qs += __shfl_xor_sync(0xffffffffu, qs, off);
        ks += __shfl_xor_sync(0xffffffffu, ks, off);
      }
      const float qi = rsqrt_fast(qs + 1e-6f) * 0.08838834764831845f;
      const float ki = rsqrt_fast(ks + 1e-6f);
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        qrow[lane + 32 * e] = qv[e] * qi;
        krow[lane + 32 * e] = kv[e] * ki;
      }
    }
#else
    for (int task = warp; task < 2 * TT * HPC; task += 8) {
      const int hh = task / (2 * TT), tk = task % (2 * TT);
      float* v = (tk < TT ? S_Q(hh) : S_K(hh)) + (tk % TT) * 128;
      float ss = 0.f;
#pragma unroll
      for (int e = 0; e < 4; ++e) { const float a_ = v[lane + 32 * e]; ss += a_ * a_; }
#pragma unroll
      for (int off = 16; off; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
      const float inv = rsqrt_fast(ss + 1e-6f) * (tk < TT ? 0.08838834764831845f : 1.f);
#pragma unroll
      for (int e = 0; e < 4; ++e) v[lane + 32 * e] *= inv;
    }
#endif
    SYNC();
    TS(7);
    // chunked form, before v: per channel Dc_t k_t, Dc_t q_t, k_s R_s(T-1), Dc_(T-1) and the A/B partials
    {
      const int e = tid & 127, part = tid >> 7;
#pragma unroll
      for (int hh = 0; hh < HPC; ++hh) {
        float dd[TT], kk[TT], qq[TT], dc = 1.f;
#pragma unroll
        for (int t = 0; t < TT; ++t) { dd[t] = S_DEC(hh)[t * 128 + e]; kk[t] = S_K(hh)[t * 128 + e]; qq[t] = S_Q(hh)[t * 128 + e]; }
#pragma unroll
        for (int t = 0; t < TT; ++t) { dc *= dd[t]; if (part == 0) { S_KQD(hh)[t * 128 + e] = dc * kk[t]; S_KQD(hh)[TT * 128 + t * 128 + e] = dc * qq[t]; } }
        float ab[NAB];
        int n = 0;
#pragma unroll
        for (int s0 = 0; s0 < TT; ++s0) {
          float r = 1.f;
#pragma unroll
          for (int t = s0; t < TT; ++t) {
            if (t > s0) r *= dd[t];
            const float ks = kk[s0] * r;
            if (t > s0) ab[n++] = ks * kk[t];
            ab[n++] = ks * qq[t];
          }
        }
#ifdef AB_FOLD4
#if GLM53_C1_TP == 8
        static_assert(TT == 6 && (NH == 8 || NH == 16) && NABH == 18);
#elif GLM53_C1_TP == 16
        static_assert(TT == 6 && (NH == 4 || NH == 8 || NH == 16) && NABH == 18);
#else
        static_assert(TT == 6 && NH == 16 && NABH == 18);
#endif  // GLM53_C1_TP
        constexpr int AB_FOLD = 4;
        _Pragma("unroll") for (int p = 0; p < 2; ++p) {
          if (p == part) {
#pragma unroll
            for (int i = 0; i < NABH; i += AB_FOLD) {
              const int idx = p * NABH + i;
              float v = ab[assign_col(idx)];
              v = combine_cols(v, ab[assign_col(idx + 1)], 16, lane);
              float v2 = 0.f;
              if (i + 3 < NABH)
                v2 = combine_cols(ab[assign_col(idx + 2)], ab[assign_col(idx + 3)], 16, lane);
              v = combine_cols(v, v2, 8, lane);
#pragma unroll
              for (int off = 16 / AB_FOLD; off; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
              constexpr int lsize = 32 / AB_FOLD;
              const int test = ((lane >> 4) | ((lane & 8) >> 2)) & (AB_FOLD - 1);
              if ((lane & (lsize - 1)) == 0 && i + test < NABH)
                S_RED(hh)[(warp & 3) * NRED + assign_col(idx + test)] = v;
            }
          }
        }
#elif defined(PB)
        // static register indexing (warp-uniform entry range per part): the same reductions, no local-memory array
#pragma unroll
        for (int idx = 0; idx < NAB; ++idx) {
          if ((idx >= NABH) == (part == 1)) {
            float v = ab[idx];
#pragma unroll
            for (int off = 16; off; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
            if (lane == 0) S_RED(hh)[(warp & 3) * NRED + idx] = v;
          }
        }
#else
#pragma unroll
        for (int i = 0; i < NABH; ++i) {
          const int idx = part ? NABH + i : i;
          if (idx < NAB) {
            float v = ab[idx];
#pragma unroll
            for (int off = 16; off; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
            if (lane == 0) S_RED(hh)[(warp & 3) * NRED + idx] = v;
          }
        }
#endif
      }
    }
    SYNC();
    TS(13);
    if (tid < NAB * HPC) {
      const int hh = tid / NAB, i = tid % NAB;
      const float v = (S_RED(hh)[i] + S_RED(hh)[NRED + i]) + (S_RED(hh)[2 * NRED + i] + S_RED(hh)[3 * NRED + i]);
#ifdef PACKED_AB
      S_AB(hh)[i] = v;
#else
      int n = 0, slot_ = 0;
      for (int s0 = 0; s0 < TT; ++s0)
        for (int t = s0; t < TT; ++t) {
          if (t > s0) { if (n == i) slot_ = t * TC + s0; ++n; }
          if (n == i) slot_ = NRED + t * TC + s0; ++n;
        }
      S_AB(hh)[slot_] = v;
#endif
    }
    TS(14);
    // U_t, O_t per V row (state rows in registers)
#ifdef SPLIT_HEAD
    // Leading CTA  U0 U1 U2 U3 O0 O1 O2 O3
    // Trailing CTA U0 U1 U2 U3 U4 U5 O4 O5
    // U is required for every earlier delta. O is token-local. Every FP32
    // FMA and both reductions retain the original per-result order.
    const float4* kd4 = (const float4*)S_KQD(0);
    const int panel = tail ? 4 : 6;
    const int right = tail ? 10 : 8;
    float acc[8][2] = {};
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      const int e4 = 2 * i + half;
#pragma unroll
      for (int t = 0; t < 8; ++t) {
        const int col = t < 4 ? t : (t < 6 ? panel + (t - 4) : right + (t - 6));
        const float4 kv = kd4[col * 32 + e4];
        ffma2(acc[t][0], acc[t][1], S[0][4*i], S[0][4*i+1], kv.x, kv.y);
        ffma2(acc[t][0], acc[t][1], S[0][4*i+2], S[0][4*i+3], kv.z, kv.w);
      }
    }
    float dot[8];
#pragma unroll
    for (int t = 0; t < 8; ++t) {
      const float z = acc[t][0] + acc[t][1];
      dot[t] = z + __shfl_xor_sync(0xffffffffu, z, 1);
    }
#else
    float U[HPC][TT], O[HPC][TT];
#pragma unroll
    for (int hh = 0; hh < HPC; ++hh) {
      const float4* kd4 = (const float4*)S_KQD(hh);
      const float4* qd4 = (const float4*)(S_KQD(hh) + TT * 128);
      float U2[TT][2], O2[TT][2];
#pragma unroll
      for (int t = 0; t < TT; ++t) { U2[t][0] = U2[t][1] = O2[t][0] = O2[t][1] = 0.f; }
      // Every thread processes all 16 groups of the recurrent state.
#pragma unroll
      for (int i = 0; i < 16; ++i) {
        const int e4 = 2 * i + half;
#pragma unroll
        for (int t = 0; t < TT; ++t) {
          const float4 kd = kd4[t * 32 + e4], qd = qd4[t * 32 + e4];
          ffma2(U2[t][0], U2[t][1], S[hh][4*i], S[hh][4*i+1], kd.x, kd.y); ffma2(U2[t][0], U2[t][1], S[hh][4*i+2], S[hh][4*i+3], kd.z, kd.w);
          ffma2(O2[t][0], O2[t][1], S[hh][4*i], S[hh][4*i+1], qd.x, qd.y); ffma2(O2[t][0], O2[t][1], S[hh][4*i+2], S[hh][4*i+3], qd.z, qd.w);
        }
      }
#pragma unroll
      for (int t = 0; t < TT; ++t) { U[hh][t] = U2[t][0] + U2[t][1]; O[hh][t] = O2[t][0] + O2[t][1]; }
#pragma unroll
      for (int t = 0; t < TT; ++t) { U[hh][t] += __shfl_xor_sync(0xffffffffu, U[hh][t], 1); O[hh][t] += __shfl_xor_sync(0xffffffffu, O[hh][t], 1); }
    }
#endif
    TS(11);
#if defined(PB) || defined(PACKED_AB)
#if GLM53_C1_TP == 8 || (GLM53_C1_TP == 16 && NH == 4 && defined(VBG))
#ifdef VBG
    // Join the gate warps here. This covers S_AB and their V/beta writes.
    asm volatile("bar.sync 7, 320;" ::: "memory");
#else
    SYNC();   // H90: S_AB is written by warps 0-1 above and read by every warp below
#endif
#else
    SYNC();   // H90: S_AB is written by warps 0-1 above and read by every warp below
#endif  // GLM53_C1_TP
#else
    __syncwarp();
#endif
    TS(8);
    float dl[HPC][TT];
#pragma unroll
    for (int hh = 0; hh < HPC; ++hh) {
      const int ch = 2 * DD + (h0 + hh) * 128 + j;
#if GLM53_C1_TP == 8 || (GLM53_C1_TP == 16 && NH == 4 && defined(VBG))
#ifdef VBG
      float vv[6], bt[6];
#pragma unroll
      for (int t = 0; t < 6; ++t) {
        vv[t] = S_KR(0)[128 * t + j];
        bt[t] = S_BETA(0)[t];
      }
#elif defined(PB) && TT > 6
      const float* pv = P + (u64)ch * PRW; const float* pb = P + (u64)(ROW_BETA + h0 + hh) * PRW;
      const float* pp[6] = {pv, pv + 4, pv + 8, pb, pb + 4, pb + 8};
      float4 r[6];
      poll4<6>(r, pp, PTAG);
      const float vv[TC] = {r[0].x, r[0].y, r[0].z, r[1].x, r[1].y, r[1].z, r[2].x, 0.f};
      const float bt[TC] = {r[3].x, r[3].y, r[3].z, r[4].x, r[4].y, r[4].z, r[5].x, 0.f};
#elif defined(PB)
      const float* pp[4] = {P + (u64)ch * 8, P + (u64)ch * 8 + 4, P + (u64)(ROW_BETA + h0 + hh) * 8, P + (u64)(ROW_BETA + h0 + hh) * 8 + 4};
      float4 r[4];
      poll4<4>(r, pp, PTAG);
      const float vv[6] = {r[0].x, r[0].y, r[0].z, r[1].x, r[1].y, r[1].z};
      const float bt[6] = {r[2].x, r[2].y, r[2].z, r[3].x, r[3].y, r[3].z};
#else
      float4 v0, v1; LDP2(v0, v1, P + (u64)ch * 8);
      const float vv[6] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y};
      float4 b0v, b1v; LDP2(b0v, b1v, P + (u64)(ROW_BETA + h0 + hh) * 8);
      const float bt[6] = {b0v.x, b0v.y, b0v.z, b0v.w, b1v.x, b1v.y};
#endif
#else
#if defined(PB) && TT > 6
      const float* pv = P + (u64)ch * PRW; const float* pb = P + (u64)(ROW_BETA + h0 + hh) * PRW;
      const float* pp[6] = {pv, pv + 4, pv + 8, pb, pb + 4, pb + 8};
      float4 r[6];
      poll4<6>(r, pp, PTAG);
      const float vv[TC] = {r[0].x, r[0].y, r[0].z, r[1].x, r[1].y, r[1].z, r[2].x, 0.f};
      const float bt[TC] = {r[3].x, r[3].y, r[3].z, r[4].x, r[4].y, r[4].z, r[5].x, 0.f};
#elif defined(PB)
      const float* pp[4] = {P + (u64)ch * 8, P + (u64)ch * 8 + 4, P + (u64)(ROW_BETA + h0 + hh) * 8, P + (u64)(ROW_BETA + h0 + hh) * 8 + 4};
      float4 r[4];
      poll4<4>(r, pp, PTAG);
      const float vv[6] = {r[0].x, r[0].y, r[0].z, r[1].x, r[1].y, r[1].z};
      const float bt[6] = {r[2].x, r[2].y, r[2].z, r[3].x, r[3].y, r[3].z};
#else
      float4 v0, v1; LDP2(v0, v1, P + (u64)ch * 8);
      const float vv[6] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y};
      float4 b0v, b1v; LDP2(b0v, b1v, P + (u64)(ROW_BETA + h0 + hh) * 8);
      const float bt[6] = {b0v.x, b0v.y, b0v.z, b0v.w, b1v.x, b1v.y};
#endif
#endif  // GLM53_C1_TP
      const float* ab = S_AB(hh);
#ifdef SPLIT_HEAD
#pragma unroll
      for (int t = 0; t < TT; ++t) {
        if (t < 4 || tail) {
          float ut = dot[t];
#pragma unroll
          for (int s0 = 0; s0 < t; ++s0) ut += dl[hh][s0] * ab[A_INDEX(t, s0)];
          dl[hh][t] = (vv[t] - ut) * bt[t];
        }
        if ((t >= 4) == tail) {
          float ot = dot[t < 4 ? t + 4 : t + 2];
#pragma unroll
          for (int s0 = 0; s0 <= t; ++s0) ot += dl[hh][s0] * ab[B_INDEX(t, s0)];
          if (half == 0) S_O(hh)[t * 128 + j] = ot;
        }
      }
#else
#pragma unroll
      for (int t = 0; t < TT; ++t) {
        float ut = U[hh][t];
#pragma unroll
        for (int s0 = 0; s0 < t; ++s0) ut += dl[hh][s0] * ab[A_INDEX(t, s0)];
        dl[hh][t] = (vv[t] - ut) * bt[t];
        float ot = O[hh][t];
#pragma unroll
        for (int s0 = 0; s0 <= t; ++s0) ot += dl[hh][s0] * ab[B_INDEX(t, s0)];
        if (half == 0) S_O(hh)[t * 128 + j] = ot;
      }
#endif
    }
#if GLM53_C1_TP == 8 || (GLM53_C1_TP == 16 && NH == 4 && defined(VBG))
#if defined(GOFF) && !defined(VBG)
    asm volatile("bar.sync 7, 320;" ::: "memory");
#else
    // Retire all reads of S_KR before reusing it for the tagged projection.
    SYNC();
#endif
#else
#ifdef GOFF
    asm volatile("bar.sync 7, 320;" ::: "memory");
#else
    SYNC();
#endif
#endif  // GLM53_C1_TP
    TS(9);
    // gated RMSNorm per (head, token); write On; release the head flags
    for (int task = warp; task < TT * HPC; task += 8) {
      const int hh = task / TT, t = task % TT;
#ifdef SPLIT_HEAD
      if ((t >= 4) != tail) continue;
#endif
      float ss = 0.f;
#pragma unroll
      for (int e = 0; e < 4; ++e) { const float a_ = S_O(hh)[t * 128 + lane + 32 * e]; ss += a_ * a_; }
#pragma unroll
      for (int off = 16; off; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
      const float inv = rsqrt_fast(ss * (1.f / 128.f) + a.eps);
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const int cc = lane + 32 * e;
        const u16 value = f2bf(S_O(hh)[t * 128 + cc] * inv * nw[e] * S_OG(hh)[t * 128 + cc]);
        onb[(u64)t * DD + (h0 + hh) * 128 + cc] = value;
#ifdef HEAD_OUT
        ((u16*)S_KR(hh))[t * 128 + cc] = value;
#endif
      }
    }
    TS(15);
#ifdef LON
    for (int i = tid; i < 6 * HPC * 128; i += 256) onc[(u64)(i / (HPC * 128)) * DD + h0 * 128 + i % (HPC * 128)] = (u16)ON_SENT;
#else
    SYNC();
#ifdef HEAD_OUT
    if (tid < 128) {
      const u16* u = (const u16*)S_KR(0) + tid;
#ifdef SPLIT_HEAD
      // Separate byte ranges per CTA, both generation-stamped and word aligned.
      if (tail) write128(SPLIT_DST(P,h0,tid,1), (u32)u[512] | ((u32)u[640] << 16), 0u, 0u, OTAG);
      else write128(SPLIT_DST(P,h0,tid,0), (u32)u[0] | ((u32)u[128] << 16),
                    (u32)u[256] | ((u32)u[384] << 16), 0u, OTAG);
#else
      write128(P + h0 * 128 * 8 + 4 * tid, (u32)u[0] | ((u32)u[128] << 16),
               (u32)u[256] | ((u32)u[384] << 16), (u32)u[512] | ((u32)u[640] << 16), OTAG);
#endif
    }
#endif
#ifdef SPLIT_HEAD
    if (!tail)
#endif
    if (tid == 0) red_release_add(ctl + 32, HPC);
#endif
    TS(10);
    }
#endif
  }
#ifdef GOFF
  else if (warp < 10 && bid >= NS && CORE_H0(bid) < NH) {
    // ======================= H90 GOFF: warps 8-9 of a core CTA compute the output gate off the critical path ====
    const int h0 = CORE_H0(bid), wl = warp - 8, tl = tid - 256;
    float* s_ga = (float*)smem + TC * 128;
    float* hb = s_ga + TC * 128;
    u16* s_wgb = (u16*)(hb + HPC * HBLK) + HPC * 128 * WRS;
#if GLM53_C1_TP == 4
    for (int i = tl; i < HPC * 128 * 16; i += 64) {
      const int r = i >> 4, cc = i & 15;
      *(uint4*)(s_wgb + r * WRS + cc * 8) = __ldg((const uint4*)(a.Wgb + ((u64)h0 * 128 + r) * 128) + cc);
    }
#elif GLM53_C1_TP == 0
#ifdef ASYNC_G
    // One group per eight aligned 16-byte copies. Issue the gate
    // weights before waiting on state and tagged activation inputs.
#pragma unroll
    for (int group = 0; group < 4; ++group) {
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        const int i = tl + 64 * (8 * group + k);
        const int r = i >> 4, cc = i & 15;
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
            :: "r"(smem_u32(s_wgb + r * WRS + cc * 8)),
               "l"((u64)(a.Wgb + (h0 * 128 + r) * 128 + cc * 8)) : "memory");
      }
      asm volatile("cp.async.commit_group;" ::: "memory");
    }
#else
    for (int i = tl; i < HPC * 128 * 16; i += 64) {
      const int r = i >> 4, cc = i & 15;
      *(uint4*)(s_wgb + r * WRS + cc * 8) = __ldg((const uint4*)(a.Wgb + ((u64)h0 * 128 + r) * 128) + cc);
    }
#endif
#else
#ifdef GB
    const u32 gbar = gate_bar(smem, 1);
    if (warp == 8) gate_issue<GB>(a.Wgb, s_wgb, h0, gbar, lane);
#else
    for (int i = tl; i < HPC * 128 * 16; i += 64) {
      const int r = i >> 4, cc = i & 15;
      *(uint4*)(s_wgb + r * WRS + cc * 8) = __ldg((const uint4*)(a.Wgb + ((u64)h0 * 128 + r) * 128) + cc);
    }
#endif
#endif  // GLM53_C1_TP
    asm volatile("griddepcontrol.wait;" ::: "memory");
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    const int slot = __ldcg(a.slots), srow = __ldcg(a.srows), rrow = __ldcg(a.rrows);
#if GLM53_C1_TP != 4
#if GLM53_C1_TP == 0
#ifdef ASYNC_G
    asm volatile("cp.async.wait_group 0;" ::: "memory");
#endif
#else
#ifdef GB
    if (slot < 0 || srow < 0 || rrow < 0) wait_parity(gbar, 0u);
#endif
#endif  // GLM53_C1_TP
#endif  // GLM53_C1_TP
    if (!(slot < 0 || srow < 0 || rrow < 0)) {
#ifdef COALESCED_GATE
      // Two output-gate warps collectively read all 128 channels. Each lane
      // polls every tagged vector of its two channels in parallel.
      const float* pp[2 * PQ]; float4 rows[2 * PQ];
#pragma unroll
      for (int i = 0; i < 2 * PQ; ++i) {
        pp[i] = P + (u64)(ROW_GA + tl + (i / PQ) * 64) * PRW + (i % PQ) * 4;
      }
      poll4<2 * PQ>(rows, pp, PTAG);
#pragma unroll
      for (int i = 0; i < 2 * PQ; ++i)
#pragma unroll
        for (int j = 0; j < 3; ++j) {
          const int t = (i % PQ) * 3 + j;
#ifdef F16_GATE
          ((u16*)s_ga)[t * WRS + tl + (i / PQ) * 64] = f2bf(comp3(rows[i], j));
#else
          if (t < TT) s_ga[t * 128 + tl + (i / PQ) * 64] = comp3(rows[i], j);
#endif
        }
#else
#pragma unroll
      for (int b2 = 0; b2 < (TT * 128 + 383) / 384; ++b2) {
        const float* pp[6]; float4 r[6];
#pragma unroll
        for (int i = 0; i < 6; ++i) { const int idx = tl + 64 * (6 * b2 + i), ii = idx < TT * 128 ? idx : tl; pp[i] = P + (u64)(ROW_GA + (ii & 127)) * PRW + ((ii >> 7) / 3) * 4; }
        poll4<6>(r, pp, PTAG);
#pragma unroll
        for (int i = 0; i < 6; ++i) { const int idx = tl + 64 * (6 * b2 + i); if (idx < TT * 128) s_ga[idx] = comp3(r[i], (idx >> 7) % 3); }
      }
#endif
#if GLM53_C1_TP >= 8
#ifdef GB
      wait_parity(gbar, 0u);
#endif
#endif  // GLM53_C1_TP
      asm volatile("bar.sync 8, 64;" ::: "memory");
#pragma unroll
      for (int hh = 0; hh < HPC; ++hh)
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const int wb = wl * 4 + k;
          float cg[4] = {0.f, 0.f, 0.f, 0.f};
          const u32 gb = smem_u32(s_wgb + (hh * 128 + wb * 16 + (lane & 15)) * WRS + (lane >> 4) * 8);
#pragma unroll
          for (int ks = 0; ks < 8; ++ks) {
            u32 a0, a1, a2, a3, y0 = 0u, y1 = 0u;
#ifdef F16_GATE
            if (g < TT) {
              const u32* ga = (const u32*)((const u16*)s_ga + g * WRS + ks * 16);
              y0 = ga[q]; y1 = ga[q + 4];
            }
#else
            if (g < TT) { const int e = ks * 16 + 2 * q; y0 = pack2(s_ga[g * 128 + e], s_ga[g * 128 + e + 1]); y1 = pack2(s_ga[g * 128 + e + 8], s_ga[g * 128 + e + 9]); }
#endif
            LDM4(a0, a1, a2, a3, gb + 32 * ks);
            MMA(cg, a0, a1, a2, a3, y0, y1);
          }
#pragma unroll
          for (int r = 0; r < 4; ++r) {
            const int ch = wb * 16 + g + (r >> 1) * 8, t = 2 * q + (r & 1);
            if (t < TT) S_OG(hh)[t * 128 + ch] = sigm(bfr(cg[r]));
          }
        }
#if GLM53_C1_TP == 8 || (GLM53_C1_TP == 16 && NH == 4 && defined(VBG))
#ifdef VBG
    // Warps 8 and 9 service both halves of V once, in parallel with the
    // state products. S_KR is dead until On publication and S_BETA is free.
    static_assert(HPC == 1 && TT == 6 && WRS == 136 && PQ == 2 && (NH == 8 || NH == 4));
    const float* vp = P + (u64)(2 * DD + h0 * 128 + tl) * PRW;
    const float* bp = P + (u64)(ROW_BETA + h0) * PRW;
    const float* vb[6] = {vp, vp + 4, vp + 64 * PRW, vp + 64 * PRW + 4, bp, bp + 4};
    float4 vbr[6];
    poll4<6>(vbr, vb, PTAG);
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
      for (int t = 0; t < 3; ++t)
        S_KR(0)[((i & 1) * 3 + t) * 128 + (i >> 1) * 64 + tl] = comp3(vbr[i], t);
    if (tl == 0) {
#pragma unroll
      for (int t = 0; t < 6; ++t) S_BETA(0)[t] = comp3(vbr[4 + t / 3], t % 3);
    }
#endif
#endif  // GLM53_C1_TP
      asm volatile("bar.arrive 7, 320;" ::: "memory");
    }
  }
#endif
  // completion: the last CTA resets the done counter and bumps the generation for the next launch
#if !(defined(EXITF) && !defined(PAIR) && !defined(NOTICKET))
  if (tid == 0) {
    __threadfence();
    const int prev = atomicAdd(ctl + 1, 1);
    if (prev == (int)gridDim.x - 1) { atomicExch(ctl + 1, 0); atomicExch(ctl + 3, 0); __threadfence(); st_release(ctl, gen + 1); }
  }
#endif
}
"""


def stream_smem(stages: int, tokens: int) -> int:
    return stages * 16 * (KC * 2 + 16) + 2 * 8 * 16 * 8 * 4 + tokens * (HID + 8) * 2 + 16 * stages + 8 * NKC + 16 + 16 * 8 * 4 + 64


def ncore_of(defs, heads: int = 16) -> int:
    if "PAIR" in defs or "SPLIT_HEAD" in defs:
        return 2 * heads
    if "C32" in defs:
        return 32
    if agentx.TP16_C1:
        return heads if heads in (4, 8) else 16
    else:
        return 8 if heads == 8 else 16


def core_smem(heads: int, ncore: int, tokens: int = 6) -> int:
    hpc = max(1, heads // ncore)
    tc = 8 if tokens > 6 else 6
    nred = tc * tc
    hblk = 5 * tc * 128 + 2 * tc * 128 + tc * 128 + 128 + 2 * nred + 8 + 4 * nred
    return (2 * tc * 128 + hpc * hblk) * 4 + 2 * hpc * 128 * 136 * 2 + 64


def flags_for_tokens(tokens: int, flags: tuple) -> tuple:
    """H101: the compile flags of a T-token build. T=7 always carries PB and GOFF; it refuses T7_REFUSED."""
    if int(tokens) != 6:
        if "SPLIT_HEAD" in flags:
            raise ValueError("SPLIT_HEAD is fixed to six tokens")
        flags = tuple(f for f in flags if f != "EARLY_QK")
        if agentx.TP4_C1:
            flags = tuple(f for f in flags if f not in _TP4_VERIFY6 and f not in _PACKET6_SYNC and f not in _O_TRANSPOSE)
        elif agentx.TP8_C1:
            flags = tuple(f for f in flags if not f.startswith("VBG="))
            flags = tuple(f for f in flags if f not in _TP4_VERIFY6 and f not in _PACKET6_SYNC and f not in _O_TRANSPOSE
                          and f not in _TMA_GATE and f not in _TMA_ROW)
        elif agentx.TP16_C1:
            flags = tuple(f for f in flags if f not in _TP4_VERIFY6 and f not in _PACKET6_SYNC and f not in _O_TRANSPOSE
                          and f not in _TMA_GATE and f not in _TMA_ROW)
        else:
            flags = tuple(f for f in flags if f not in _TP4_VERIFY6 and f not in _PACKET6)
    if int(tokens) <= 6:
        return tuple(flags)
    bad = [f for f in flags if f in T7_REFUSED]
    if bad:
        raise ValueError(f"persistent KDA T=7 does not support {bad}")
    return tuple(flags) + tuple(f for f in T7_FLAGS if f not in flags)


# Bit-exact build options selected by env, appended (in this order) to the measured per-head defaults.
ENV_BUILD_OPTIONS = (
    ("SGLANG_NVIDIA_MEGA_KDA_PERSIST_BATCHED_K_POLL", "PB"),
    ("SGLANG_NVIDIA_MEGA_KDA_PERSIST_GATE_OFF_CRITICAL_PATH", "GOFF"),
    ("SGLANG_NVIDIA_MEGA_KDA_PERSIST_ACQUIRE_EXIT_TICKET", "EXITF2"),
)


# The per-layer generation counter must use one protocol for every replay width.
# Only the 6-token kernel uses the specialized projection and recurrence schedule.
_TP4_VERIFY6 = ('PACKED_AB', 'PARALLEL_X', 'COALESCED_GATE', 'PARALLEL_EPI', 'DUAL_O_PRELOAD', 'AB_FOLD4')


if agentx.TP4_C1:
    _PACKET6_SYNC = ('F16_GATE', 'FAST_POLL', 'HEAD_OUT', 'BOTH_OUT', 'PAR_INIT', 'RELEASE_EARLY')

    _O_TRANSPOSE = ("O_TRANSPOSE", "O_TRANSPOSE_X4")
elif not agentx.C1:
    _PACKET6 = ('ASYNC_F', 'ASYNC_G', 'F16_GATE', 'FAST_POLL', 'HEAD_OUT', 'BOTH_OUT', 'PAR_INIT', 'RELEASE_EARLY')
else:
    _PACKET6_SYNC = ('F16_GATE', 'FAST_POLL', 'HEAD_OUT', 'BOTH_OUT', 'PAR_INIT', 'RELEASE_EARLY')

    _O_TRANSPOSE = ("O_TRANSPOSE", "O_TRANSPOSE_X4")
    _TMA_GATE = ("FB=16", "GB=16", "START=9")
    _TMA_ROW = ("FB=128", "GB=128")


# Preserve BF16 operands, FP32 recurrence and both reduction trees. V and
# beta are staged by gate warps without a cast. Only T=6 supports four heads.
_TP16_COMPACT = ("SKIP4", "VBG=1", "SMALL_GRID")


def _grid_size(sms: int, heads: int, flags: tuple) -> int:
    """The JIT ticket divisor must match the actual launch grid."""
    if "SMALL_GRID" not in flags:
        if "SPLIT_HEAD" in flags:
            raise ValueError("SPLIT_HEAD requires the compact launch")
        return sms
    if not (agentx.TP16_C1 and heads == 4 and sms >= 132 and "ONE_TICKET" in flags):
        raise ValueError("compact KDA requires TP16 with four heads and 132 resident CTAs")
    # 128 stream CTAs, two 16-row output tiles each, plus four or eight recurrent CTAs.
    grid = 136 if "SPLIT_HEAD" in flags else 132
    if sms < grid:
        raise ValueError(f"compact KDA requires {grid} resident CTAs")
    return grid


def default_defs(heads: int) -> tuple:
    """Measured best per TP (kbench10v11b/v14): TP4 LAMP 4 stages / 16 core CTAs; TP2 ASYNCEPI, 32 core CTAs, 5 stages.
    Plus the build options switched on by env: SGLANG_NVIDIA_MEGA_KDA_PERSIST_BATCHED_K_POLL=1 (PB),
    _GATE_OFF_CRITICAL_PATH=1 (GOFF), _ACQUIRE_EXIT_TICKET=1 (EXITF2)."""
    base = ("ASYNCEPI", "C32", "S5") if heads == 32 else ("S4",)
    defs = base + tuple(tok for env, tok in ENV_BUILD_OPTIONS if os.environ.get(env, "0").strip() not in ("", "0"))
    if agentx.MULTI_NODE_C1:
        if agentx.TP16_C1:
            if (heads == 4 and os.environ.get("SGLANG_NVIDIA_MEGA_KDA_PERSIST_FUSED_TP16") == "1"
                    and {"PB", "GOFF", "EXITF2"} <= set(defs)):
                defs += _TP4_VERIFY6 + ("ONE_TICKET",) + _PACKET6_SYNC + _O_TRANSPOSE
        # TP8 has one output chunk per tile and eight local head CTAs.
        if (heads == 8 and os.environ.get("SGLANG_NVIDIA_MEGA_KDA_PERSIST_FUSED_TP8") == "1"
                and {"PB", "GOFF", "EXITF2"} <= set(defs)):
            defs += _TP4_VERIFY6 + ("ONE_TICKET",) + _PACKET6_SYNC
            if os.environ.get("SGLANG_NVIDIA_MEGA_KDA_PERSIST_TP8_LDM") == "4":
                defs += _O_TRANSPOSE
    # Require all three explicit build options alongside the TP4 switch.
    if (heads == 16 and os.environ.get("SGLANG_NVIDIA_MEGA_KDA_PERSIST_FUSED_TP4") == "1"
            and {"PB", "GOFF", "EXITF2"} <= set(defs)):
        defs += _TP4_VERIFY6 + ("ONE_TICKET",)
        if not agentx.C1:
            if os.environ.get("SGLANG_NVIDIA_MEGA_KDA_PERSIST_PACKET6") == "1":
                defs += _PACKET6
        else:
            if os.environ.get("SGLANG_NVIDIA_MEGA_KDA_PERSIST_PACKET6_SYNC") == "1":
                defs += _PACKET6_SYNC
                transpose = os.environ.get("SGLANG_NVIDIA_MEGA_KDA_PERSIST_OUTPUT_LDM")
                if transpose in ("2", "4"):
                    defs += _O_TRANSPOSE[:1 if transpose == "2" else 2]
    if agentx.MULTI_NODE_C1:
        if agentx.TP8_C1:
            if heads == 8 and "HEAD_OUT" in defs and "ONE_TICKET" in defs:
                staging = os.environ.get("SGLANG_NVIDIA_MEGA_KDA_PERSIST_TMA_TP8")
                if staging == "1":
                    defs += _TMA_GATE
                elif staging == "2":
                    defs += _TMA_ROW
                if os.environ.get("SGLANG_NVIDIA_MEGA_KDA_PERSIST_TP8_VB") == "1":
                    defs += ("VBG=1",)
                    if (staging == "2" and "O_TRANSPOSE_X4" in defs and
                            os.environ.get("SGLANG_NVIDIA_MEGA_KDA_PERSIST_TP8_EARLY_QK") == "1"):
                        defs += ("EARLY_QK",)
        else:
            if heads == 4 and "HEAD_OUT" in defs and "ONE_TICKET" in defs:
                staging = os.environ.get("SGLANG_NVIDIA_MEGA_KDA_PERSIST_TMA_TP16")
                if staging == "1":
                    defs += _TMA_GATE
                    if os.environ.get("SGLANG_NVIDIA_MEGA_KDA_PERSIST_TP16_COMPACT") == "1":
                        defs += _TP16_COMPACT
                        if os.environ.get("SGLANG_NVIDIA_MEGA_KDA_PERSIST_EARLY_QK") == "1":
                            defs += ("EARLY_QK",)
                            if os.environ.get("SGLANG_NVIDIA_MEGA_KDA_PERSIST_TP16_SPLIT_HEAD") == "1":
                                defs += ("SPLIT_HEAD",)
                elif staging == "2":
                    defs += _TMA_ROW
    return defs


def _split_defs(defs) -> tuple[int, tuple]:
    stages, rest = 4, []
    for d in defs:
        if d.startswith("S") and d[1:].isdigit():
            stages = int(d[1:])
        else:
            rest.append(d)
    return stages, tuple(rest)


@functools.lru_cache(maxsize=None)
def kernel(device_index: int, heads: int, tokens: int, defs: tuple = ()):
    from sgl_nvidia_mega.common import jit

    stages, flags = _split_defs(defs)
    flags = flags_for_tokens(tokens, flags)
    if "C32" in flags and heads % 32 != 0:
        raise ValueError("C32 needs 32 local heads")
    check_h90_flags(heads, flags)
    smem = max(stream_smem(stages, tokens), core_smem(heads, ncore_of(flags, heads), tokens))
    if smem > 227 * 1024:
        raise ValueError(f"smem {smem}")
    major, minor = torch.cuda.get_device_capability(device_index)
    if agentx.TP4_C1:
        # Leave room for JIT cache hashes and process IDs on 255-byte filesystems.
        aliases = {"O_TRANSPOSE": "ot", "O_TRANSPOSE_X4": "ot4"}
        tag = "".join("_" + aliases.get(d, d.lower()) for d in flags)
    elif agentx.TP8_C1:
        # Leave room for JIT cache hashes and process IDs on 255-byte filesystems.
        aliases = {"O_TRANSPOSE": "ot", "O_TRANSPOSE_X4": "ot4", "MCAST8": "mc8", "VBG=1": "vb1", "PARALLEL_X": "px", "EARLY_QK": "eqk"}
        tag = "".join("_" + aliases.get(d, d.lower().replace("start=", "s").replace("=", "")) for d in flags)
    elif agentx.TP16_C1:
        # Leave room for JIT cache hashes and process IDs on 255-byte filesystems.
        aliases = {"O_TRANSPOSE": "ot", "O_TRANSPOSE_X4": "ot4", "MCAST16": "mc16"}
        tag = "".join("_" + aliases.get(d, d.lower().replace("start=", "s").replace("=", "")) for d in flags)
    else:
        tag = "".join("_" + d.lower() for d in flags)
    opts = (agentx.CUDA_FLAG, "-std=c++17", f"-DSTAGES={stages}", f"-DNH={heads}", f"-DTT={tokens}") + tuple(f"-D{d}" for d in flags)
    if "ONE_TICKET" in flags:
        sms = torch.cuda.get_device_properties(device_index).multi_processor_count
        grid = _grid_size(sms, heads, flags)
        opts += (f"-DNCTA={grid}u",)
        if "SMALL_GRID" in flags:
            # The full flag list is hashed by jit.compile_source.
            tag = "_compact_vbg_skip4" + ("_eqk" if "EARLY_QK" in flags else "")
            tag += "_split" if "SPLIT_HEAD" in flags else ""
            tag += "_mc16" if "MCAST16" in flags else ""
        tag += f"_cta{grid}"
    cubin = jit.compile_source(SOURCE, f"h33_kda_persist_h{heads}_t{tokens}_s{stages}{tag}", f"sm_{major}{minor}a", opts)
    result = jit.load(cubin, "kda_persist", (THREADS, 1, 1), smem)
    if "ONE_TICKET" in flags:
        if agentx.MULTI_NODE_C1:
            logger.info("NVIDIA megakernel: persistent KDA compiled for %d heads, T=%d, %s", heads, tokens, tag)
        else:
            logger.info("NVIDIA megakernel: TP4 KDA compiled for %d heads, T=%d, %s", heads, tokens, tag)
    return result


def check_h90_flags(heads: int, flags) -> None:
    """H90 options: PB (batched tagged polls, static AB indexing, S_AB barrier), GOFF (output gate on warps 8-9),
    LON (Lamport On, per-warp o_proj start), PAIR (2-CTA cluster per head; needs PB and GOFF). All bit-exact."""
    f = set(flags)
    if "SPLIT_HEAD" in f:
        required = set(_TP16_COMPACT) | {"ONE_TICKET", "HEAD_OUT", "EARLY_QK", "O_TRANSPOSE_X4", "PARALLEL_X"}
        if not (agentx.TP16_C1 and heads == 4 and required <= f):
            raise ValueError("SPLIT_HEAD requires four heads and the TP16 compact early-Q/K schedule")
    if agentx.TP8_C1:
        if "ONE_TICKET" in f and (
            "EXITF2" not in f or heads not in (8, 16) or f & {"PAIR", "LON", "NOTICKET", "DYNT"}
        ):
            raise ValueError("ONE_TICKET requires EXITF2, 8 or 16 local heads and one completion counter")
    elif agentx.TP16_C1:
        if "ONE_TICKET" in f and (
            "EXITF2" not in f or heads not in (4, 8, 16) or f & {"PAIR", "LON", "NOTICKET", "DYNT"}
        ):
            raise ValueError("ONE_TICKET requires EXITF2, 8 or 16 local heads and one completion counter")
    else:
        if "ONE_TICKET" in f and (
            "EXITF2" not in f or heads != 16 or f & {"PAIR", "LON", "NOTICKET", "DYNT"}
        ):
            raise ValueError("ONE_TICKET requires EXITF2, 16 local heads and one completion counter")
    if "PARALLEL_X" in f and f & {"DYNT", "ASYNCEPI"}:
        raise ValueError("PARALLEL_X requires the spare warp on the static stream path")
    if "COALESCED_GATE" in f and (not {"PB", "GOFF"} <= f or "PAIR" in f):
        raise ValueError("COALESCED_GATE requires PB and GOFF with single-CTA cores")
    if "LON" in f and f & {"ASYNCEPI", "DYNT"}:
        raise ValueError("LON does not support ASYNCEPI / DYNT")
    if "PAIR" in f:
        if not {"PB", "GOFF"} <= f:
            raise ValueError("PAIR needs PB and GOFF")
        if f & {"C32", "NOTICKET", "ASYNCEPI", "DYNT"} or heads not in (8, 16):
            raise ValueError("PAIR supports 8 or 16 local heads without C32 / NOTICKET / ASYNCEPI / DYNT")


@functools.lru_cache(maxsize=None)
def pair_grid(device_index: int, heads: int, tokens: int, defs: tuple) -> int:
    """PAIR: CTAs launched = 2 x the co-resident 2-CTA clusters (all CTAs must be resident: flags, no grid barrier)."""
    from sgl_nvidia_mega.common import jit

    sms = torch.cuda.get_device_properties(device_index).multi_processor_count
    k = kernel(device_index, heads, tokens, defs)
    cu = jit.driver()
    try:
        cfg = cu.CUlaunchConfig()
        cfg.gridDimX, cfg.gridDimY, cfg.gridDimZ = sms, 1, 1
        cfg.blockDimX, cfg.blockDimY, cfg.blockDimZ = k.block
        cfg.sharedMemBytes = k.shared_memory_bytes
        at = cu.CUlaunchAttribute()
        at.id = cu.CUlaunchAttributeID.CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION
        at.value.clusterDim.x, at.value.clusterDim.y, at.value.clusterDim.z = 2, 1, 1
        cfg.attrs = [at]
        cfg.numAttrs = 1
        (n,) = jit.check(cu.cuOccupancyMaxActiveClusters(k.function, cfg), "cuOccupancyMaxActiveClusters")
        n = int(n)
    except Exception as e:  # noqa: BLE001
        logger.warning("persistent KDA PAIR: max active clusters query failed (%r); assuming %d", e, sms // 2)
        n = sms // 2
    return 2 * min(n, sms // 2)


class _ArgStruct(ctypes.Structure):
    _fields_ = [
        ("W", ctypes.c_void_p), ("X", ctypes.c_void_p), ("Wfb", ctypes.c_void_p), ("Wgb", ctypes.c_void_p),
        ("convw", ctypes.c_void_p), ("cst", ctypes.c_void_p),
        ("cs_slot", ctypes.c_int64), ("cs_ch", ctypes.c_int64), ("cs_t", ctypes.c_int64),
        ("alog", ctypes.c_void_p), ("dtb", ctypes.c_void_p), ("normw", ctypes.c_void_p),
        ("state", ctypes.c_void_p), ("st_slot", ctypes.c_int64), ("Wo", ctypes.c_void_p),
        ("slots", ctypes.c_void_p), ("srows", ctypes.c_void_p), ("rrows", ctypes.c_void_p),
        ("cwin", ctypes.c_void_p), ("cw_row", ctypes.c_int64), ("cw_t", ctypes.c_int64), ("cw_ch", ctypes.c_int64), ("cw_i", ctypes.c_int64),
        ("rawv", ctypes.c_void_p), ("rv_row", ctypes.c_int64), ("rv_h", ctypes.c_int64), ("rv_t", ctypes.c_int64),
        ("rawk", ctypes.c_void_p), ("rk_row", ctypes.c_int64), ("rk_h", ctypes.c_int64), ("rk_t", ctypes.c_int64),
        ("ringg", ctypes.c_void_p), ("rg_row", ctypes.c_int64), ("rg_h", ctypes.c_int64), ("rg_t", ctypes.c_int64),
        ("ringb", ctypes.c_void_p), ("rb_row", ctypes.c_int64), ("rb_h", ctypes.c_int64), ("rb_t", ctypes.c_int64),
        ("lower_bound", ctypes.c_float), ("eps", ctypes.c_float),
        ("P", ctypes.c_void_p), ("On", ctypes.c_void_p), ("Y", ctypes.c_void_p), ("ctl", ctypes.c_void_p),
        ("NS", ctypes.c_int32), ("ts", ctypes.c_void_p),
    ]


if agentx.MULTI_NODE_C1:
    class _McastArg(_ArgStruct):
        _fields_ = [("dest", ctypes.c_void_p), ("slot_words", ctypes.c_uint64), ("steps", ctypes.c_void_p)]


def _ptr(t: torch.Tensor) -> int:
    return int(t.data_ptr())


class KdaPersistLayer:
    """Static operands and per-layer scratch of one KDA layer (one TP rank). Built eagerly (outside CUDA-graph
    capture): the scratch (Lamport P rows, generation counter) must persist across graph replays."""

    def __init__(
        self,
        *,
        qkvbfg_weight: torch.Tensor,   # [3*D + H + 256, 4096] bf16
        f_b_weight: torch.Tensor,      # [D, 128] bf16
        g_b_weight: torch.Tensor,      # [D, 128] bf16
        conv_weight: torch.Tensor,     # [3*D, 1, 4] or [3*D, 4] fp32
        a_log: torch.Tensor,           # H fp32
        dt_bias: torch.Tensor,         # [D] fp32
        norm_weight: torch.Tensor,     # [128]
        o_proj_weight: torch.Tensor,   # [4096, D] bf16
        lower_bound: float = -5.0,
        eps: float = 1e-5,
        defs: Optional[tuple] = None,
        profile: bool = False,
    ):
        self.heads = H = int(a_log.numel())
        D = self.dim = H * 128
        if agentx.TP16_C1:
            if H not in SUPPORTED_HEADS and H != 4:
                raise ValueError(f"persistent KDA supports local heads {SUPPORTED_HEADS}, got {H}")
        else:
            if H not in SUPPORTED_HEADS:
                raise ValueError(f"persistent KDA supports local heads {SUPPORTED_HEADS}, got {H}")
        dev = self.device = dt_bias.device
        self.W = qkvbfg_weight.detach()
        if self.W.shape != (3 * D + H + 256, HID) or self.W.dtype != torch.bfloat16 or not self.W.is_contiguous():
            raise ValueError(f"qkvbfg weight {self.W.dtype}{tuple(self.W.shape)} contiguous={self.W.is_contiguous()}")
        self.Wfb = f_b_weight.detach().contiguous()
        self.Wgb = g_b_weight.detach().contiguous()
        cw = conv_weight.detach()
        self.convw = (cw.squeeze(1) if cw.ndim == 3 else cw).float().contiguous()
        self.alog = a_log.detach().reshape(-1).float().contiguous()
        self.dtb = dt_bias.detach().reshape(-1).float().contiguous()
        self.normw = norm_weight.detach().float().contiguous()
        self.Wo = o_proj_weight.detach()
        if self.Wo.shape != (HID, D) or self.Wo.dtype != torch.bfloat16 or not self.Wo.is_contiguous():
            raise ValueError(f"o_proj weight {self.Wo.dtype}{tuple(self.Wo.shape)}")
        for t, shape in ((self.Wfb, (D, 128)), (self.Wgb, (D, 128)), (self.convw, (3 * D, 4))):
            if tuple(t.shape) != shape:
                raise ValueError(f"operand shape {tuple(t.shape)} != {shape}")
        self.lower_bound, self.eps = float(lower_bound), float(eps)
        self.defs = tuple(defs) if defs is not None else default_defs(H)
        if profile:
            self.defs = self.defs + ("PROF",)
        _, flags = _split_defs(self.defs)
        check_h90_flags(H, flags)
        self.pair = "PAIR" in flags
        self.lon = "LON" in flags
        self.sms = torch.cuda.get_device_properties(dev).multi_processor_count
        self.grid = _grid_size(self.sms, H, flags)
        if self.pair:
            self.grid = pair_grid(dev.index if dev.index is not None else torch.cuda.current_device(), H, 6, self.defs)
        self.ns = self.grid - ncore_of(flags, H)
        if agentx.TP16_C1:
            if H == 4 and (not 128 <= self.ns <= 256 or
                           # Allow the bitwise reference to retain its original full grid.
                           not (set(default_defs(4)) - set(_TP16_COMPACT) - {"EARLY_QK", "SPLIT_HEAD"}) | {"ONE_TICKET", "O_TRANSPOSE_X4"} <= set(self.defs)
                           or os.environ.get("SGLANG_NVIDIA_MEGA_KDA_PERSIST_FUSED_TP16") != "1"):
                raise ValueError("four-head KDA requires the opt-in fused M6 schedule and 128..256 stream CTAs")
        if agentx.TP8_C1:
            if self.ns * 2 < HID // 16:
                # TP8 has no three-tile tail. Fall back to the original
                # ticket and width handling before the layer is used.
                if H == 8 and "ONE_TICKET" in self.defs:
                    self.defs = tuple(f for f in self.defs if f not in
                                      _TP4_VERIFY6 + _PACKET6_SYNC + _O_TRANSPOSE + _TMA_GATE + _TMA_ROW + ("ONE_TICKET","VBG=1","EARLY_QK"))
                # A third output tile would overwrite a live ring slot.
                self.defs = tuple(f for f in self.defs if f not in ("DUAL_O", "DUAL_O_PRELOAD"))
        elif agentx.TP16_C1:
            if self.ns * 2 < HID // 16:
                # TP8 has no three-tile tail. Fall back to the original
                # ticket and width handling before the layer is used.
                if H == 8 and "ONE_TICKET" in self.defs:
                    self.defs = tuple(f for f in self.defs if f not in
                                      _TP4_VERIFY6 + _PACKET6_SYNC + _O_TRANSPOSE + _TMA_GATE + _TMA_ROW + ("ONE_TICKET",))
                # A third output tile would overwrite a live ring slot.
                self.defs = tuple(f for f in self.defs if f not in ("DUAL_O", "DUAL_O_PRELOAD"))
        else:
            if self.ns * 2 < HID // 16:
                # A third output tile would overwrite a live ring slot.
                self.defs = tuple(f for f in self.defs if f not in ("DUAL_O", "DUAL_O_PRELOAD"))
        if self.ns * 3 < HID // 16:
            raise ValueError("too few stream CTAs for the o_proj tiles")
        if agentx.MULTI_NODE_C1:
            # The real replay weights are row-major 128. The M6 bulk path
            # packs once for a 136-wide shared pitch. Other widths keep 128.
            self._wf6, self._wg6 = self.Wfb, self.Wgb
            if "FB=16" in self.defs:
                self._wf6 = torch.nn.functional.pad(self.Wfb, (0, 8))
            if "GB=16" in self.defs:
                self._wg6 = torch.nn.functional.pad(self.Wgb, (0, 8))
        nq = 3 * D + H + 256
        self.P = torch.zeros(nq, 12, device=dev, dtype=torch.float32)   # [o0 o1 o2 tag][o3 o4 o5 tag]([o6 . . tag] at T=7)
        self.ctl = torch.zeros(64, device=dev, dtype=torch.int32)
        if self.lon:
            # 3 generation buffers, all sentinel (0xFFFF) at start; the kernel clears buffer (gen+1)%3 as it goes
            self.On3 = torch.full((3, 6, D), -1, device=dev, dtype=torch.int16).view(torch.bfloat16)
        else:
            self._on = torch.zeros(8, D, device=dev, dtype=torch.bfloat16)
        self.Y = torch.zeros(8, HID, device=dev, dtype=torch.bfloat16)
        self.ts = torch.zeros(self.sms, 16, device=dev, dtype=torch.int64)
        self._built: set[int] = set()
        if agentx.MULTI_NODE_C1:
            if agentx.TP8_C1:
                self.mcast8_ready = False
            else:
                self.mcast16_ready = False

    def clone_with_defs(self, defs: tuple) -> "KdaPersistLayer":
        """The same layer's weights in another build (own scratch): H90's in-server bitwise check reference."""
        return KdaPersistLayer(qkvbfg_weight=self.W, f_b_weight=self.Wfb, g_b_weight=self.Wgb, conv_weight=self.convw,
                               a_log=self.alog, dt_bias=self.dtb, norm_weight=self.normw, o_proj_weight=self.Wo,
                               lower_bound=self.lower_bound, eps=self.eps, defs=defs)

    @property
    def On(self) -> torch.Tensor:
        """The last launch's normed core output [6, D] (LON: reads the generation counter, so it synchronizes)."""
        if not self.lon:
            return self._on
        return self.On3[(int(self.ctl[0]) - 1) % 3]

    def precompile(self, tokens: int) -> None:
        if agentx.TP16_C1:
            if self.heads == 4 and int(tokens) != 6:
                return
        if int(tokens) > 6:
            try:
                if self.pair:
                    raise ValueError("PAIR")
                kernel(self.device.index, self.heads, int(tokens), self.defs)
            except ValueError as e:
                logger.warning("persistent KDA: no T=%d build (%s); that width uses the separate path", int(tokens), e)
                return
            self._built.add(int(tokens))
            return
        kernel(self.device.index, self.heads, int(tokens), self.defs)
        self._built.add(int(tokens))

        if agentx.MULTI_NODE_C1:
            if agentx.TP8_C1:
                if (int(tokens) == 6 and self.heads == 8 and self.ns * 2 >= 256
                        and os.environ.get("SGLANG_NVIDIA_MEGA_KDA_PERSIST_MCAST8") == "1"
                        and {"HEAD_OUT", "DUAL_O_PRELOAD", "ONE_TICKET", "PARALLEL_X"} <= set(self.defs)):
                    kernel(self.device.index, self.heads, 6, self.defs + ("MCAST8",))
                    self.mcast8_ready = True
            else:
                if (int(tokens) == 6 and self.heads == 4 and 128 <= self.ns <= 256
                        and os.environ.get("SGLANG_NVIDIA_MEGA_KDA_PERSIST_MCAST16") == "1"
                        and {"HEAD_OUT", "DUAL_O_PRELOAD", "ONE_TICKET", "PARALLEL_X", "O_TRANSPOSE_X4"} <= set(self.defs)):
                    kernel(self.device.index, self.heads, 6, self.defs + ("MCAST16",))
                    self.mcast16_ready = True

    def ready(self, tokens: int) -> bool:
        return int(tokens) in self._built

    if agentx.TP8_C1:
        def run(
            self,
            x: torch.Tensor,
            *,
            conv_state: torch.Tensor,     # conv[0] of the layer cache (the served kernel's transpose(-1,-2) view is taken here)
            ssm_state: torch.Tensor,      # [S, H, 128, 128] fp32
            state_slots: torch.Tensor,    # [>=1] int32
            scratch_rows: torch.Tensor,   # [>=1] int32
            ring_rows: torch.Tensor,      # [>=1] int32
            conv_window: torch.Tensor,    # intermediate_conv_window[0] (transpose(-1,-2) view taken here)
            rings: tuple,                 # (rawv, rawk, g, beta)
            stream: Optional[int] = None,
            mcast8=None,
        ) -> torch.Tensor:
            from sgl_nvidia_mega.common import jit

            T = int(x.shape[0])
            if T not in SUPPORTED_TOKENS or x.shape[1] != HID or x.dtype != torch.bfloat16:
                raise ValueError(f"x {x.dtype}{tuple(x.shape)}")
            if not x.is_contiguous():
                x = x.contiguous()
            defs = self.defs
            if mcast8 is not None:
                if T != 6 or not self.mcast8_ready or stream is not None:
                    raise ValueError("MCAST8 requires precompiled TP8 verify and the current stream")
                defs = defs + ("MCAST8",)
            k = kernel(self.device.index, self.heads, T, defs)
            self._built.add(T)
            cs = conv_state.transpose(-1, -2)
            cwv = conv_window.transpose(-1, -2)
            rawv, rawk, rg, rb = rings
            st = ssm_state
            if st.stride(-1) != 1 or st.stride(-2) != DK or st.stride(-3) != DV * DK:
                raise ValueError(f"ssm state strides {st.stride()}")
            for r in (rawv, rawk, rg):
                if r.stride(-1) != 1:
                    raise ValueError("ring inner stride")
            if mcast8 is None:
                s = _ArgStruct()
            else:
                ext, ring_id, steps = mcast8
                s = _McastArg()
                layout = ext.arm_kda_mcast8(ring_id, self.Y, steps)
                s.dest, s.slot_words, s.steps = layout[0], layout[1], _ptr(steps)
            s.W, s.X, s.Wfb, s.Wgb = _ptr(self.W), _ptr(x), _ptr(self._wf6 if T == 6 else self.Wfb), _ptr(self._wg6 if T == 6 else self.Wgb)
            s.convw, s.cst = _ptr(self.convw), _ptr(cs)
            s.cs_slot, s.cs_ch, s.cs_t = cs.stride(0), cs.stride(1), cs.stride(2)
            s.alog, s.dtb, s.normw = _ptr(self.alog), _ptr(self.dtb), _ptr(self.normw)
            s.state, s.st_slot, s.Wo = _ptr(st), st.stride(0), _ptr(self.Wo)
            s.slots, s.srows, s.rrows = _ptr(state_slots), _ptr(scratch_rows), _ptr(ring_rows)
            s.cwin, s.cw_row, s.cw_t, s.cw_ch, s.cw_i = _ptr(cwv), cwv.stride(0), cwv.stride(1), cwv.stride(2), cwv.stride(3)
            s.rawv, s.rv_row, s.rv_h, s.rv_t = _ptr(rawv), rawv.stride(0), rawv.stride(1), rawv.stride(2)
            s.rawk, s.rk_row, s.rk_h, s.rk_t = _ptr(rawk), rawk.stride(0), rawk.stride(1), rawk.stride(2)
            s.ringg, s.rg_row, s.rg_h, s.rg_t = _ptr(rg), rg.stride(0), rg.stride(1), rg.stride(2)
            s.ringb, s.rb_row, s.rb_h, s.rb_t = _ptr(rb), rb.stride(0), rb.stride(1), rb.stride(2)
            s.lower_bound, s.eps = self.lower_bound, self.eps
            s.P, s.On, s.Y, s.ctl = _ptr(self.P), _ptr(self.On3 if self.lon else self._on), _ptr(self.Y), _ptr(self.ctl)
            s.NS, s.ts = self.ns, _ptr(self.ts)
            if stream is None:
                stream = torch.cuda.current_stream().cuda_stream
            # PAIR: the grid is sized on the T=6 build; T=5 needs less shared memory, so at least as many clusters fit
            jit.launch(k, (self.grid, 1, 1), [s], stream, cluster=(2, 1, 1) if self.pair else None)
            return self.Y[:T]
    elif agentx.TP16_C1:
        def run(
            self,
            x: torch.Tensor,
            *,
            conv_state: torch.Tensor,     # conv[0] of the layer cache (the served kernel's transpose(-1,-2) view is taken here)
            ssm_state: torch.Tensor,      # [S, H, 128, 128] fp32
            state_slots: torch.Tensor,    # [>=1] int32
            scratch_rows: torch.Tensor,   # [>=1] int32
            ring_rows: torch.Tensor,      # [>=1] int32
            conv_window: torch.Tensor,    # intermediate_conv_window[0] (transpose(-1,-2) view taken here)
            rings: tuple,                 # (rawv, rawk, g, beta)
            stream: Optional[int] = None,
            mcast16=None,
        ) -> torch.Tensor:
            from sgl_nvidia_mega.common import jit

            T = int(x.shape[0])
            if self.heads == 4 and T != 6:
                raise ValueError("four-head persistent KDA requires exactly six verify rows")
            if T not in SUPPORTED_TOKENS or x.shape[1] != HID or x.dtype != torch.bfloat16:
                raise ValueError(f"x {x.dtype}{tuple(x.shape)}")
            if not x.is_contiguous():
                x = x.contiguous()
            defs = self.defs
            if mcast16 is not None:
                if T != 6 or not self.mcast16_ready or stream is not None:
                    raise ValueError("MCAST16 requires precompiled TP16 verify and the current stream")
                defs = defs + ("MCAST16",)
            k = kernel(self.device.index, self.heads, T, defs)
            self._built.add(T)
            cs = conv_state.transpose(-1, -2)
            cwv = conv_window.transpose(-1, -2)
            rawv, rawk, rg, rb = rings
            st = ssm_state
            if st.stride(-1) != 1 or st.stride(-2) != DK or st.stride(-3) != DV * DK:
                raise ValueError(f"ssm state strides {st.stride()}")
            for r in (rawv, rawk, rg):
                if r.stride(-1) != 1:
                    raise ValueError("ring inner stride")
            if mcast16 is None:
                s = _ArgStruct()
            else:
                ext, ring_id, steps = mcast16
                s = _McastArg()
                layout = ext.arm_kda_mcast16(ring_id, self.Y, steps)
                s.dest, s.slot_words, s.steps = layout[0], layout[1], _ptr(steps)
            s.W, s.X, s.Wfb, s.Wgb = _ptr(self.W), _ptr(x), _ptr(self._wf6 if T == 6 else self.Wfb), _ptr(self._wg6 if T == 6 else self.Wgb)
            s.convw, s.cst = _ptr(self.convw), _ptr(cs)
            s.cs_slot, s.cs_ch, s.cs_t = cs.stride(0), cs.stride(1), cs.stride(2)
            s.alog, s.dtb, s.normw = _ptr(self.alog), _ptr(self.dtb), _ptr(self.normw)
            s.state, s.st_slot, s.Wo = _ptr(st), st.stride(0), _ptr(self.Wo)
            s.slots, s.srows, s.rrows = _ptr(state_slots), _ptr(scratch_rows), _ptr(ring_rows)
            s.cwin, s.cw_row, s.cw_t, s.cw_ch, s.cw_i = _ptr(cwv), cwv.stride(0), cwv.stride(1), cwv.stride(2), cwv.stride(3)
            s.rawv, s.rv_row, s.rv_h, s.rv_t = _ptr(rawv), rawv.stride(0), rawv.stride(1), rawv.stride(2)
            s.rawk, s.rk_row, s.rk_h, s.rk_t = _ptr(rawk), rawk.stride(0), rawk.stride(1), rawk.stride(2)
            s.ringg, s.rg_row, s.rg_h, s.rg_t = _ptr(rg), rg.stride(0), rg.stride(1), rg.stride(2)
            s.ringb, s.rb_row, s.rb_h, s.rb_t = _ptr(rb), rb.stride(0), rb.stride(1), rb.stride(2)
            s.lower_bound, s.eps = self.lower_bound, self.eps
            s.P, s.On, s.Y, s.ctl = _ptr(self.P), _ptr(self.On3 if self.lon else self._on), _ptr(self.Y), _ptr(self.ctl)
            s.NS, s.ts = self.ns, _ptr(self.ts)
            if stream is None:
                stream = torch.cuda.current_stream().cuda_stream
            # PAIR: the grid is sized on the T=6 build; T=5 needs less shared memory, so at least as many clusters fit
            jit.launch(k, (self.grid, 1, 1), [s], stream, cluster=(2, 1, 1) if self.pair else None)
            return self.Y[:T]
    else:
        def run(
            self,
            x: torch.Tensor,
            *,
            conv_state: torch.Tensor,     # conv[0] of the layer cache (the served kernel's transpose(-1,-2) view is taken here)
            ssm_state: torch.Tensor,      # [S, H, 128, 128] fp32
            state_slots: torch.Tensor,    # [>=1] int32
            scratch_rows: torch.Tensor,   # [>=1] int32
            ring_rows: torch.Tensor,      # [>=1] int32
            conv_window: torch.Tensor,    # intermediate_conv_window[0] (transpose(-1,-2) view taken here)
            rings: tuple,                 # (rawv, rawk, g, beta)
            stream: Optional[int] = None,
        ) -> torch.Tensor:
            from sgl_nvidia_mega.common import jit

            T = int(x.shape[0])
            if T not in SUPPORTED_TOKENS or x.shape[1] != HID or x.dtype != torch.bfloat16:
                raise ValueError(f"x {x.dtype}{tuple(x.shape)}")
            if not x.is_contiguous():
                x = x.contiguous()
            k = kernel(self.device.index, self.heads, T, self.defs)
            self._built.add(T)
            cs = conv_state.transpose(-1, -2)
            cwv = conv_window.transpose(-1, -2)
            rawv, rawk, rg, rb = rings
            st = ssm_state
            if st.stride(-1) != 1 or st.stride(-2) != DK or st.stride(-3) != DV * DK:
                raise ValueError(f"ssm state strides {st.stride()}")
            for r in (rawv, rawk, rg):
                if r.stride(-1) != 1:
                    raise ValueError("ring inner stride")
            s = _ArgStruct()
            s.W, s.X, s.Wfb, s.Wgb = _ptr(self.W), _ptr(x), _ptr(self.Wfb), _ptr(self.Wgb)
            s.convw, s.cst = _ptr(self.convw), _ptr(cs)
            s.cs_slot, s.cs_ch, s.cs_t = cs.stride(0), cs.stride(1), cs.stride(2)
            s.alog, s.dtb, s.normw = _ptr(self.alog), _ptr(self.dtb), _ptr(self.normw)
            s.state, s.st_slot, s.Wo = _ptr(st), st.stride(0), _ptr(self.Wo)
            s.slots, s.srows, s.rrows = _ptr(state_slots), _ptr(scratch_rows), _ptr(ring_rows)
            s.cwin, s.cw_row, s.cw_t, s.cw_ch, s.cw_i = _ptr(cwv), cwv.stride(0), cwv.stride(1), cwv.stride(2), cwv.stride(3)
            s.rawv, s.rv_row, s.rv_h, s.rv_t = _ptr(rawv), rawv.stride(0), rawv.stride(1), rawv.stride(2)
            s.rawk, s.rk_row, s.rk_h, s.rk_t = _ptr(rawk), rawk.stride(0), rawk.stride(1), rawk.stride(2)
            s.ringg, s.rg_row, s.rg_h, s.rg_t = _ptr(rg), rg.stride(0), rg.stride(1), rg.stride(2)
            s.ringb, s.rb_row, s.rb_h, s.rb_t = _ptr(rb), rb.stride(0), rb.stride(1), rb.stride(2)
            s.lower_bound, s.eps = self.lower_bound, self.eps
            s.P, s.On, s.Y, s.ctl = _ptr(self.P), _ptr(self.On3 if self.lon else self._on), _ptr(self.Y), _ptr(self.ctl)
            s.NS, s.ts = self.ns, _ptr(self.ts)
            if stream is None:
                stream = torch.cuda.current_stream().cuda_stream
            # PAIR: the grid is sized on the T=6 build; T=5 needs less shared memory, so at least as many clusters fit
            jit.launch(k, (self.grid, 1, 1), [s], stream, cluster=(2, 1, 1) if self.pair else None)
            return self.Y[:T]


def persist_level() -> int:
    try:
        return int(os.environ.get(KDA_PERSIST_ENV, "0").strip() or 0)
    except ValueError:
        return 0


def build_for_layer(linear_attn_module, router) -> Optional[KdaPersistLayer]:
    """KdaPersistLayer bound to a Glm5NextLinearAttention's weights (fused qkvbfg path), or None."""
    m = linear_attn_module
    fused = getattr(m, "fused_qkvbfg_a_proj", None)
    if not getattr(m, "do_fuse_qkvbfg", False) or fused is None:
        return None
    o_w = getattr(m.o_proj, "weight", None)
    if o_w is None or o_w.dtype != torch.bfloat16:
        return None
    try:
        return KdaPersistLayer(
            qkvbfg_weight=fused.weight,
            f_b_weight=router.f_b_weight,
            g_b_weight=router.g_b_weight,
            conv_weight=m.qkv_conv1d.weight,
            a_log=m.A_log,
            dt_bias=m.dt_bias,
            norm_weight=router.onorm_weight_fp32,
            o_proj_weight=o_w,
            lower_bound=router.lower_bound,
            eps=router.eps,
        )
    except ValueError as e:
        logger.warning("persistent KDA not built for layer %s: %s", getattr(m, "layer_idx", "?"), e)
        return None


def served_draft_tokens() -> tuple:
    """The verify widths to build before capture: the server's draft-token count when known, else 5 and 6."""
    try:
        from sglang.srt.runtime_context import get_spec

        n = int(getattr(get_spec(), "speculative_num_draft_tokens", 0) or 0)
        if n in SUPPORTED_TOKENS:
            return (n,)
    except Exception:  # noqa: BLE001
        pass
    return SUPPORTED_TOKENS
