# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""SM103 GLM-5.3-Flash top-8 routing and linear NVFP4 quantization in one PDL grid.

Targets byte parity with MoeRouteTop8_Flash and FlashInfer CuTe DSL's BF16
fast-math quantization. Input activations must be finite, as with the standard
SM103 engine. FP32 routing preserves the reference NaN and tie policy.
"""

from __future__ import annotations

import os

import cuda.bindings.driver as cuda
import cutlass
import torch
from cutlass import Float32, Int32, Int64, Uint32, cute
from cutlass.cute.runtime import make_fake_stream

from . import ptx_helpers as P
from .constants import HIDDEN, MAX_ROWS, NUM_EXPERTS, TOP_K
from .routing import PER_LANE

_BLOCKS_PER_ROW = HIDDEN // 16
_QUANT_WARPS = _BLOCKS_PER_ROW // 32


@P.ptx_op()
def _store_scale(ptr, value):
    return "st.global.u8 [$0], $1;", "l,r", (ptr, value)


@P.ptx_arith(Uint32)
def _max_abs_bf16x2(a, b):
    return (
        (
            "{ .reg .b32 x,y; and.b32 x, $1, 0x7fff7fff; and.b32 y, $2, 0x7fff7fff; "
            "max.bf16x2 $0, x, y; }"
        ),
        "=r,r,r",
        (a, b),
    )


@cute.jit
def _quantize_block(x, scale_ptr, fp4, sf, idx):
    """One lane per block of 16 BF16 values, linear FP4 and E4M3 outputs."""
    gs = P.ld_cg_f32(scale_ptr)
    addr = x + Int64(idx) * 32
    v = (*P.ld_cg_v4_u32(addr), *P.ld_cg_v4_u32(addr + 16))
    a = _max_abs_bf16x2(_max_abs_bf16x2(v[0], v[1]), _max_abs_bf16x2(v[2], v[3]))
    b = _max_abs_bf16x2(_max_abs_bf16x2(v[4], v[5]), _max_abs_bf16x2(v[6], v[7]))
    lo, hi = P.bf16x2_unpack(_max_abs_bf16x2(a, b))
    osc, scale = P.nvfp4_block_scale(P.max_f32(lo, hi), gs)
    _store_scale(sf + Int64(idx), scale)
    q = []
    for j in cutlass.range_constexpr(8):
        x0, x1 = P.bf16x2_unpack(v[j])
        q.append(P.mul_f32(x0, osc))
        q.append(P.mul_f32(x1, osc))
    P.st_global_v2_u32(fp4 + Int64(idx) * 8, P.e2m1x8(*q[:8]), P.e2m1x8(*q[8:]))


@P.ptx_arith(Uint32)
def _if_equal(a, b, yes, no):
    return (
        "{ .reg .pred p; setp.eq.u32 p, $1, $2; selp.b32 $0, $3, $4, p; }",
        "=r,r,r,r,r",
        (a, b, yes, no),
    )


@cute.jit
def _route_row(logits, bias, scale, ids, weights, row, lane):
    scores = []
    keys = []
    for j in cutlass.range_constexpr(PER_LANE):
        expert = lane + 32 * j
        v = P.ld_cg_f32(logits + Int64(row * NUM_EXPERTS + expert) * 4)
        b = P.ld_nc_f32(bias + Int64(expert) * 4)
        s = P.routing_sigmoid(v)
        scores.append(s)
        keys.append(P.routing_key(s, b))

    # Every key including -inf is positive after routing_key. Zero therefore
    # eliminates a winner without perturbing the remaining FP32 comparisons.
    chosen = Uint32(0)
    for rnd in cutlass.range_constexpr(TOP_K):
        best = keys[0]
        for j in cutlass.range_constexpr(1, PER_LANE):
            best = cutlass.max(best, keys[j])
        top = cute.arch.warp_redux_sync(best, "max")
        # Among exact ties, first minimize the stripe, then the lane.
        candidate = Uint32(NUM_EXPERTS)
        for j in cutlass.range_constexpr(PER_LANE - 1, -1, -1):
            candidate = _if_equal(keys[j], best, Uint32(lane + 32 * j), candidate)
        candidate = _if_equal(best, top, candidate, Uint32(NUM_EXPERTS))
        winner = cute.arch.warp_redux_sync(candidate, "min")
        chosen = _if_equal(lane, rnd, winner, chosen)
        for j in cutlass.range_constexpr(PER_LANE):
            keys[j] = _if_equal(lane + 32 * j, winner, Uint32(0), keys[j])

    # Match top8_rows_288's butterfly addition and BF16 rounding exactly.
    mine = Float32(0.0)
    for j in cutlass.range_constexpr(PER_LANE):
        value = cute.arch.shuffle_sync(scores[j], Int32(chosen) & 31)
        if ((Int32(chosen) >> 5) == j) & (lane < TOP_K):
            mine = value
    total = mine
    for offset in (16, 8, 4, 2, 1):
        total = P.routing_add(total, cute.arch.shuffle_sync_bfly(total, offset))
    if lane < TOP_K:
        off = Int64(row * TOP_K + lane) * 4
        P.st_global_b32(ids + off, chosen)
        P.st_global_b32f(weights + off, P.routing_weight(scale, mine, total))


class _QuantRouteKernel:
    @cute.jit
    def __call__(
        self,
        x: Int64,
        gs: Int64,
        logits: Int64,
        bias: Int64,
        scale: Float32,
        fp4: Int64,
        sf: Int64,
        ids: Int64,
        weights: Int64,
        rows: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(x, gs, logits, bias, scale, fp4, sf, ids, weights, rows).launch(
            grid=[rows * 9, 1, 1],
            block=[32, 1, 1],
            max_number_threads=[32, 1, 1],
            stream=stream,
            use_pdl=True,
        )

    @cute.kernel
    def kernel(
        self,
        x: Int64,
        gs: Int64,
        logits: Int64,
        bias: Int64,
        scale: Float32,
        fp4: Int64,
        sf: Int64,
        ids: Int64,
        weights: Int64,
        rows: Int32,
    ):
        P.pdl_wait()
        bid, _, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        warp = tid >> 5
        lane = tid & 31
        wid = bid * 1 + warp
        if wid < rows:
            _route_row(logits, bias, scale, ids, weights, wid, lane)
        else:
            _quantize_block(x, gs, fp4, sf, (wid - rows) * 32 + lane)
        P.pdl_launch_dependents()


class QuantRoute:
    """Prebuilt for contiguous BF16 activations, FP32 routing and standard NVFP4."""

    def __init__(self, fn):
        self.fn = fn

    @staticmethod
    def handback_reason(x, gs, logits, bias, ids, weights):
        if ids is not None or weights is not None:
            return "preselected routing"
        if x.ndim != 2:
            return "activation layout"
        m = x.shape[0]
        if not 9 <= m <= MAX_ROWS:
            return "row count outside standalone quantization range"
        if (
            x.shape != (m, HIDDEN)
            or x.dtype != torch.bfloat16
            or not x.is_contiguous()
            or x.data_ptr() % 16
        ):
            return "activation layout"
        if gs is None or logits is None or bias is None:
            return "missing routing operands"
        if (
            gs.numel() != 1
            or logits.shape != (m, NUM_EXPERTS)
            or bias.shape != (NUM_EXPERTS,)
        ):
            return "scale or router shape"
        if any(
            t.dtype != torch.float32 or not t.is_contiguous() or t.device != x.device
            for t in (gs, logits, bias)
        ):
            return "scale or router dtype, layout or device"
        return None

    @classmethod
    def build(cls, device):
        with torch.cuda.device(device):
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("Build quant_route before CUDA graph capture")
            if any(
                os.environ.get(name) == "1"
                for name in (
                    "FLASHINFER_NVFP4_4OVER6",
                    "FLASHINFER_DISABLE_FP4_QUANT_FAST_MATH",
                )
            ):
                raise ValueError(
                    "quant_route requires the standard NVFP4 fast math recipe"
                )
            z = Int64(0)
            return cls(
                cute.compile(
                    _QuantRouteKernel(),
                    z,
                    z,
                    z,
                    z,
                    Float32(1.0),
                    z,
                    z,
                    z,
                    z,
                    Int32(MAX_ROWS),
                    make_fake_stream(),
                )
            )

    def run(
        self,
        hidden_states,
        input_scale_quant,
        logits,
        bias,
        routed_scaling_factor,
        x_fp4_u8,
        x_sf_u8,
        ids_buf,
        wts_buf,
    ):
        self.fn(
            Int64(hidden_states.data_ptr()),
            Int64(input_scale_quant.data_ptr()),
            Int64(logits.data_ptr()),
            Int64(bias.data_ptr()),
            Float32(routed_scaling_factor),
            Int64(x_fp4_u8.data_ptr()),
            Int64(x_sf_u8.data_ptr()),
            Int64(ids_buf.data_ptr()),
            Int64(wts_buf.data_ptr()),
            Int32(hidden_states.shape[0]),
            cuda.CUstream(torch.cuda.current_stream(hidden_states.device).cuda_stream),
        )
