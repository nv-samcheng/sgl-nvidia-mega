# SPDX-License-Identifier: Apache-2.0
"""Faster routing front for the TP-sharded Ergo experts. Same metadata layout and call shape as front.cuh."""

from pathlib import Path

import torch

from sglang.kernels.jit.utils import cache_once, load_jit

SGLANG_READS = {
    "kernels/jit/utils/__init__.py": ("cache_once", "load_jit"),
}

FUSED_ROWS = 64
_WS = 256 * 4 + 16 * FUSED_ROWS * 256


@cache_once
def _module(mode: int = 0):
    cls = f"ergo_tpx_fast::FastFront<{mode}>"
    return load_jit(
        "ergo_tpx_fast_front",
        str(mode),
        cuda_files=[str(Path(__file__).with_suffix(".cuh").resolve())],
        cuda_wrappers=[(f, f"{cls}::{f}") for f in ("run", "fused", "run_wide", "fused_wide")],
    )


class FastFront:
    """`run` has the signature of the front.cuh module; its `ticket` argument is ignored.
    `fused` takes the bf16 [256, 8192] gate in place of the logits (at most FUSED_ROWS rows).
    Calls on one instance must not overlap."""

    def __init__(self, device, mode: int = 0, early: bool = True):
        self.mod = _module(mode)
        self.early = early  # let the router GEMM launch ahead of its predecessor
        self.ws = torch.full((_WS,), -1, dtype=torch.int32, device=device)

    def run(self, x, scores, bias, num_non_padded, q, sf, ids, weights, meta, slots, dest, ticket, scale):
        self.mod.run(x, scores, bias, num_non_padded, q, sf, ids, weights, meta, slots, dest, self.ws, scale)

    def run_wide(self, x, scores, bias, num_non_padded, q, sf, ids, weights, meta, slots, dest, ticket, scale):
        self.mod.run_wide(x, scores, bias, num_non_padded, q, sf, ids, weights, meta, slots, dest, self.ws, scale)

    def fused_wide(self, x, gate, bias, num_non_padded, q, sf, ids, weights, meta, slots, dest, ticket, scale):
        self.mod.fused_wide(x, gate, bias, num_non_padded, q, sf, ids, weights, meta, slots, dest, self.ws, scale, self.early)

    def fused(self, x, gate, bias, num_non_padded, q, sf, ids, weights, meta, slots, dest, ticket, scale):
        self.mod.fused(x, gate, bias, num_non_padded, q, sf, ids, weights, meta, slots, dest, self.ws, scale, self.early)
