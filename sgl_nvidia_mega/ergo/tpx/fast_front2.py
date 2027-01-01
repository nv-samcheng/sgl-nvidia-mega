# SPDX-License-Identifier: Apache-2.0
"""Second routing front for the TP-sharded Ergo experts, tuned beside the shared expert.
Same metadata layout and call shape as fast_front.py."""

from pathlib import Path

import torch

from sglang.kernels.jit.utils import cache_once, load_jit

SGLANG_READS = {
    "kernels/jit/utils/__init__.py": ("cache_once", "load_jit"),
}

FUSED_ROWS = 64
_WS = 256 * 4 + 16 * FUSED_ROWS * 256


def cfg(hand=1, trig=0, tpc=2, nq=0, g=0, wide=0):
    """hand 1: CTA 0 of the top-k kernel builds the metadata (0: separate kernel). trig 1: release the
    expert kernel after routing. g 1: router GEMM on fewer CTAs."""
    return hand | trig << 3 | tpc << 5 | nq << 10 | g << 20 | wide << 25


@cache_once
def _module():
    cls = "ergo_tpx_fast2::FastFront"
    return load_jit(
        "ergo_tpx_fast_front2",
        cuda_files=[str(Path(__file__).with_suffix(".cuh").resolve())],
        cuda_wrappers=[("run", f"{cls}::run"), ("fused", f"{cls}::fused")],
    )


class FastFront2:
    """`run` has the signature of the front.cuh module; its `ticket` argument is ignored.
    `fused` takes the bf16 [256, 8192] gate in place of the logits (at most FUSED_ROWS rows).
    Calls on one instance must not overlap."""

    def __init__(self, device):
        self.mod = _module()
        self.ws = torch.full((_WS + 4,), -1, dtype=torch.int32, device=device)
        self.ws[_WS:] = 0

    def run(self, x, scores, bias, num_non_padded, q, sf, ids, weights, meta, slots, dest, ticket, scale, wide=0):
        m = x.shape[0]
        c = cfg(hand=0, tpc=2 if m <= 128 else 4, nq=min(128, m * 2), wide=wide)
        self.mod.run(x, scores, bias, num_non_padded, q, sf, ids, weights, meta, slots, dest, self.ws, scale, c)

    def fused(self, x, gate, bias, num_non_padded, q, sf, ids, weights, meta, slots, dest, ticket, scale, c):
        self.mod.fused(x, gate, bias, num_non_padded, q, sf, ids, weights, meta, slots, dest, self.ws, scale, True, c)
