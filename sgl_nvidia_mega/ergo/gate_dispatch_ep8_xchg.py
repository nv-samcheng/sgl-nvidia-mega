# SPDX-License-Identifier: Apache-2.0
"""Ergo EP8 gate + dispatch that chooses replicas from routes exchanged across ranks."""

import logging
from pathlib import Path

import torch

from sglang.kernels.jit.utils import (
    cache_once,
    is_arch_support_pdl,
    load_jit,
    make_cpp_args,
)

SGLANG_READS = {
    "kernels/jit/utils/__init__.py": (
        "cache_once",
        "is_arch_support_pdl",
        "load_jit",
        "make_cpp_args",
    ),
}

MAX_OWN_ROWS = 128
INBOX_BYTES = 2 * 8 * MAX_OWN_ROWS * 16


@cache_once
def _module():
    args = make_cpp_args(is_arch_support_pdl())
    module = load_jit(
        "ergo_gate_dispatch_ep8_xchg",
        *args,
        cuda_files=[str(Path(__file__).with_suffix(".cuh").resolve())],
        cuda_wrappers=[("run", f"ergo_xchg::ErgoGateDispatchXchg<{args}>::run")],
    )
    logging.getLogger(__name__).info(
        "Ergo MegaMoE exchange replica gate dispatch loaded from %s", __file__
    )
    return module


class RouteExchange:
    """Inbox addresses of the eight ranks. ``peers``: each rank's zeroed inbox of
    INBOX_BYTES; ``multicast``: its multicast alias or 0. Every rank must issue the
    same launches in the same order, one at a time."""

    def __init__(self, peers, multicast, rank, device):
        assert len(peers) == 8
        self.epoch = torch.zeros(4, dtype=torch.int32, device=device)
        self.ctx = torch.tensor(
            [*map(int, peers), int(multicast or 0), self.epoch.data_ptr(), rank],
            dtype=torch.int64,
            device="cpu",
        )
        self.run = _module().run

    def __call__(
        self,
        x,
        scores,
        bias,
        prim_phys,
        alt_phys,
        pair_members,
        q,
        sf,
        out_ids,
        out_weights,
        launch_rows,
        *,
        tile: int = 0,
        fitted: bool = False,
        num_token_non_padded=None,
        global_bound: bool = False,
        votes=None,
    ):
        """Route this rank's rows. ``tile``, ``fitted``, ``votes`` and the padding
        bound mean what they do in gate_dispatch_wide."""
        self.run(
            x,
            scores,
            bias,
            prim_phys,
            alt_phys,
            pair_members,
            self.ctx,
            q,
            sf,
            out_ids,
            out_weights,
            launch_rows,
            tile,
            int(fitted),
            int(global_bound),
            num_token_non_padded,
            votes,
        )
