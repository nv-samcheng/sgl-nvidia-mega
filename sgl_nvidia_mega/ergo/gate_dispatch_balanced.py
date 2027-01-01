# SPDX-License-Identifier: Apache-2.0
"""Ergo MegaMoE gate + dispatch with per-step replica choice (SGLANG_OPT_ERGO_EP_REPLICAS)."""

import logging
from pathlib import Path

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


# Arrival counter + int16 ids [256, 8] + fp32 weights [256, 8], then own_scores routes
# int16 ids [64, 8] + fp32 weights [64, 8] (kBalWsWords).
WORKSPACE_WORDS = 1 + 256 * 8 // 2 + 256 * 8 + 64 * 8 // 2 + 64 * 8


@cache_once
def _module():
    args = make_cpp_args(is_arch_support_pdl())
    module = load_jit(
        "ergo_gate_dispatch_balanced",
        *args,
        cuda_files=[str(Path(__file__).with_suffix(".cuh").resolve())],
        cuda_wrappers=[("run", f"ergo::ErgoGateDispatchBalanced<{args}>::run")],
    )
    logging.getLogger(__name__).info(
        "Ergo MegaMoE balanced replica gate dispatch loaded from %s", __file__
    )
    return module


def gate_dispatch_balanced(
    x,
    scores,
    bias,
    prim_phys,
    alt_phys,
    pair_members,
    workspace,
    q,
    sf,
    out_ids,
    out_weights,
    launch_rows,
    first,
    n_local,
    num_token_non_padded=None,
    stats=None,
    own_scores=None,
    num_ranks=8,
):
    """Top-8 of every row in ``scores`` (all ranks' rows), a per-step replica choice
    for every active logical expert, and this rank's rows (``x``, starting at row
    ``first``) written to the MegaMoE buffer with physical expert ids. ``workspace``:
    int32 [WORKSPACE_WORDS], zero before the first launch; the kernel leaves it zero.
    ``own_scores``: optional [rows, 256] fp32 logits of this rank's rows; when given,
    this rank's routes come from them and ``scores`` (identical on every rank) only
    choose the replicas. ``num_ranks``: EP ranks (2 to 8)."""
    _module().run(
        x,
        scores,
        bias,
        prim_phys,
        alt_phys,
        pair_members,
        workspace,
        q,
        sf,
        out_ids,
        out_weights,
        launch_rows,
        first,
        n_local,
        num_token_non_padded,
        stats,
        own_scores,
        num_ranks,
    )
