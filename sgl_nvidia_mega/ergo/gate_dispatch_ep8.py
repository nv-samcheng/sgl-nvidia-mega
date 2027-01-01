# SPDX-License-Identifier: Apache-2.0
"""Ergo MegaMoE gate + dispatch with per-step replica choice (SGLANG_OPT_ERGO_EP8_REPLICAS)."""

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
def _module(schedule: int):
    if schedule not in (1, 2, 3, 4):
        raise ValueError("Invalid Ergo EP8 gate schedule")
    args = make_cpp_args(is_arch_support_pdl(), schedule)
    module = load_jit(
        "ergo_gate_dispatch_ep8_votes",
        *args,
        cuda_files=[str(Path(__file__).with_suffix(".cuh").resolve())],
        cuda_wrappers=[("run", f"ergo::ErgoGateDispatchXor<{args}>::run")],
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
    *,
    schedule: int,
    num_token_non_padded=None,
    votes=None,
):
    """Route up to 64 rows with one physical destination for each logical expert.

    Optional votes contain the mode followed by 256 live int32 counters.
    Mode zero disables counting, one records presence and two records occurrences.
    Every owner has 32 primary slots and 4 or 8 extra slots. Keep
    top-k slot order for this rank's rows, whose global offset is first.
    """
    _module(schedule).run(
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
        votes,
        None,
        8,
    )
