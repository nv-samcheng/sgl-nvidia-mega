# SPDX-License-Identifier: Apache-2.0
"""Ergo EP8 gate + dispatch with per-step replica choice for up to 512 rows."""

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


# The workspace of gate_dispatch_balanced; only its arrival counter persists.
WORKSPACE_WORDS = 3841
MAX_ROWS = 512


@cache_once
def _module(rows_per_cta: int):
    if rows_per_cta not in (1, 2, 4):
        raise ValueError("Invalid Ergo EP8 wide gate rows per CTA")
    args = make_cpp_args(is_arch_support_pdl(), rows_per_cta)
    module = load_jit(
        "ergo_gate_dispatch_ep8_wide",
        *args,
        cuda_files=[str(Path(__file__).with_suffix(".cuh").resolve())],
        cuda_wrappers=[("run", f"ergo_wide::ErgoGateDispatchWide<{args}>::run")],
    )
    logging.getLogger(__name__).info(
        "Ergo MegaMoE wide replica gate dispatch loaded (%d rows/CTA) from %s",
        rows_per_cta,
        __file__,
    )
    return module


def gate_dispatch_wide(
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
    tile: int = 0,
    rows_per_cta: int = 4,
    num_token_non_padded=None,
    votes=None,
    own_scores=None,
    global_bound: bool = False,
    fitted: bool = False,
):
    """Route up to 512 rows with one physical destination for each logical expert.

    ``tile`` balances the number of MegaMoE M tiles of that height per rank (at least
    a sixteenth of the rows); zero balances distinct experts. ``fitted`` weighs each
    expert by a cost fitted to measured MegaMoE time instead. ``own_scores``
    optionally supplies the logits of this rank's written routes while ``scores``
    only chooses destinations. Votes follow gate_dispatch_ep8: mode zero off, one
    presence, two occurrences. ``num_token_non_padded`` masks rows at or past that
    count: of all rows with ``global_bound``, else of each rank's own rows.
    """
    _module(rows_per_cta).run(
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
        tile,
        num_token_non_padded,
        votes,
        own_scores,
        int(global_bound),
        int(fitted),
    )
