# SPDX-License-Identifier: Apache-2.0
"""Ergo MegaMoE dispatch for small decode and verify batches."""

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


@cache_once
def _module():
    args = make_cpp_args(is_arch_support_pdl())
    module = load_jit(
        "ergo_gate_dispatch",
        *args,
        cuda_files=[str(Path(__file__).with_suffix(".cuh").resolve())],
        cuda_wrappers=[("run", f"ergo::ErgoGateDispatch<{args}>::run")],
    )
    logging.getLogger(__name__).info(
        "Ergo MegaMoE fused gate dispatch loaded for the side stream from %s", __file__
    )
    return module


def gate_dispatch(
    x,
    scores,
    bias,
    q,
    sf,
    out_ids,
    out_weights,
    launch_rows,
    threads=128,
    num_token_non_padded=None,
):
    """Ergo 256-expert sigmoid top-8 and 32-value FP8 block quantization."""
    _module().run(
        x,
        scores,
        bias,
        q,
        sf,
        out_ids,
        out_weights,
        launch_rows,
        threads,
        num_token_non_padded,
    )
