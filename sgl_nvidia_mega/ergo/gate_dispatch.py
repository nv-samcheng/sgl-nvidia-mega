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
def _module(owner_slots: bool = False):
    args = make_cpp_args(is_arch_support_pdl())
    module = load_jit(
        "ergo_gate_dispatch_ep8_owner" if owner_slots else "ergo_gate_dispatch",
        *args,
        extra_cuda_cflags=["-DSGLANG_ERGO_EP8_OWNER_SLOTS=1"] if owner_slots else None,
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
    phys_ids=None,
):
    """Ergo 256-expert sigmoid top-8 and 32-value FP8 block quantization.
    ``phys_ids``: optional int32 [256] table written instead of the logical ids."""
    module = _module(True) if phys_ids is not None else _module()
    module.run(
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
        *((phys_ids,) if phys_ids is not None else ()),
    )
