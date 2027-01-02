# SPDX-License-Identifier: Apache-2.0
"""GB300 Ergo router specialization for staged BF16 gates and FP32 logits."""

import logging

import torch
from sglang.kernels.jit.utils import (
    cache_once,
    is_arch_support_pdl,
    load_jit,
    make_cpp_args,
)
from sglang.kernels.ops.moe.ergo_router_gemv import (
    _flat_workspace,
    router_gemv_token_bucket,
)

logger = logging.getLogger(__name__)

SGLANG_READS = {
    "kernels/jit/utils/__init__.py": (
        "cache_once",
        "is_arch_support_pdl",
        "load_jit",
        "make_cpp_args",
    ),
    "kernels/ops/moe/ergo_router_gemv.py": (
        "_flat_workspace",
        "router_gemv_token_bucket",
    ),
}


@cache_once
def _module(capacity: int, slices_per_cta: int):
    args = make_cpp_args(
        8192, 16, slices_per_cta, capacity, True, is_arch_support_pdl(), True
    )
    module = load_jit(
        "ergo_router_gemv_token_major",
        *args,
        cuda_files=["moe/ergo_router_gemv.cuh"],
        cuda_wrappers=[("run", f"ErgoRouterGemvFlatKernel<{args}>::run")],
    )
    logger.info(
        "Ergo token-major router loaded for capacity=%d slices_per_cta=%d",
        capacity,
        slices_per_cta,
    )
    return module


def token_major_router(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """Route 1..64 local rows. Serialize workspace use as in SGLang's flat path."""
    rows = x.shape[0]
    if not (1 <= rows <= 64 and x.shape == (rows, 8192) and w.shape == (256, 8192)):
        raise ValueError("Expected Ergo activations [1..64,8192] and gate [256,8192]")
    capacity = router_gemv_token_bucket(rows)
    # Two slices leave more SMs free for the shared expert at one local row.
    # At larger M one slice runs 128 CTAs. Even the largest specialization
    # needs only 165376 bytes of dynamic shared memory, below the 200 KiB cap.
    slices_per_cta = 2 if rows == 1 else 1
    partials, arrivals = _flat_workspace(x.device, 256, 16, capacity)
    out = torch.empty((rows, 256), device=x.device, dtype=torch.float32)
    _module(capacity, slices_per_cta).run(x, w, out, partials, arrivals)
    return out
