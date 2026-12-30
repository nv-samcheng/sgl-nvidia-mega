# SPDX-License-Identifier: Apache-2.0
"""H124: the draft-extend post-attention row select of two tensors in one launch (SGLANG_NVIDIA_MEGA_DRAFT_EXTEND_FUSED_ROW_SELECT=1).

The stock hook (runtime/hooks.py ``_around_stage_boundary_finish``) prunes the attention partial and the residual to
the per-request last accepted rows with two torch advanced-index launches (``x[sel]``). ``gather_rows2(a, b, sel)``
returns ``(a[sel], b[sel])`` from one Triton launch: a pure copy of the same elements (bit-identical), same dtypes and
shapes, fresh contiguous tensors. Bounds: ``sel`` is assumed in range, as the torch gather's device assert enforces
only in debug builds; out-of-range rows are clamped to row 0 instead of faulting.
"""
from __future__ import annotations

import logging
import os
from typing import Optional, Tuple

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)

ENABLED = os.environ.get("SGLANG_NVIDIA_MEGA_DRAFT_EXTEND_FUSED_ROW_SELECT", "0").strip() not in ("", "0")
_LOGGED = [False]
_BITS = {1: tl.int8, 2: tl.int16, 4: tl.int32, 8: tl.int64}
_VIEW = {1: torch.int8, 2: torch.int16, 4: torch.int32, 8: torch.int64}


@triton.jit
def _gather_rows2_kernel(a_ptr, b_ptr, sel_ptr, oa_ptr, ob_ptr, rows_a, rows_b, a_s0, b_s0, NA, NB,
                         BLOCK: tl.constexpr):
    r = tl.program_id(0)
    blk = tl.program_id(1)
    src = tl.load(sel_ptr + r).to(tl.int64)
    offs = blk * BLOCK + tl.arange(0, BLOCK)
    sa = tl.where((src >= 0) & (src < rows_a), src, 0)
    ma = offs < NA
    va = tl.load(a_ptr + sa * a_s0 + offs, mask=ma)
    tl.store(oa_ptr + r * NA + offs, va, mask=ma)
    sb = tl.where((src >= 0) & (src < rows_b), src, 0)
    mb = offs < NB
    vb = tl.load(b_ptr + sb * b_s0 + offs, mask=mb)
    tl.store(ob_ptr + r * NB + offs, vb, mask=mb)


def _flat(x: torch.Tensor) -> Optional[torch.Tensor]:
    if x.dim() != 2 or x.stride(1) != 1 or x.element_size() not in _VIEW or not x.is_cuda:
        return None
    return x.view(_VIEW[x.element_size()])


def gather_rows2(a: torch.Tensor, b: torch.Tensor, sel: torch.Tensor) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    """(a[sel], b[sel]) in one launch, or None when not applicable (the caller then runs the stock gathers)."""
    if not ENABLED or sel.dim() != 1 or sel.dtype not in (torch.int32, torch.int64) or not sel.is_cuda:
        return None
    fa, fb = _flat(a), _flat(b)
    if fa is None or fb is None or a.device != b.device or sel.device != a.device:
        return None
    n = sel.numel()
    oa = torch.empty((n, a.shape[1]), dtype=a.dtype, device=a.device)
    ob = torch.empty((n, b.shape[1]), dtype=b.dtype, device=b.device)
    if n == 0:
        return oa, ob
    NA, NB = a.shape[1], b.shape[1]
    BLOCK = 1024
    grid = (n, triton.cdiv(max(NA, NB), BLOCK))
    _gather_rows2_kernel[grid](fa, fb, sel, oa.view(_VIEW[a.element_size()]), ob.view(_VIEW[b.element_size()]),
                               a.shape[0], b.shape[0], fa.stride(0), fb.stride(0), NA, NB, BLOCK=BLOCK, num_warps=4)
    if not _LOGGED[0]:
        _LOGGED[0] = True
        logger.info("H124 row select: partial + residual in one launch (rows %d, widths %d/%d)", n, NA, NB)
    return oa, ob
