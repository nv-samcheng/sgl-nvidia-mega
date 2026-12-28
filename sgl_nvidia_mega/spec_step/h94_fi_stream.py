# SPDX-License-Identifier: Apache-2.0
"""H94 fix: FlashInfer autotune profiling on its own stream (``SGLANG_OPT_FLASHINFER_AUTOTUNE_SIDE_STREAM=1``, default off).

The race (notes/h94-race.md). The DSA indexer's FP32 head gate (``weights_proj``, M = 6 x bs rows) runs as cuBLAS
SIMT sgemm + split-K reduce when M > 16 (bs >= 3). cuBLAS takes its 32 MiB workspace from PyTorch's per
(handle, stream) workspace cache. The first bs >= 3 verify forward runs eagerly before its capture, so that
workspace comes from the default pool, and the per-stage bs3/bs4 graphs captured afterwards keep its address.
FlashInfer's autotuner then times tactics with a temporary ``torch.cuda.CUDAGraph`` captured on the CALLER's
current stream (``cold_l2_profile``). When that graph is destroyed, PyTorch's ``CUDAGraph::reset`` clears the
cuBLAS workspaces of its capture stream, which is the forward stream. The workspace the bs3/bs4 graphs still
point at goes back to the allocator, ``empty_cache`` releases its segment, and later allocations (the step
graph's canaries, overlap_utils buffers, index tensors) land in it. Every bs >= 3 replay then writes fp32
split-K partials over them, and one such overwritten index tensor gives the ``index_copy_`` out-of-bounds.
Seen in t3 (memhist: the 32 MiB block allocated by the head gate on stream S, freed under
autotuner._profile_single_kernel, segment released by empty_cache in torch.cuda.graph.__enter__) and in t7
(range scan: the only words pointing into the hit range are the sgemm's and splitKreduce's workspace params in
the bs3 per-stage graph).

The fix: run ``AutoTuner._profile_single_kernel`` under a dedicated side stream (it already joins the caller's
stream on entry and exit). The autotuner's temporary graphs are then captured on the side stream, and their reset
clears only the side stream's workspaces, which no served graph uses. The served math, kernels and graphs do not
change. Only the stream the timing runs on changes, so tactic choices stay as noisy as before.
"""

from __future__ import annotations

import functools
import logging
import os
import threading

import torch

logger = logging.getLogger(__name__)

ENV = "SGLANG_OPT_FLASHINFER_AUTOTUNE_SIDE_STREAM"
_local = threading.local()
_streams: dict = {}


def enabled() -> bool:
    return os.environ.get(ENV, "0").strip() not in ("", "0")


def _side(device: int) -> torch.cuda.Stream:
    s = _streams.get(device)
    if s is None:
        s = _streams[device] = torch.cuda.Stream(device=device)
    return s


def install() -> bool:
    try:
        from flashinfer.autotuner import autotuner as at
    except Exception:  # noqa: BLE001 - no FlashInfer autotuner: nothing to patch
        try:
            import flashinfer.autotuner as at  # older single-module layout
        except Exception:  # noqa: BLE001
            return False
    cls = getattr(at, "AutoTuner", None)
    orig = getattr(cls, "_profile_single_kernel", None) if cls is not None else None
    if orig is None or getattr(orig, "_h94", False):
        return False

    @functools.wraps(orig)
    def _profile_single_kernel(self, *args, **kwargs):
        if getattr(_local, "on", False) or torch.cuda.is_current_stream_capturing():
            return orig(self, *args, **kwargs)
        caller = torch.cuda.current_stream()
        side = _side(caller.device.index if caller.device.index is not None else torch.cuda.current_device())
        side.wait_stream(caller)
        _local.on = True
        try:
            with torch.cuda.stream(side):
                return orig(self, *args, **kwargs)
        finally:
            _local.on = False
            caller.wait_stream(side)

    _profile_single_kernel._h94 = True
    cls._profile_single_kernel = _profile_single_kernel
    logger.warning("H94: FlashInfer autotune profiling runs on a side stream (%s=1)", ENV)
    return True
