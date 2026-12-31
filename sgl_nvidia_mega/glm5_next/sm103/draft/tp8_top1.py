# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""GLM-5.3-Flash one-row draft selection and TP8 exchange on SM103."""

from __future__ import annotations

import ctypes
from pathlib import Path

import torch
import torch.distributed as dist

from sgl_nvidia_mega.common import jit


class DraftTop1Eight:
    """A single-stream TP8 channel owned by a draft processor for its lifetime.

    Construct on every rank before capture. Calls, whether eager or replayed,
    must be serialized in matching order on the eight ranks, like the TP
    all-reduce they replace. Only the device advances the exchange epoch.
    """

    def __init__(self, pg, splits: int = 8):
        import torch.distributed._symmetric_memory as symm

        if dist.get_world_size(pg) != 8 or splits not in (4, 8, 16):
            raise ValueError("Expected TP8 with 4, 8 or 16 draft splits")
        if torch.cuda.get_device_capability() != (10, 3):
            raise ValueError("GLM TP8 draft exchange requires SM103")
        self.rank = dist.get_rank(pg)
        self.splits = splits
        self.device = torch.device("cuda", torch.cuda.current_device())
        code = Path(__file__).with_suffix(".cu").read_text()

        def operation(name, extend):
            flags = (
                "-std=c++17",
                f"-DDRAFT_SPLITS={splits}",
                f"-DDRAFT_EXTEND={int(extend)}",
            )
            cubin = jit.compile_source(code, name, "sm_103a", flags)
            return jit.load(cubin, name, (2560 // splits, 1, 1), 0)

        self.kernel = operation("glm_tp8_draft_top1", False)
        self.extend = operation("glm_tp8_draft_extend", True)
        # [epoch parity, source rank, split]. Keep the mapping alive through
        # all graph replays. No peer may publish before the last zero fill.
        self.mailbox = symm.empty(
            (2 * 8 * splits,), dtype=torch.int64, device=self.device
        )
        self.mailbox.zero_()
        self.tickets = torch.zeros(1, device=self.device, dtype=torch.int32)
        self.handle = symm.rendezvous(self.mailbox, pg)
        self.peers = [ctypes.c_void_p(int(p)) for p in self.handle.buffer_ptrs]
        if len(self.peers) != 8 or any(not p.value or p.value % 8 for p in self.peers):
            raise RuntimeError("Invalid TP8 symmetric memory mappings")
        torch.cuda.synchronize(self.device)
        dist.barrier(group=pg)

    def run_extend(self, logits, partials):
        """Write one global candidate for the NaN-first extend finalizer."""
        assert logits.shape == (1, 19360) and logits.dtype == torch.bfloat16
        assert logits.data_ptr() % 16 == 0
        assert partials.shape == (1, 4) and partials.dtype == torch.float32
        assert logits.device == partials.device == self.device
        assert logits.is_contiguous() and partials.is_contiguous()
        jit.launch(
            self.extend,
            (self.splits, 1, 1),
            [
                jit.pointer(logits),
                jit.pointer(self.tickets),
                *self.peers,
                ctypes.c_int(self.rank),
                jit.pointer(partials),
            ],
            torch.cuda.current_stream(self.device).cuda_stream,
        )

    def run(self, logits, topk_p, topk_index, positions, draft_tokens, column):
        """Exactly the split argmax's NaN and tie semantics, for BF16 decode only."""
        assert logits.shape == (1, 19360) and logits.dtype == torch.bfloat16
        assert logits.data_ptr() % 16 == 0
        assert topk_p.shape == topk_index.shape == (1, 1)
        assert topk_p.dtype == torch.float32 and topk_index.dtype == torch.int64
        assert positions.shape == (1,) and positions.dtype == torch.int64
        assert draft_tokens.ndim == 2 and draft_tokens.shape[0] == 1
        assert draft_tokens.dtype == torch.int64 and 0 <= column < draft_tokens.shape[1]
        assert all(
            t.device == self.device and t.is_contiguous()
            for t in (logits, topk_p, topk_index, positions, draft_tokens)
        )
        jit.launch(
            self.kernel,
            (self.splits, 1, 1),
            [
                jit.pointer(logits),
                jit.pointer(self.tickets),
                *self.peers,
                ctypes.c_int(self.rank),
                jit.pointer(topk_p),
                jit.pointer(topk_index),
                jit.pointer(positions),
                ctypes.c_void_p(draft_tokens.data_ptr() + 8 * column),
            ],
            torch.cuda.current_stream(self.device).cuda_stream,
        )
