# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""GLM-5.3-Flash small-batch draft selection and TP4 exchange on SM103."""

from __future__ import annotations

from sgl_nvidia_mega import agentx

import ctypes
import os
from pathlib import Path

import torch
import torch.distributed as dist

from sgl_nvidia_mega.common import jit


class DraftTop1:
    """A single-stream TP4 channel owned by a draft processor for its lifetime.

    Construct on every rank before capture. Calls, whether eager or replayed,
    must be serialized in matching order on the four ranks, like the TP
    all-reduce they replace. Only the device advances the exchange epoch.
    """

    def __init__(self, pg, splits: int = 16):
        import torch.distributed._symmetric_memory as symm

        if dist.get_world_size(pg) != 4 or splits not in (8, 16, 32):
            raise ValueError("Expected TP4 with 8, 16 or 32 draft splits")
        if torch.cuda.get_device_capability() != (10, 3):
            raise ValueError("GLM TP4 draft exchange requires SM103")
        self.rank = dist.get_rank(pg)
        self.splits = splits
        self.device = torch.device("cuda", torch.cuda.current_device())
        # The two-tile eight-CTA decoder and the one-tile extend
        # use the same eight atomic tickets per epoch and identical
        # peer layout. Cluster mode would use different epoch units.
        fast = splits == 8
        if not agentx.C1:
            rows = int(os.environ.get("SGLANG_NVIDIA_MEGA_TP4_DRAFT_ROWS", "1"))
            if rows not in (1, 4) or (rows > 1 and not fast):
                raise ValueError("Multirow draft exchange requires four rows and eight splits")
            self.max_rows = rows
            extra = ("-DDRAFT_ROWS=1",) if rows > 1 else ()

        path = Path(__file__).with_suffix(".cu")
        symbol = "glm_tp4_fast_top1" if fast else "glm_tp4_draft_top1"
        tiles = 2 if fast else 1
        flags = (agentx.CUDA_FLAG, "-std=c++17", f"-DDRAFT_SPLITS={splits}")
        if fast:
            path = path.with_name("tp4_decode_8.cu")
            if not agentx.C1:
                flags += ("-DDRAFT_TILES=2", "-DDRAFT_CLUSTER=0") + extra
            else:
                flags += ("-DDRAFT_TILES=2", "-DDRAFT_CLUSTER=0")
        code = jit.compile_source(path.read_text(), symbol, "sm_103a", flags)
        self.kernel = jit.load(code, symbol, (5120 // splits // tiles, 1, 1), 0)
        if not agentx.C1:
            ext = jit.compile_source(
                Path(__file__).with_suffix(".cu").read_text(),
                "glm_tp4_draft_extend",
                "sm_103a",
                (agentx.CUDA_FLAG, "-std=c++17", f"-DDRAFT_SPLITS={splits}", "-DDRAFT_EXTEND=1") + extra,
            )
        else:
            ext = jit.compile_source(
                Path(__file__).with_suffix(".cu").read_text(),
                "glm_tp4_draft_extend",
                "sm_103a",
                (agentx.CUDA_FLAG, "-std=c++17", f"-DDRAFT_SPLITS={splits}", "-DDRAFT_EXTEND=1"),
            )
        self.extend = jit.load(ext, "glm_tp4_draft_extend", (5120 // splits, 1, 1), 0)
        if not agentx.C1:
            # [epoch parity, source rank, split]. Keep the mapping alive through
            # all graph replays. No peer may publish before the last zero fill.
            self.mailbox = symm.empty(
                (rows * 2 * 4 * splits,), dtype=torch.int64, device=self.device
            )
        else:
            # [epoch parity, source rank, split]. Keep the mapping alive through
            # all graph replays. No peer may publish before the last zero fill.
            self.mailbox = symm.empty(
                (2 * 4 * splits,), dtype=torch.int64, device=self.device
            )
        self.mailbox.zero_()
        if not agentx.C1:
            self.tickets = torch.zeros(rows, device=self.device, dtype=torch.int32)
        else:
            self.tickets = torch.zeros(1, device=self.device, dtype=torch.int32)
        self.handle = symm.rendezvous(self.mailbox, pg)
        self.peers = [ctypes.c_void_p(int(p)) for p in self.handle.buffer_ptrs]
        if len(self.peers) != 4 or any(not p.value or p.value % 8 for p in self.peers):
            raise RuntimeError("Invalid TP4 symmetric memory mappings")
        torch.cuda.synchronize(self.device)
        dist.barrier(group=pg)

    def run_extend(self, logits, partials):
        """Write one global candidate for the NaN-first extend finalizer."""
        if not agentx.C1:
            rows = logits.shape[0]
            assert 1 <= rows <= self.max_rows
            assert logits.shape == (rows, 38720) and logits.dtype == torch.bfloat16
        else:
            assert logits.shape == (1, 38720) and logits.dtype == torch.bfloat16
        assert logits.data_ptr() % 16 == 0
        if not agentx.C1:
            assert partials.shape == (rows, 4) and partials.dtype == torch.float32
        else:
            assert partials.shape == (1, 4) and partials.dtype == torch.float32
        assert logits.device == partials.device == self.device
        assert logits.is_contiguous() and partials.is_contiguous()
        if not agentx.C1:
            jit.launch(
                self.extend,
                (self.splits, rows, 1),
                [
                    jit.pointer(logits),
                    jit.pointer(self.tickets),
                    *self.peers,
                    ctypes.c_int(self.rank),
                    jit.pointer(partials),
                ],
                torch.cuda.current_stream(self.device).cuda_stream,
            )
        else:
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
        if not agentx.C1:
            rows = logits.shape[0]
            assert 1 <= rows <= self.max_rows
            assert logits.shape == (rows, 38720) and logits.dtype == torch.bfloat16
        else:
            assert logits.shape == (1, 38720) and logits.dtype == torch.bfloat16
        assert logits.data_ptr() % 16 == 0
        if not agentx.C1:
            assert topk_p.shape == topk_index.shape == (rows, 1)
        else:
            assert topk_p.shape == topk_index.shape == (1, 1)
        assert topk_p.dtype == torch.float32 and topk_index.dtype == torch.int64
        if not agentx.C1:
            assert positions.shape == (rows,) and positions.dtype == torch.int64
            assert draft_tokens.device == self.device and draft_tokens.stride(1) == 1
            assert draft_tokens.ndim == 2 and draft_tokens.shape[0] == rows
        else:
            assert positions.shape == (1,) and positions.dtype == torch.int64
            assert draft_tokens.ndim == 2 and draft_tokens.shape[0] == 1
        assert draft_tokens.dtype == torch.int64 and 0 <= column < draft_tokens.shape[1]
        if not agentx.C1:
            assert all(
                t.device == self.device and t.is_contiguous()
                for t in (logits, topk_p, topk_index, positions)
            )
            jit.launch(
                self.kernel,
                (self.splits, rows, 1),
                [
                    jit.pointer(logits),
                    jit.pointer(self.tickets),
                    *self.peers,
                    ctypes.c_int(self.rank),
                    jit.pointer(topk_p),
                    jit.pointer(topk_index),
                    jit.pointer(positions),
                    ctypes.c_void_p(draft_tokens.data_ptr() + 8 * column),
                    *([ctypes.c_int(draft_tokens.stride(0))] if self.max_rows > 1 else []),
                ],
                torch.cuda.current_stream(self.device).cuda_stream,
            )
        else:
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
