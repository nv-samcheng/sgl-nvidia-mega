# SPDX-License-Identifier: Apache-2.0
"""Exact BF16 TP4 draft-head projection using prepacked inference weights."""

from sgl_nvidia_mega import agentx

if not agentx.MULTI_NODE_C1:
    import ctypes
from pathlib import Path

import torch

from sgl_nvidia_mega.common import jit

from .packer import pack

if not agentx.MULTI_NODE_C1:
    N = 38720
    K = 4096


if agentx.MULTI_NODE_C1:
    class Packed:
        def __init__(self, w, *, warps=4):
            if torch.cuda.is_current_stream_capturing() or not w.is_cuda:
                raise ValueError("Prepare the weight copy on CUDA outside capture")
            if w.shape != (38720, 4096) or torch.cuda.get_device_capability(w.device) != (
                10,
                3,
            ):
                raise ValueError("Expected GB300 GLM TP4 shard")
            source = Path(__file__).with_name("head.cu").read_text()
            sym = "glm_draft_shuffle"
            assert warps in (1, 2, 4, 5)
            self.warps = warps
            code = jit.compile_source(
                source, sym, "sm_103a", (agentx.CUDA_FLAG, "-std=c++17", f"-DHEAD_WARPS={warps}")
            )
            self.kernel = jit.load(code, sym, (32 * warps, 1, 1), 0)
            self.weight = pack(w)

        def __call__(self, x):
            assert x.shape == (1, 4096) and x.dtype == torch.bfloat16 and x.is_contiguous()
            assert x.device == self.weight.device and x.data_ptr() % 4 == 0
            y = torch.empty((1, 38720), device=x.device, dtype=x.dtype)
            jit.launch(
                self.kernel,
                (2420 // self.warps, 1, 1),
                [jit.pointer(self.weight), jit.pointer(x), jit.pointer(y)],
                torch.cuda.current_stream(x.device).cuda_stream,
            )
            return y
else:
    class Packed:
        # The draft is greedy. Target and prefill projection use their original kernels.
        if agentx.TP4_C1:
            max_rows = 1
        else:
            max_rows = 4

        def __init__(self, w, *, warps=4):
            if torch.cuda.is_current_stream_capturing() or not w.is_cuda:
                raise ValueError("Prepare the static weight copy on CUDA before capture")
            if w.shape != (N, K) or torch.cuda.get_device_capability(w.device) != (10, 3):
                raise ValueError("Expected GB300 GLM TP4 shard")
            if warps not in (1, 2, 4, 5):
                raise ValueError("Unsupported warps per block")
            source = Path(__file__).with_name("head.cu").read_text()
            if agentx.TP4_C1:
                sym = "glm_draft_mixed_v8ev1"
            else:
                sym = "glm_draft_compact"
            self.warps = warps
            self.kernels = {}
            # Compile all eligible shapes once. The capture path below never compiles.
            for rows in range(1, self.max_rows + 1):
                if agentx.TP4_C1:
                    options = (
                        agentx.CUDA_FLAG, "-std=c++17",
                        f"-DHEAD_WARPS={warps}",
                        f"-DBATCH={rows}",
                        "-DTILE_GROUP=2420",
                    )
                else:
                    options = (
                        agentx.CUDA_FLAG, "-std=c++17",
                        f"-DHEAD_WARPS={warps}",
                        f"-DBATCH={rows}",
                        "-DTILE_GROUP=2420",
                        "-DSHUFFLE=0",
                    )
                code = jit.compile_source(source, sym, "sm_103a", options)
                self.kernels[rows] = jit.load(code, sym, (32 * warps, 1, 1), 0)
            self.weight, self.order, self.wide = pack(w)

        def __call__(self, x):
            rows = x.shape[0]
            assert x.shape == (rows, K) and x.dtype == torch.bfloat16 and x.is_contiguous()
            assert x.device == self.weight.device and x.data_ptr() % 4 == 0
            y = torch.empty((rows, N), device=x.device, dtype=x.dtype)
            jit.launch(
                self.kernels[rows],
                (2420 // self.warps, 1, 1),
                [
                    jit.pointer(self.weight),
                    jit.pointer(x),
                    jit.pointer(y),
                    jit.pointer(self.order),
                    ctypes.c_int(self.wide),
                ],
                torch.cuda.current_stream(x.device).cuda_stream,
            )
            return y
