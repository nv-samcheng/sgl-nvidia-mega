# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
"""Two GLM-5.3-Flash TP4 verification sequences, six rows each, on SM103."""
import ctypes
from pathlib import Path

import torch

from sgl_nvidia_mega.common import jit
from . import router_route as rr


class GateQuant12:
    def __init__(self, device):
        if torch.cuda.get_device_capability(device) != (10, 3):
            raise ValueError("GateQuant12 is specialized to SM103")
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Load GateQuant12 before CUDA graph capture")
        self.tiles = 1
        with torch.cuda.device(device):
            source = (Path(__file__).parent / "src" / "gate_quant_12.cu").read_text()
            blob = jit.compile_source(source, "glm53_gate_quant_12", "sm_103a", ("-std=c++17",))
            self.kernel = jit.load(blob, "glm53_gate_quant_12", (576, 1, 1), rr._smem_bytes(self.tiles))
            cu = jit.driver()
            jit.check(
                cu.cuFuncSetAttribute(
                    self.kernel.function,
                    cu.CUfunction_attribute.CU_FUNC_ATTRIBUTE_NON_PORTABLE_CLUSTER_SIZE_ALLOWED,
                    1,
                ),
                "GateQuant12 cluster admission",
            )

    @staticmethod
    def serves(gate, x):
        # Called after H54's weight, bias, device, and policy checks.
        return (
            tuple(x.shape) == (12, 4096)
            and x.dtype == torch.bfloat16
            and x.is_contiguous()
            and x.data_ptr() % 16 == 0
            and int(getattr(gate, "tiny_router_gemm_max_tokens", 0)) >= 12
        )

    def run(self, x, gate, bias, scale, gs, fp4, sf, ids, weights, logits=None):
        jit.launch(
            self.kernel,
            (32 // self.tiles, 1, 1),
            [
                jit.pointer(x), jit.pointer(gate), jit.pointer(bias), ctypes.c_float(float(scale)),
                jit.pointer(ids), jit.pointer(weights), jit.null_or_pointer(logits), jit.pointer(gs),
                jit.pointer(fp4), jit.pointer(sf),
            ],
            torch.cuda.current_stream(x.device).cuda_stream,
            cluster=(16, 1, 1),
        )

    def verify(self, rt, weight, bias, scale):
        device = weight.device
        g = torch.Generator(device=device).manual_seed(1254)
        for zeros in (False, True):
            x = torch.randn((12, 4096), device=device, generator=g).bfloat16()
            if zeros:
                x.zero_()
                bias = torch.zeros_like(bias)
            gs = torch.full((), 87.5, device=device, dtype=torch.float32)
            refs = tuple(torch.empty_like(t[:12]) for t in (rt._x_fp4, rt._x_sf, rt.ids_buf, rt.wts_buf))
            out = tuple(torch.empty_like(t) for t in refs)
            logits = rr.stock_route(rt, x, weight, bias, scale, refs[2], refs[3])
            rt._quant_route.run(x, gs, logits, bias, scale, *refs)
            got = torch.empty_like(logits)
            self.run(x, weight, bias, scale, gs, *out, logits=got)
            for name, a, b in zip(("fp4", "scales", "ids", "weights", "logits"), (*refs, logits), (*out, got)):
                if not torch.equal(a.view(torch.uint8), b.view(torch.uint8)):
                    raise ValueError(f"GateQuant12 mismatch in {name}")
