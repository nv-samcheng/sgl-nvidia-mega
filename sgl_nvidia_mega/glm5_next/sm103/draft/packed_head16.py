# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
import torch
from sgl_nvidia_mega.common import jit
from .packer import pack


class Packed16:
    def __init__(self, w, *, warps=4):
        if torch.cuda.is_current_stream_capturing() or not w.is_cuda:
            raise ValueError("Prepare the weight copy on CUDA outside capture")
        if w.shape != (9680, 4096) or torch.cuda.get_device_capability(w.device) != (
            10,
            3,
        ):
            raise ValueError("Expected GB300 GLM TP16 shard")
        source = Path(__file__).with_name("head16.cu").read_text()
        sym = "glm_draft_shuffle_16"
        assert warps in (1, 2, 3, 4, 5, 6, 8, 10)
        self.warps = warps
        code = jit.compile_source(
            source, sym, "sm_103a", ("-std=c++17", f"-DHEAD_WARPS={warps}")
        )
        self.kernel = jit.load(code, sym, (32 * warps, 1, 1), 0)
        self.weight = pack(w)

    def __call__(self, x):
        assert x.shape == (1, 4096) and x.dtype == torch.bfloat16 and x.is_contiguous()
        assert x.device == self.weight.device and x.data_ptr() % 4 == 0
        y = torch.empty((1, 9680), device=x.device, dtype=x.dtype)
        jit.launch(
            self.kernel,
            ((605 + self.warps - 1) // self.warps, 1, 1),
            [jit.pointer(self.weight), jit.pointer(x), jit.pointer(y)],
            torch.cuda.current_stream(x.device).cuda_stream,
        )
        return y
