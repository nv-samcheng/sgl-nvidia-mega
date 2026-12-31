# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# The host side follows DeepGEMM's fp8_paged_mqa_logits (MIT License, Copyright (c) 2025 DeepSeek; the full
# notice is in src/paged_logits_q6_fp8.cu) and paged_logits_q6_fp8 (H87).
"""H109: paged FP8 index logits (GLM-5.3-Flash kpool indexer) for ONE request's n verify rows (n in 5..7),
bit-identical to paged_logits_q6_fp8 / DeepGEMM's fp8_paged_mqa_logits (same UMMA column per logit, same fp32
reduction order). No schedule metadata: 128-key tiles grabbed from a device counter (reset by the kernel), so a
CTA placed late on an SM held by a co-running kernel takes less work. ``prewait`` reads the context length and
block table and starts the index-K loads before griddepcontrol.wait: only when the stream predecessor writes none
of them (q and weights are read after the wait). Compiles at build (load_kernel), never under capture.
"""

from __future__ import annotations

from sgl_nvidia_mega import agentx

import ctypes
from pathlib import Path

import torch

from sgl_nvidia_mega.common.jit import Kernel, check, driver, launch
from sgl_nvidia_mega.deepseek_v41.sm103.hc_coeff import _deep_gemm_include, compile_nvcc

SOURCE_B1 = Path(__file__).resolve().parent / "src" / "paged_logits_h109_b1.cu"
SYMBOL = "h109_paged_logits"
HEADS, HEAD_DIM, TILE = 32, 128, 128
THREADS = 640
KV_STAGES = 10
ROWS = range(5, 8)
PAGES = (64,)
MAX_REQ = 1

NVCC_OPTIONS = (
    "-std=c++20",
    "-O3",
    "--expt-relaxed-constexpr",
    "--expt-extended-lambda",
    "--diag-suppress=39,161,174,177,186,940",
    "--ptxas-options=--register-usage-level=10",
)

_maps: dict[tuple, object] = {}
_kernels: dict[tuple, Kernel] = {}


def serves(rows: int, page: int, batch: int = 1) -> bool:
    return rows in ROWS and page in PAGES and 1 <= batch <= MAX_REQ


def load_kernel(device_index: int, rows: int, page: int = 64, extra: tuple = (), b1: bool = True) -> Kernel:
    key = (device_index, rows, page, extra, b1)
    if key not in _kernels:
        _kernels[key] = _load_kernel(device_index, rows, page, extra, b1)
    return _kernels[key]


_sched: dict[int, torch.Tensor] = {}


def sched_buffer(device: torch.device) -> torch.Tensor:
    """The B1 kernel's tile counters (0 between launches; the kernel resets them). Allocate before capture."""
    buf = _sched.get(device.index)
    if buf is None:
        buf = _sched[device.index] = torch.zeros(2, dtype=torch.int32, device=device)
    return buf


def _load_kernel(device_index: int, rows: int, page: int, extra: tuple, b1: bool = True) -> Kernel:
    if not serves(rows, page):
        raise ValueError(f"h109 logits take {list(ROWS)} rows and pages {PAGES}")
    device = torch.device("cuda", device_index)
    cu = driver()
    with torch.cuda.device(device):
        torch.zeros(1, device=device)
        major, minor = torch.cuda.get_device_capability(device)
        stages = KV_STAGES if rows <= 6 else min(KV_STAGES, 9)
        options = NVCC_OPTIONS + (agentx.CUDA_FLAG, f"-I{_deep_gemm_include()}", f"-DH109_ROWS={rows}", f"-DH109_KV_STAGES={stages}") + tuple(extra)
        cubin = compile_nvcc(SOURCE_B1, f"sm_{major}{minor}a", options)
        (module,) = check(cu.cuModuleLoadData(cubin), "cuModuleLoadData")
        sym = SYMBOL + "_b1"
        (function,) = check(cu.cuModuleGetFunction(module, sym.encode()), sym)
        address, size = check(cu.cuModuleGetGlobal(module, (sym + "_smem").encode()), "smem size")
        sched_buffer(device)
        smem = ctypes.c_uint32()
        check(cu.cuMemcpyDtoH(ctypes.addressof(smem), address, int(size)), "cuMemcpyDtoH")
        check(
            cu.cuFuncSetAttribute(
                function, cu.CUfunction_attribute.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, smem.value
            ),
            "cuFuncSetAttribute",
        )
        return Kernel(function, (THREADS, 1, 1), smem.value, cubin)


def _encode(dtype, base: int, dims, strides, box, swizzle):
    cu = driver()
    u64, u32 = cu.cuuint64_t, cu.cuuint32_t
    (tensor_map,) = check(
        cu.cuTensorMapEncodeTiled(
            dtype, len(dims), base,
            [u64(d) for d in dims], [u64(s) for s in strides], [u32(b) for b in box], [u32(1)] * len(dims),
            cu.CUtensorMapInterleave.CU_TENSOR_MAP_INTERLEAVE_NONE,
            swizzle,
            cu.CUtensorMapL2promotion.CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
            cu.CUtensorMapFloatOOBfill.CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE,
        ),
        "cuTensorMapEncodeTiled(h109_logits)",
    )
    return tensor_map


def _cached(key, make):
    tensor_map = _maps.get(key)
    if tensor_map is None:
        tensor_map = _maps[key] = make()
    return tensor_map


def _kv_maps(k_cache: torch.Tensor):
    cu = driver()
    t = cu.CUtensorMapDataType
    pages, page = k_cache.shape[0], k_cache.shape[1]
    stride = k_cache.stride(0)
    base = k_cache.data_ptr()
    kv = _cached(
        ("kv", base, pages, page, stride),
        lambda: _encode(t.CU_TENSOR_MAP_DATA_TYPE_UINT8, base, (HEAD_DIM, page, pages), (HEAD_DIM, stride),
                        (HEAD_DIM, page, 1), cu.CUtensorMapSwizzle.CU_TENSOR_MAP_SWIZZLE_128B),
    )
    sf = _cached(
        ("sf", base, pages, page, stride),
        lambda: _encode(t.CU_TENSOR_MAP_DATA_TYPE_FLOAT32, base + page * HEAD_DIM, (page, pages), (stride,),
                        (page, 1), cu.CUtensorMapSwizzle.CU_TENSOR_MAP_SWIZZLE_NONE),
    )
    return kv, sf


def _q_maps(q: torch.Tensor, weights: torch.Tensor, rows: int):
    cu = driver()
    t, none = cu.CUtensorMapDataType, cu.CUtensorMapSwizzle.CU_TENSOR_MAP_SWIZZLE_NONE
    tokens = q.shape[0] * q.shape[1]
    key = ("q", q.data_ptr(), weights.data_ptr(), weights.stride(0), tokens, rows)
    get = _cached if torch.cuda.is_current_stream_capturing() else (lambda _k, make: make())
    return get(
        key,
        lambda: (
            _encode(t.CU_TENSOR_MAP_DATA_TYPE_UINT8, q.data_ptr(), (HEAD_DIM, tokens * HEADS), (HEAD_DIM,),
                    (HEAD_DIM, rows * HEADS), cu.CUtensorMapSwizzle.CU_TENSOR_MAP_SWIZZLE_128B),
            _encode(t.CU_TENSOR_MAP_DATA_TYPE_FLOAT32, weights.data_ptr(), (HEADS, tokens),
                    (weights.stride(0) * 4,), (HEADS, rows), none),
        ),
    )


def paged_logits_b1(q: torch.Tensor, k_cache: torch.Tensor, weights: torch.Tensor, context_lens: torch.Tensor,
                    block_table: torch.Tensor, max_context_len: int, prewait: bool = False, trigger: bool = True,
                    dynamic: bool = True, grid: int = 0, stamps: torch.Tensor | None = None,
                    extra: tuple = ()) -> torch.Tensor:
    """paged_logits for B = 1 (q [1, n, 32, 128]): dynamic tile scheduler, double-buffered TMEM drain."""
    batch, rows = q.shape[0], q.shape[1]
    page = k_cache.shape[1]
    if not agentx.C1:
        if not (
            not any(flag.startswith("-DSGL_GLM_VERIFY_BATCH") for flag in extra)
            and batch == 1 and q.dim() == 4 and q.shape[2:] == (HEADS, HEAD_DIM) and q.is_contiguous()
            and q.element_size() == 1
            and weights.dtype == torch.float32 and weights.shape == (rows, HEADS) and weights.stride(1) == 1
            and context_lens.shape == (1, rows) and context_lens.dtype == torch.int32 and context_lens.is_contiguous()
            and block_table.dtype == torch.int32 and block_table.stride(1) == 1
            and k_cache.dim() == 4 and k_cache.shape[2:] == (1, HEAD_DIM + 4) and k_cache.stride(1) == HEAD_DIM + 4
            and serves(rows, page, 1)
        ):
            raise ValueError("h109 logits b1: inputs outside the build")
    else:
        if not (
            batch == 1 and q.dim() == 4 and q.shape[2:] == (HEADS, HEAD_DIM) and q.is_contiguous()
            and q.element_size() == 1
            and weights.dtype == torch.float32 and weights.shape == (rows, HEADS) and weights.stride(1) == 1
            and context_lens.shape == (1, rows) and context_lens.dtype == torch.int32 and context_lens.is_contiguous()
            and block_table.dtype == torch.int32 and block_table.stride(1) == 1
            and k_cache.dim() == 4 and k_cache.shape[2:] == (1, HEAD_DIM + 4) and k_cache.stride(1) == HEAD_DIM + 4
            and serves(rows, page, 1)
        ):
            raise ValueError("h109 logits b1: inputs outside the build")
    device = q.device
    kernel = load_kernel(device.index, rows, page, extra, b1=True)
    aligned = -(-max_context_len // 256) * 256
    aligned = -(-aligned // 512) * 512
    logits = torch.empty((rows, aligned), dtype=torch.float32, device=device)
    kc = k_cache if k_cache.dtype == torch.uint8 else k_cache.view(torch.uint8)
    kv_map, sf_kv_map = _kv_maps(kc)
    q_map, w_map = _q_maps(q, weights, rows)
    if grid <= 0:
        grid = torch.cuda.get_device_properties(device).multi_processor_count
    launch(
        kernel,
        (grid, 1, 1),
        [
            ctypes.c_uint32(aligned),
            ctypes.c_uint32(block_table.shape[1]),
            ctypes.c_void_p(context_lens.data_ptr()),
            ctypes.c_void_p(logits.data_ptr()),
            ctypes.c_void_p(block_table.data_ptr()),
            ctypes.c_void_p(sched_buffer(device).data_ptr()),
            ctypes.c_uint32((1 if prewait else 0) | (2 if trigger else 0) | (0 if dynamic else 4)),
            ctypes.c_void_p(stamps.data_ptr() if stamps is not None else 0),
            q_map, kv_map, sf_kv_map, w_map,
        ],
        torch.cuda.current_stream(device).cuda_stream,
    )
    agentx.log_dispatch_once(
        "h109_b1", __file__, rows=rows, page=page, flags=",".join(extra),
    )
    return logits[:, :max_context_len]


if not agentx.C1:
    def paged_logits_batch(q, k_cache, weights, context_lens, block_table, max_context_len, extra):
        """Six consecutive query rows share the request's first repeated page map."""
        if extra not in (
            ("-DSGL_GLM_VERIFY_STRIPED=1", "-DSGL_GLM_VERIFY_BATCH=1"),
            ("-DSGL_GLM_VERIFY_STRIPED=1", "-DSGL_GLM_VERIFY_BATCH=2"),
        ) or q.ndim != 4:
            raise ValueError("batched H109 needs a four-dimensional input and a static batch schedule")
        batch, rows = q.shape[:2]
        if not (
            1 <= batch <= 5 and rows == 6 and q.shape[2:] == (HEADS, HEAD_DIM)
            and q.dtype == torch.float8_e4m3fn and q.is_contiguous()
            and k_cache.ndim == 4 and k_cache.shape[1:] == (64, 1, HEAD_DIM + 4)
            and k_cache.dtype in (torch.uint8, torch.float8_e4m3fn) and k_cache.is_contiguous()
            and weights.shape == (batch * rows, HEADS) and weights.dtype == torch.float32 and weights.is_contiguous()
            and context_lens.shape == (batch * rows,) and context_lens.dtype == torch.int32 and context_lens.is_contiguous()
            and block_table.ndim == 2 and block_table.shape[0] >= batch * rows and block_table.is_contiguous()
            and block_table.dtype == torch.int32 and block_table.shape[1] * 64 == max_context_len
            and 0 < max_context_len <= 262144 + 512
            and q.is_cuda and q.device == weights.device == block_table.device == context_lens.device == k_cache.device
        ):
            raise ValueError("unsupported batched H109 inputs")
        device = q.device
        kernel = load_kernel(device.index, rows, 64, extra, b1=True)
        aligned = -(-max_context_len // 512) * 512
        logits = torch.empty((batch * rows, aligned), dtype=torch.float32, device=device)
        kv_map, sf_kv_map = _kv_maps(k_cache.view(torch.uint8))
        q_map, w_map = _q_maps(q, weights, rows)
        grid = torch.cuda.get_device_properties(device).multi_processor_count
        launch(
            kernel, (grid, 1, 1),
            [
                ctypes.c_uint32(aligned),
                ctypes.c_uint32(block_table.shape[1]),
                ctypes.c_void_p(context_lens.data_ptr()),
                ctypes.c_void_p(logits.data_ptr()),
                ctypes.c_void_p(block_table.data_ptr()),
                ctypes.c_void_p(sched_buffer(device).data_ptr()),
                ctypes.c_uint32((batch << 8) | 6),  # PDL trigger, static stripes, no speculative reads
                ctypes.c_void_p(0),
                q_map, kv_map, sf_kv_map, w_map,
            ],
            torch.cuda.current_stream(device).cuda_stream,
        )
        agentx.log_dispatch_once(
            "h109_batch", __file__, rows=rows, batch=batch, flags=",".join(extra),
        )
        return logits[:, :max_context_len]
