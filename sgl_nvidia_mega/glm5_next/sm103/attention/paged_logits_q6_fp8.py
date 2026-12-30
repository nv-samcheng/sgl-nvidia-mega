# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# The host side follows DeepGEMM's fp8_paged_mqa_logits (MIT License, Copyright (c) 2025 DeepSeek; the full
# notice is in src/paged_logits_q6_fp8.cu) and sgl_nvidia_mega.deepseek_v41.sm103.attention.paged_logits_q6.
"""H87: DeepGEMM's paged FP8 index logits (GLM-5.3-Flash kpool indexer) with all of a request's verify rows in one
Q block, so the pooled index K streams once per request instead of once per 4-row Q block (next_n layout) or once
per row (the served one-row-per-request call). Bit for bit DeepGEMM's ``fp8_paged_mqa_logits`` (fp32 logits, no
clean), from DeepGEMM's own schedule metadata for the 2D context-lens layout. Compiles at build, never under capture.
"""

from __future__ import annotations

import ctypes
from pathlib import Path

import torch

from sgl_nvidia_mega.common.jit import Kernel, check, driver, launch
from sgl_nvidia_mega.deepseek_v41.sm103.hc_coeff import _deep_gemm_include, compile_nvcc

SOURCE = Path(__file__).resolve().parent / "src" / "paged_logits_q6_fp8.cu"
SYMBOL = "glm53_paged_logits_q6_fp8"
HEADS, HEAD_DIM, SPLIT_KV = 32, 128, 256
THREADS = 384
Q_STAGES = 2
KV_STAGES = 5
ROWS = range(5, 8)
PAGES = (64,)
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


def serves(rows: int, page: int) -> bool:
    return rows in ROWS and page in PAGES


def load_kernel(device_index: int, rows: int, page: int = 64) -> Kernel:
    key = (device_index, rows, page)
    if key not in _kernels:
        _kernels[key] = _load_kernel(device_index, rows, page)
    return _kernels[key]


def _load_kernel(device_index: int, rows: int, page: int) -> Kernel:
    if not serves(rows, page):
        raise ValueError(f"paged_logits_q6_fp8 takes {list(ROWS)} rows and pages {PAGES}")
    device = torch.device("cuda", device_index)
    cu = driver()
    with torch.cuda.device(device):
        torch.zeros(1, device=device)
        major, minor = torch.cuda.get_device_capability(device)
        options = NVCC_OPTIONS + (
            f"-I{_deep_gemm_include()}",
            f"-DQ6_ROWS={rows}",
            f"-DQ6_PAGE_KV={page}",
            f"-DQ6_KV_STAGES={KV_STAGES}",
            f"-DQ6_Q_STAGES={Q_STAGES}",
        )
        cubin = compile_nvcc(SOURCE, f"sm_{major}{minor}a", options)
        (module,) = check(cu.cuModuleLoadData(cubin), "cuModuleLoadData")
        (function,) = check(cu.cuModuleGetFunction(module, SYMBOL.encode()), SYMBOL)
        address, size = check(cu.cuModuleGetGlobal(module, b"glm53_paged_logits_q6_fp8_smem"), "smem size")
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
        "cuTensorMapEncodeTiled(paged_logits_q6_fp8)",
    )
    return tensor_map


def _cached(key, make):
    tensor_map = _maps.get(key)
    if tensor_map is None:
        tensor_map = _maps[key] = make()
    return tensor_map


def _kv_maps(k_cache: torch.Tensor):
    """The fused index-K pool [pages, page, 1, 128 + 4] (uint8): FP8 keys (3D, 128B swizzle) and the fp32
    per-key scales after each page's keys. A pool never moves."""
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
    # Under capture Q / weights addresses are stable graph-pool buffers: cache. Eager calls get fresh
    # tensors each time, so build those maps without growing the cache.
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


def paged_logits(q: torch.Tensor, k_cache: torch.Tensor, weights: torch.Tensor, context_lens: torch.Tensor,
                 block_table: torch.Tensor, schedule_meta: torch.Tensor, max_context_len: int) -> torch.Tensor:
    """``deep_gemm.fp8_paged_mqa_logits(q, k_cache, weights, context_lens, block_table, schedule_meta,
    max_context_len, clean_logits=False)`` for FP8 ``q`` [B, n, 32, 128] (n in 5..7), fp32 ``weights``
    [B * n, 32], 2D ``context_lens`` [B, n] and its schedule metadata: the same fp32 logits [B * n,
    max_context_len] (garbage past each row's length, as DeepGEMM's)."""
    batch, rows = q.shape[0], q.shape[1]
    page = k_cache.shape[1]
    if not (
        q.dim() == 4 and q.shape[2:] == (HEADS, HEAD_DIM) and q.is_contiguous()
        and q.element_size() == 1
        and weights.dtype == torch.float32 and weights.shape == (batch * rows, HEADS) and weights.stride(1) == 1
        and context_lens.shape == (batch, rows) and context_lens.dtype == torch.int32
        and context_lens.is_contiguous()
        and block_table.dtype == torch.int32 and block_table.stride(1) == 1
        and k_cache.dim() == 4 and k_cache.shape[2:] == (1, HEAD_DIM + 4) and k_cache.stride(1) == HEAD_DIM + 4
        and serves(rows, page)
    ):
        raise ValueError("paged_logits_q6_fp8: inputs outside the build")
    device = q.device
    kernel = load_kernel(device.index, rows, page)
    aligned = -(-max_context_len // SPLIT_KV) * SPLIT_KV
    aligned = -(-aligned // 512) * 512
    logits = torch.empty((batch * rows, aligned), dtype=torch.float32, device=device)
    kc = k_cache if k_cache.dtype == torch.uint8 else k_cache.view(torch.uint8)
    kv_map, sf_kv_map = _kv_maps(kc)
    q_map, w_map = _q_maps(q, weights, rows)
    launch(
        kernel,
        (schedule_meta.shape[0] - 1, 1, 1),
        [
            ctypes.c_uint32(batch * rows),
            ctypes.c_uint32(aligned),
            ctypes.c_uint32(block_table.stride(0)),
            ctypes.c_void_p(context_lens.data_ptr()),
            ctypes.c_void_p(logits.data_ptr()),
            ctypes.c_void_p(block_table.data_ptr()),
            ctypes.c_void_p(schedule_meta.data_ptr()),
            q_map, kv_map, sf_kv_map, w_map,
        ],
        torch.cuda.current_stream(device).cuda_stream,
    )
    return logits[:, :max_context_len]
