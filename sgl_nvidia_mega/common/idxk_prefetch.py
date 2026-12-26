# SPDX-License-Identifier: Apache-2.0
"""H87: L2 prefetch of a DSA layer's live pooled index-K pages, from the device block table.

At batch 1 and long context the DSA indexer's paged-MQA logits (deep_gemm ``fp8_paged_mqa_logits``)
read the request's whole pooled index K (13.5 MB per layer at 400k) from a cold L2: the KDA layers
in between stream far more than L2 holds. Standalone the cold-L2 logits lose 2.2 / 3.15 / 3.75 us
per call at 192k / 400k / 576k (notes/h85-dsa-shard.md).

``IdxkPrefetcher.issue`` launches, on a side stream that waits only for the work already queued
on the current stream, a small kernel that walks the request's 64-token page table (the same
table the indexer reads), maps every 4th entry to its pooled page (``page // kpool``, as
``build_pooled_page_table_64``) and issues L2 prefetches of those pages' bytes (FP8 keys + fp32
scales, ``page_bytes`` each). The kernel only issues prefetches: it reads the page table and
seq lens, writes nothing, and moves no data into registers, so every result is bit-identical with
it on or off. Launched without PDL; graph-capturable (stable pointer arguments).

Modes: ``pl2`` (``prefetch.global.L2`` per 128-B line), ``pl2last`` (``::evict_last``),
``bulk`` (``cp.async.bulk.prefetch.L2`` per page), ``ld`` / ``ldlast`` (real 16-B loads into a
never-stored register sink, L2 evict_normal / evict_last).
"""

from __future__ import annotations

import ctypes
import functools
from typing import Optional

import torch

THREADS = 256
MODES = {"pl2": 0, "pl2last": 1, "bulk": 2, "ld": 3, "ldlast": 4}

SOURCE = r"""
typedef unsigned long long u64;
// One warp per pooled page (no 64-bit divisions in the loop): lane l takes lines l, l+32, ... of the page.
extern "C" __global__ void __launch_bounds__(256) idxk_l2_prefetch(
    const int* __restrict__ pt, long long pt_req_stride, int pt_cols,
    const int* __restrict__ seqlens, long long sl_req_stride,
    u64 base, long long num_pages, int page_bytes, int kpool, int tok_per_page,
    int mode, int max_pages, unsigned int* __restrict__ sink)
{
    const int b = blockIdx.y;
    const int L = seqlens[(long long)b * sl_req_stride];
    if (L <= 0) return;
    const int span = tok_per_page * kpool;  // tokens per pooled page
    int npg = (L + span - 1) / span;
    const int maxj = (pt_cols + kpool - 1) / kpool;
    if (npg > maxj) npg = maxj;
    int j0 = 0;
    if (max_pages > 0 && npg > max_pages) j0 = npg - max_pages;  // keep the newest pages
    const int* row = pt + (long long)b * pt_req_stride;
    const int lane = threadIdx.x & 31;
    const int gw = (int)((blockIdx.x * blockDim.x + threadIdx.x) >> 5);
    const int nw = (int)((gridDim.x * blockDim.x) >> 5);
    const int lpp = (page_bytes + 127) >> 7;
    unsigned int acc = 0;
    u64 pol;
    asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol));
    for (int j = j0 + gw; j < npg; j += nw) {
        const int tp = __ldg(row + (long long)kpool * j);
        if (tp < 0) continue;
        const long long pid = (long long)(tp / kpool);
        if (pid >= num_pages) continue;
        const u64 p = base + (u64)pid * (u64)page_bytes;
        if (mode == 0) {
            for (int l = lane; l < lpp; l += 32) asm volatile("prefetch.global.L2 [%0];" :: "l"(p + ((u64)l << 7)));
        } else if (mode == 1) {
            for (int l = lane; l < lpp; l += 32) asm volatile("prefetch.global.L2::evict_last [%0];" :: "l"(p + ((u64)l << 7)));
        } else if (mode == 2) {
            if (lane == 0) {
                const unsigned int sz = (unsigned int)(page_bytes & ~15);
                asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(p), "r"(sz) : "memory");
            }
        } else {
            // real loads (3 = evict_normal, 4 = evict_last), 16 B per lane per step, folded into a never-stored sink
#pragma unroll 4
            for (int o = lane * 16; o + 16 <= page_bytes; o += 512) {
                unsigned int v0, v1, v2, v3;
                if (mode == 3) {
                    asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
                                 : "=r"(v0), "=r"(v1), "=r"(v2), "=r"(v3) : "l"(p + o));
                } else {
                    asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
                                 : "=r"(v0), "=r"(v1), "=r"(v2), "=r"(v3) : "l"(p + o), "l"(pol));
                }
                acc ^= v0 ^ v1 ^ v2 ^ v3;
            }
        }
    }
    if (acc == 0x9e3779b9u && sink != 0) sink[0] = acc;  // keeps the loads alive; never true in practice
}
"""


@functools.lru_cache(maxsize=None)
def _kernel(device_index: int):
    from sgl_nvidia_mega.common import jit

    device = torch.device("cuda", device_index)
    with torch.cuda.device(device):
        torch.zeros(1, device=device)
        major, minor = torch.cuda.get_device_capability(device)
        cubin = jit.compile_source(SOURCE, "idxk_l2_prefetch", f"sm_{major}{minor}a", ("-std=c++17",))
        return jit.load(cubin, "idxk_l2_prefetch", (THREADS, 1, 1), 0)


def precompile(device_index: Optional[int] = None) -> None:
    _kernel(torch.cuda.current_device() if device_index is None else device_index)


def launch(page_table: torch.Tensor, seqlens: torch.Tensor, bs: int, buf: torch.Tensor,
           stream: Optional[torch.cuda.Stream] = None, mode: str = "pl2", ctas: int = 32,
           kpool: int = 4, tok_per_page: int = 64, max_pages: int = 0) -> None:
    """Prefetch the pooled index-K pages of requests 0..bs-1 (page table rows / seq lens strided
    evenly over the requests, so a verify table with one row per draft token is walked once)."""
    from sgl_nvidia_mega.common import jit

    assert page_table.dtype == torch.int32 and seqlens.dtype == torch.int32
    assert page_table.dim() == 2 and page_table.stride(1) == 1
    assert buf.dim() == 2 and buf.is_contiguous()
    if bs <= 0:
        return
    rows_per_req = max(1, page_table.shape[0] // bs)
    sl_per_req = max(1, seqlens.shape[0] // bs)
    bs = min(bs, page_table.shape[0], seqlens.shape[0])
    stream = stream if stream is not None else torch.cuda.current_stream()
    dev = stream.device.index if stream.device.index is not None else torch.cuda.current_device()
    kernel = _kernel(dev)
    page_bytes = buf.shape[1] * buf.element_size()
    args = [
        ctypes.c_uint64(page_table.data_ptr()), ctypes.c_longlong(rows_per_req * page_table.stride(0)),
        ctypes.c_int(page_table.shape[1]),
        ctypes.c_uint64(seqlens.data_ptr()), ctypes.c_longlong(sl_per_req * seqlens.stride(0)),
        ctypes.c_uint64(buf.data_ptr()), ctypes.c_longlong(buf.shape[0]), ctypes.c_int(page_bytes),
        ctypes.c_int(kpool), ctypes.c_int(tok_per_page), ctypes.c_int(MODES[mode]), ctypes.c_int(max_pages), ctypes.c_uint64(0),
    ]
    params = (ctypes.c_void_p * len(args))(*[ctypes.addressof(a) for a in args])
    cu = jit.driver()
    jit.check(
        cu.cuLaunchKernel(kernel.function, int(ctas), int(bs), 1, THREADS, 1, 1, 0,
                          cu.CUstream(stream.cuda_stream), ctypes.addressof(params), 0),
        "cuLaunchKernel(idxk_l2_prefetch)",
    )


class IdxkPrefetcher:
    """Side stream that waits for the current stream, prefetches, and is joined lazily."""

    def __init__(self, device: torch.device, mode: str = "pl2", ctas: int = 32, max_pages: int = 0):
        self.stream = torch.cuda.Stream(device=device)
        self.mode = mode
        self.ctas = ctas
        self.max_pages = max_pages
        self.pending = False
        self.issued = 0

    def issue(self, page_table, seqlens, bs, buf, kpool=4, tok_per_page=64) -> None:
        cur = torch.cuda.current_stream()
        self.stream.wait_stream(cur)
        launch(page_table, seqlens, bs, buf, self.stream, self.mode, self.ctas, kpool, tok_per_page,
               self.max_pages)
        self.pending = True
        self.issued += 1

    def join(self) -> None:
        if self.pending:
            torch.cuda.current_stream().wait_stream(self.stream)
            self.pending = False
