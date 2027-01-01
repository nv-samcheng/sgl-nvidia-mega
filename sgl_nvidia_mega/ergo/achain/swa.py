# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Derived from vLLM (https://github.com/vllm-project/vllm) @ c314ea5e, vllm/models/ergo/nvidia/specialized_decode/swa_attention.py
# (vllm-project/vllm#78632), Apache-2.0. Modifications: separate [slots, 128] K and V caches; cluster kernel only; negative page guard; geometry knobs.
"""Ergo sliding-window verify-decode attention (SM100/103, BF16 KV HND).

Two register-clean CuTeDSL kernels, dispatched by the number of requests:
  - Low concurrency (`<= 8`): cluster-split `m16n8k16`
    (`ErgoSwaKernel`, 1 sub-page/warp, M=1..16) for the lowest latency.
  - High concurrency (`> 8`): single-KV-pass `tcgen05` (`ErgoSwaTcgen05Kernel`,
    TILE=64, 1x BF16 TMA read, zero cluster sync, zero merge kernel), switching
    from 1-CTA/SM (512 TMEM cols, double-buffered S/P) to 2-CTA/SM (256 TMEM
    cols) above one SM wave (`num_reqs > num_sms`).
"""

from functools import cache

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import (
    BFloat16,
    Boolean,
    Float32,
    Int32,
    Int64,
    Uint32,
    Uint64,
    const_expr,
)
from cutlass._mlir.dialects import nvvm
from cutlass.cute.nvgpu import CacheEvictionPriority, CopyG2ROp, CopyUniversalOp
from cutlass.cute.nvgpu.warp import LdMatrix8x8x16bOp, StMatrix8x8x16bOp
from cutlass.cute.runtime import make_fake_stream, make_fake_tensor
from cutlass.experimental.cuda import (
    TensorMap,
    TensorMapFloatOOBFill,
    TensorMapSwizzle,
    create_tensor_map_tiled,
)

from .util import compile_cute, mma_sync

# Both kernels assume 8 query heads per KV head of 128 dims.
HEAD_DIM = 128
HEADS = 8
SUBPAGE = 16  # Cluster-split MMA N-tile sub-page size
WARPS = 5
CHUNK = 16  # BF16 elements per thread per load: 32 B
LOG2E = 1.4426950408889634
NEG_BIG = -1e30
NEG_INF = float("-inf")


def query_groups(query_rows: int) -> int:
    return (query_rows + 1) // 2


def _cluster_supported(window: int, page_slots: int, query_rows: int) -> bool:
    max_subpages = (window + query_rows + SUBPAGE - 1) // SUBPAGE + 1
    return (
        1 <= query_rows <= 16
        and page_slots >= SUBPAGE
        and (page_slots & (page_slots - 1)) == 0
        and max_subpages <= 8 * WARPS
    )


class ErgoSwaKernel:
    """Low-concurrency cluster-split register-resident m16n8k16 SWA kernel."""

    def __init__(self, window: int, page_slots: int, query_rows: int, warps: int = WARPS, cluster: int = HEADS,
                 trig: int = 1) -> None:
        self.warps, self.trig = warps, trig
        assert page_slots >= SUBPAGE and (page_slots & (page_slots - 1)) == 0
        self.window = window
        self.page_slots = page_slots
        self.query_rows = query_rows
        self.head_dim = HEAD_DIM
        self.halves = HEAD_DIM // 64
        self.heads = HEADS
        self.rows = 2 * HEADS
        self.cluster = cluster
        self.rows_per_rank = self.rows // self.cluster
        self.slot = HEAD_DIM + 4
        self.push_bytes = 4 * (HEAD_DIM + 2)
        self.groups = query_groups(query_rows)

    @cute.jit
    def __call__(
        self,
        q: cute.Tensor,
        kc: cute.Tensor,
        vc: cute.Tensor,
        bt: cute.Tensor,
        seq_lens: cute.Tensor,
        out: cute.Tensor,
        scale_log2: Float32,
        stream: cuda.CUstream,
    ) -> None:
        num_reqs = seq_lens.shape[0]
        self.kernel(q, kc, vc, bt, seq_lens, out, scale_log2).launch(
            grid=(num_reqs * (self.cluster * self.groups), 1, 1),
            block=(32 * self.warps, 1, 1),
            cluster=(self.cluster, 1, 1),
            stream=stream,
            use_pdl=True,
            min_blocks_per_mp=1,
        )

    @cute.kernel
    def kernel(
        self,
        q: cute.Tensor,
        kc: cute.Tensor,
        vc: cute.Tensor,
        bt: cute.Tensor,
        seq_lens: cute.Tensor,
        out: cute.Tensor,
        scale_log2: Float32,
    ) -> None:
        tid, _, _ = cute.arch.thread_idx()
        bx, _, _ = cute.arch.block_idx()
        lane = cute.arch.lane_idx()
        warp = cute.arch.warp_idx()
        rank = cute.arch.block_idx_in_cluster()
        c_idx = bx // self.cluster
        b = c_idx // self.groups
        rg = c_idx % self.groups
        g = lane >> 2
        t = lane & 3
        d, halves = self.head_dim, self.halves

        alloc = cutlass.memory.SmemAllocator()
        s_o = alloc.allocate_tensor(
            Float32,
            cute.make_ordered_layout((self.warps, self.rows, self.slot), order=(2, 1, 0)),
            byte_alignment=128,
        )
        s_m = alloc.allocate_tensor(
            Float32, cute.make_ordered_layout((self.warps, self.rows), order=(1, 0)), 16
        )
        s_l = alloc.allocate_tensor(
            Float32, cute.make_ordered_layout((self.warps, self.rows), order=(1, 0)), 16
        )
        s_recv = alloc.allocate_tensor(
            Float32,
            cute.make_ordered_layout(
                (self.rows_per_rank, self.cluster, self.slot), order=(2, 1, 0)
            ),
            byte_alignment=16,
        )
        s_v = alloc.allocate_tensor(
            BFloat16,
            cute.make_ordered_layout((self.warps, 16 * d), order=(1, 0)),
            byte_alignment=128,
        )
        mbar_ptr = alloc.allocate_array(cutlass.Int64, 1, byte_alignment=8)
        if tid == 0:
            cute.arch.mbarrier_init(mbar_ptr, 1)
            cute.arch.mbarrier_init_fence()
        cute.arch.cluster_arrive_relaxed(aligned=True)

        seq_len = seq_lens[b]
        last = (seq_len + SUBPAGE - 1) // SUBPAGE
        first_page = (
            cutlass.max(Int32(0), seq_len - self.query_rows - self.window + 1)
            // SUBPAGE
        )
        tail_page = cutlass.max(Int32(0), seq_len - self.query_rows) // SUBPAGE
        num_pages = cutlass.max(Int32(0), last - first_page)
        gw = rank * self.warps + warp
        pg = first_page + gw
        has_page = gw < num_pages

        n_active = cutlass.min(Int32(self.cluster), (num_pages + self.warps - 1) // self.warps)
        if tid == 0:
            cute.arch.mbarrier_arrive_and_expect_tx(
                mbar_ptr, n_active * (self.rows_per_rank * self.push_bytes)
            )

        subs = self.page_slots // SUBPAGE
        entry = Int32(0)
        if has_page:
            # SGLang marks freed window pages -1; none is inside a live window.
            entry = cutlass.max(bt[b, pg // subs], Int32(0))
        kv_lay = cute.make_layout((CHUNK, 4, halves, 8, 2), stride=(1, CHUNK, 64, d, 8 * d))

        kv_frag = cute.make_rmem_tensor(
            cute.make_layout((CHUNK, halves, 2, 2)), BFloat16
        )
        off = (Int64(entry) * self.page_slots + (pg % subs) * SUBPAGE) * d
        k_src = cute.make_tensor(kc.iterator + cute.assume(off, divby=CHUNK), kv_lay)[None, t, None, g, None]
        v_src = cute.make_tensor(vc.iterator + cute.assume(off, divby=CHUNK), kv_lay)[None, t, None, g, None]
        g2r = cute.make_copy_atom(
            CopyG2ROp(),
            BFloat16,
            num_bits_per_copy=256,
            l1c_evict_priority=CacheEvictionPriority.NO_ALLOCATE,
        )

        if has_page and pg < tail_page:
            cute.copy(g2r, k_src, kv_frag[None, None, 0, None])
            cute.copy(g2r, v_src, kv_frag[None, None, 1, None])

        if const_expr(self.trig == 0):
            cute.arch.griddepcontrol_launch_dependents()
        cute.arch.griddepcontrol_wait()
        if const_expr(self.trig == 1):
            cute.arch.griddepcontrol_launch_dependents()

        if has_page and pg >= tail_page:
            cute.copy(g2r, k_src, kv_frag[None, None, 0, None])
            cute.copy(g2r, v_src, kv_frag[None, None, 1, None])
            for j in cutlass.range_constexpr(2):
                if pg * SUBPAGE + 8 * j + g >= seq_len:
                    kv_frag[None, None, 1, j].fill(0.0)

        # Clamp the second token index for odd query_rows instead of branching:
        # a branch takes enough extra registers to halve occupancy.
        rows = [rg * self.rows + g, rg * self.rows + g + 8]
        q_frag = cute.make_rmem_tensor(cute.make_layout((CHUNK, halves, 2)), BFloat16)
        token0 = b * self.query_rows + 2 * rg
        token_stride = cute.assume(q.layout.stride[0], divby=CHUNK)
        token1 = (
            token0 + Int32(1)
            if const_expr(self.query_rows % 2 == 0)
            else token0 + Int32(2 * rg + 1 < self.query_rows)
        )
        for idx, tok in ((0, token0), (1, token1)):
            q_row = cute.make_tensor(
                q.iterator + cute.assume(tok * token_stride, divby=CHUNK),
                cute.make_layout(
                    (CHUNK, 4, halves, self.heads),
                    stride=(1, CHUNK, 64, d),
                ),
            )[None, t, None, g]
            cute.copy(g2r, q_row, q_frag[None, None, idx])

        lims = [
            cutlass.min(seq_len - 1, seq_len - self.query_rows + rows[i] // 8)
            for i in range(2)
        ]
        lows = [lims[i] - self.window + 1 for i in range(2)]

        o = cute.make_rmem_tensor(cute.make_layout((2, 2, d // 8)), Float32)
        o.fill(0.0)
        row_max = [Float32(NEG_BIG), Float32(NEG_BIG)]
        row_sum = [Float32(0.0), Float32(0.0)]

        if has_page:
            q_a = cute.make_tensor(
                q_frag.iterator,
                cute.make_layout(
                    ((2, 2, 2), 4, halves), stride=((1, CHUNK * halves, 2), 4, CHUNK)
                ),
            )
            s = [[], []]
            qk = cute.make_rmem_tensor(cute.make_layout((4, 2)), Float32)
            for j in cutlass.range_constexpr(2):
                qk.fill(0.0)
                for h in cutlass.range_constexpr(halves):
                    for k in cutlass.range_constexpr(4):
                        k_b = cute.local_tile(kv_frag[None, h, 0, j], (4,), (k,))
                        qk[None, k // 2].store(
                            mma_sync(q_a[None, k, h], k_b, qk[None, k // 2])
                        )
                for e in cutlass.range_constexpr(2):
                    key = pg * SUBPAGE + 2 * t + 8 * j + e
                    for i in cutlass.range_constexpr(2):
                        ok = (key <= lims[i]) & (key >= lows[i])
                        sc = qk[2 * i + e, 0] + qk[2 * i + e, 1]
                        s[i].append(cutlass.select_(ok, sc * scale_log2, NEG_INF))

            p = cute.make_rmem_tensor(cute.make_layout((2, 2, 2)), Float32)
            for i in cutlass.range_constexpr(2):
                mx = s[i][0]
                for idx in cutlass.range_constexpr(1, 4):
                    mx = cute.arch.fmax(mx, s[i][idx])
                for offset in cutlass.range_constexpr(2):
                    mx = cute.arch.fmax(
                        mx, cute.arch.shuffle_sync_bfly(mx, offset=1 << offset)
                    )
                row_max[i] = cute.arch.fmax(row_max[i], mx)
                for idx in cutlass.range_constexpr(4):
                    p[idx % 2, i, idx // 2] = cute.math.exp2(
                        s[i][idx] - row_max[i], fastmath=True
                    )
                    row_sum[i] = row_sum[i] + p[idx % 2, i, idx // 2]

            stsm = cute.make_copy_atom(StMatrix8x8x16bOp(num_matrices=4), BFloat16)
            ldsm = cute.make_copy_atom(
                LdMatrix8x8x16bOp(transpose=True, num_matrices=4), BFloat16
            )
            v_frag = kv_frag[None, None, 1, None]
            vt_frag = cute.make_rmem_tensor(
                cute.make_layout((CHUNK, halves, 2)), BFloat16
            )
            v_flat = cute.flat_divide(v_frag, (8,))
            vt_flat = cute.flat_divide(vt_frag, (8,))
            lane_rows = cute.make_tensor(
                s_v[warp, None].iterator,
                cute.make_layout((8, 32, 4 * halves), stride=(1, 8, 256)),
            )[None, lane, None]
            groups = [
                (k, h, r) for r in range(2) for h in range(halves) for k in range(2)
            ]
            for grp, (k, h, r) in enumerate(groups):
                cute.copy(stsm, v_flat[None, k, h, r], lane_rows[None, grp])
            cute.arch.sync_warp()
            for grp, (k, h, r) in enumerate(groups):
                cute.copy(ldsm, lane_rows[None, grp], vt_flat[None, k, h, r])
            vt_b = cute.make_tensor(
                vt_frag.iterator,
                cute.make_layout(
                    ((2, 2), 8, halves), stride=((1, CHUNK * halves), 2, CHUNK)
                ),
            )

            p_a = p.load().to(BFloat16)
            for n in cutlass.range_constexpr(d // 8):
                o_n = o[None, None, n]
                o_n.store(mma_sync(p_a, vt_b[None, n % 8, n // 8], o_n))

        if rank < n_active:
            for offset in cutlass.range_constexpr(2):
                for i in cutlass.range_constexpr(2):
                    row_sum[i] = row_sum[i] + cute.arch.shuffle_sync_bfly(
                        row_sum[i], offset=1 << offset
                    )
            o5 = cute.make_tensor(o.iterator, cute.make_layout((2, 2, 2, 4, halves)))
            for i in cutlass.range_constexpr(2):
                stash = cute.make_tensor(
                    s_o[warp, g + 8 * i, None].iterator,
                    cute.make_layout((2, 2, 4, 4, halves), stride=(1, 2, 4, 16, 64)),
                )[None, None, None, t, None]
                stash.store(o5[None, i, None, None, None].load())
            if t == 0:
                for i in cutlass.range_constexpr(2):
                    s_m[warp, g + 8 * i] = row_max[i]
                    s_l[warp, g + 8 * i] = row_sum[i]

            cute.arch.barrier()
            cute.arch.cluster_wait()

            if tid < self.rows * 8:
                row = tid // 8
                i8 = tid % 8
                ms = [s_m[w, row] for w in range(self.warps)]
                mx = ms[0]
                for w in cutlass.range_constexpr(1, self.warps):
                    mx = cute.arch.fmax(mx, ms[w])
                chunks = d // 32
                merged = cute.make_rmem_tensor(cute.make_layout((4, chunks)), Float32)
                merged.fill(0.0)
                ls = Float32(0.0)
                for w in cutlass.range_constexpr(self.warps):
                    sc = cute.math.exp2(ms[w] - mx, fastmath=True)
                    ls = sc * s_l[w, row] + ls
                    part = cute.make_tensor(
                        s_o[w, row, None].iterator,
                        cute.make_layout((4, 8, chunks), stride=(1, 4, 32)),
                    )[None, i8, None]
                    merged.store(sc * part.load() + merged.load())
                mergedw = cute.recast_tensor(merged, Int32)
                peer = row % self.cluster
                slot = s_recv[row // self.cluster, rank, None]
                for c in cutlass.range_constexpr(chunks):
                    cute.arch.store_async_dsmem(
                        cute.local_tile(slot, (4,), (i8 + 8 * c,)).iterator,
                        tuple(mergedw[k, c] for k in range(4)),
                        mbar_ptr,
                        peer,
                    )
                if i8 == 0:
                    ml = cute.make_rmem_tensor(cute.make_layout(2), Float32)
                    ml[0] = mx
                    ml[1] = ls
                    mlw = cute.recast_tensor(ml, Int32)
                    cute.arch.store_async_dsmem(
                        cute.local_tile(slot, (2,), (d // 2,)).iterator,
                        (mlw[0], mlw[1]),
                        mbar_ptr,
                        peer,
                    )
        else:
            cute.arch.cluster_wait()

        if warp < self.rows_per_rank:
            cute.arch.mbarrier_wait(mbar_ptr, 0)
            recv = s_recv[warp, None, None]
            m_row = Float32(NEG_BIG)
            for k in range(n_active):
                m_row = cute.arch.fmax(m_row, recv[k, d])
            ls = Float32(0.0)
            row_acc = cute.make_rmem_tensor(cute.make_layout((2, 2)), Float32)
            row_acc.fill(0.0)
            for k in range(n_active):
                sc = cute.math.exp2(recv[k, d] - m_row, fastmath=True)
                ls = sc * recv[k, d + 1] + ls
                part_k = cute.make_tensor(
                    recv[k, None].iterator,
                    cute.make_layout((2, 32, 2), stride=(1, 2, 64)),
                )[None, lane, None]
                row_acc.store(sc * part_k.load() + row_acc.load())
            owned = rg * self.rows + warp * self.cluster + rank
            if owned // 8 < self.query_rows:
                token = b * self.query_rows + owned // 8
                out_row = cute.make_tensor(
                    out[token, None].iterator,
                    cute.make_layout(
                        (2, 32, 2, self.heads),
                        stride=(1, 2, 64, d),
                    ),
                )[None, lane, None, owned % 8]
                inv_ls = cutlass.select_(
                    ls > Float32(0.0), cute.arch.rcp_approx(ls), Float32(0.0)
                )
                out_row.store((row_acc.load() * inv_ls).to(BFloat16))
        if const_expr(self.trig == 2):
            cute.arch.griddepcontrol_launch_dependents()


@cache
def compile_swa(window, page_slots, query_rows, warps=WARPS, cluster=HEADS, trig=1):
    # Every 16-key sub-page of the window needs its own warp.
    need = (window + query_rows + SUBPAGE - 1) // SUBPAGE + 1
    if not _cluster_supported(window, page_slots, query_rows) or warps * cluster < need:
        raise ValueError(f"swa: {warps}x{cluster} warps do not cover {need} sub-pages")
    if 16 % cluster or warps * 32 < 128 or warps < 16 // cluster:
        raise ValueError(f"swa: unsupported geometry {warps}x{cluster}")
    rows = cute.sym_int32()
    width = HEADS * HEAD_DIM
    kc, vc = (make_fake_tensor(BFloat16, (cute.sym_int32(), HEAD_DIM), (HEAD_DIM, 1), assumed_align=32) for _ in range(2))
    return compile_cute(
        ErgoSwaKernel(window, page_slots, query_rows, warps, cluster, trig),
        make_fake_tensor(BFloat16, (rows, width), (width, 1), assumed_align=32),
        kc, vc,
        make_fake_tensor(Int32, (cute.sym_int32(), cute.sym_int32()), (cute.sym_int64(), 1), assumed_align=4),
        make_fake_tensor(Int32, (cute.sym_int32(),), (1,), assumed_align=4),
        make_fake_tensor(BFloat16, (rows, width), (width, 1), assumed_align=16),
        Float32(0.1),
    )


def swa(q, k_cache, v_cache, block_table, seq_lens, out, scale, window=512, page=64, **kw):
    qr = q.shape[0] // seq_lens.shape[0]
    compile_swa(window, page, qr, **kw)(q, k_cache, v_cache, block_table, seq_lens, out, float(scale * LOG2E))
    return out
