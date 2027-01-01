# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Derived from vLLM (https://github.com/vllm-project/vllm) @ c314ea5e, vllm/models/ergo/nvidia/ops/small_m_tcgen05.py
# (vllm-project/vllm#78632, #79498), Apache-2.0. Modifications: mailbox publication removed; trigger and stage knobs;
# the swiglu epilogue rounds gate and up to BF16 first, as the unfused kernels do.
"""SM100/SM103 tcgen05 GEMM for Ergo decode projections, with
optional direct publication into a Lamport mailbox.

The MMA computes (x @ w.T).T per block of 128 weight rows (M, operand A) over a
token tile (N, operand B). A cluster splits K, so every CTA holds partial
sums for the whole tile. They are combined by a reduce-scatter: CTAs own tokens
in round-robin order, every CTA sends each token's partial to its owner over
DSMEM, and each owner sums them in rank order and stores its BF16 rows. The
receive buffer reuses both operand rings after the last MMA.
"""

from functools import cache

import cuda.bindings.driver as cuda_driver
import cutlass
import torch
from cutlass import BFloat16, Float32, Int32, Int64, Uint16, Uint32, const_expr, cute
from cutlass._mlir.dialects import nvvm
from cutlass.cute.runtime import make_fake_tensor
from cutlass.experimental.cuda import TensorMap

from . import _tcgen05
from .qkv import BK, _smem_desc, _tma_g2s_2d, tensor_map
from .util import EVICT_FIRST, EVICT_NORMAL, cdiv, compile_cute, num_compute_units, recast_val, round_up

# Weight rows per CTA (the MMA's M).
BM = 128
# (tp, rank, capacity) of the mailbox the output is published into.
MailboxKey = tuple[int, int, int]


def pick_cfg(m: int, num_blocks: int, sm_count: int) -> tuple[int, int, int]:
    # Both BF16 MMA N and the activation TMA box height top out at 256.
    tiles = cdiv(m, 256)
    mma_n = round_up(cdiv(m, tiles), 8)

    # Use the largest supported cluster that fits in one wave.
    for split_k in (8, 6, 4, 3, 2, 1):
        if num_blocks * tiles * split_k <= sm_count:
            break
    return mma_n, split_k, tiles


class SmallMTcgen05:
    """One cluster per output tile; A = the weight rows, B = the tokens."""

    def __init__(
        self,
        mma_n: int,
        split_k: int,
        tiles: int,
        mailbox: MailboxKey | None,
        early: bool | None = None,
        max_stages: int = 99,
        swiglu: bool = False,
    ):
        self.early, self.max_stages, self.swiglu = early, max_stages, swiglu
        # A swiglu block holds 64 gate rows, then the up rows they pair with.
        self.w_boxes = 2 if swiglu else 1
        self.tiles = tiles
        self.mma_n, self.split_k, self.mailbox = mma_n, split_k, mailbox

    @cute.jit
    def __call__(
        self,
        x: cute.Tensor,
        w: cute.Tensor,
        out: cute.Tensor | None,
        mailbox: tuple | None,
        stream: cuda_driver.CUstream,
    ) -> None:
        m = x.shape[0]
        n, k = w.shape
        tm_w = tensor_map(w.iterator.toint(), k, n, BM // self.w_boxes)
        # For multiple tiles TMA zero-fills the tail of the last box.
        box_rows = m if const_expr(self.tiles == 1) else self.mma_n
        tm_x = tensor_map(x.iterator.toint(), k, m, box_rows)
        self.kernel(tm_w, tm_x, m, n, k, out, mailbox).launch(
            grid=(n // BM * self.split_k, self.tiles, 1),
            block=(8 * 32, 1, 1),
            cluster=(self.split_k, 1, 1),
            stream=stream,
            use_pdl=True,
        )

    @cute.kernel
    def kernel(
        self,
        tm_w: cutlass.GridConstant[TensorMap],
        tm_x: cutlass.GridConstant[TensorMap],
        m: Int32,
        n: cutlass.Constexpr[int],
        k: cutlass.Constexpr[int],
        g_out: cute.Tensor | None,
        mailbox: tuple | None,
    ):
        split_k = self.split_k
        mma_n = self.mma_n
        # Tokens are owned round-robin, one at a time; padded columns too.
        max_owned_tokens = cdiv(mma_n, split_k)
        # One K step of BF16 operands: the weight rows and the token tile.
        W_STAGE_BYTES = BM * BK * 2
        X_STAGE_BYTES = mma_n * BK * 2
        # Fill shared memory, keeping 2 KiB for barriers and alignment.
        stages = min(self.max_stages, (227 - 2) * 1024 // (W_STAGE_BYTES + X_STAGE_BYTES))
        # tcgen05.alloc takes a power of two of at least 32 columns.
        TMEM_COLS = max(32, 1 << (mma_n - 1).bit_length())

        # Warps 0-3 drain TMEM; the next three load W, load X and issue the MMAs;
        # the last waits on the preceding kernel, triggers the dependents and
        # reads the mailbox stage. Every warp runs the epilogue.
        DRAIN_WARPS = 4
        WARP_LOAD_W = DRAIN_WARPS
        WARP_LOAD_X = WARP_LOAD_W + 1
        WARP_MMA = WARP_LOAD_X + 1
        # Triggering dependents early only pays off for narrow tiles.
        early_pdl = (self.swiglu or mma_n <= 16) if self.early is None else self.early
        WARP_PDL = WARP_MMA + 1
        NUM_WARPS = WARP_PDL + 1
        BAR_DRAIN = 1  # drain warps are done with TMEM
        BAR_TMEM_ALLOC = 2  # warp 0 allocated TMEM for the MMA warp

        tidx, _, _ = cute.arch.thread_idx()
        bidx, tile, _ = cute.arch.block_idx()
        warp = cute.arch.warp_idx()
        lane = cute.arch.lane_idx()
        rank = cute.arch.block_idx_in_cluster()
        block = bidx // split_k

        base_k, rem_k = divmod(k // BK, split_k)
        k_begin = rank * base_k + cutlass.min(rank, Int32(rem_k))
        k_steps = Int32(base_k) + Int32(rank < Int32(rem_k))
        first = Int32(0)
        rows = m
        box_rows = m
        if const_expr(self.tiles > 1):
            first = tile * mma_n
            box_rows = Int32(mma_n)
            rows = cutlass.min(m - first, box_rows)
        owned_tokens = (rows + split_k - 1 - rank) // split_k

        smem = cutlass.memory.SmemAllocator()
        # The receive tensor overlays both operand rings after the last MMA.
        RING_BYTES = stages * (W_STAGE_BYTES + X_STAGE_BYTES)
        assert split_k * max_owned_tokens * BM * 4 <= RING_BYTES
        s_ring = smem.allocate_tensor(Float32, cute.make_layout(RING_BYTES // 4), 1024)
        s_partials = cute.make_tensor(
            s_ring.iterator, cute.make_layout((BM, max_owned_tokens, split_k))
        )
        s_w_addr = Int32(s_ring.iterator.toint())
        s_x_addr = s_w_addr + stages * W_STAGE_BYTES

        bars = smem.allocate_array(Int64, 2 * stages + 2, byte_alignment=8)
        # One multicast address, or one unicast address per token owner.
        destinations = 1
        if const_expr(mailbox is not None):
            assert mailbox is not None
            destinations = len(mailbox) - 1
        s_stage_base = smem.allocate_tensor(Int64, cute.make_layout(destinations), 8)
        taddr = smem.allocate_tensor(Int32, cute.make_layout(1), 4)
        tma_full, tma_empty = bars, bars + stages
        tmem_full, recv_bar = tma_empty + stages, tma_empty + stages + 1

        if warp == 0:
            with cute.arch.elect_one():
                for s in cutlass.range_constexpr(stages):
                    # The W and X loaders both arrive on a stage's full barrier.
                    cute.arch.mbarrier_init(tma_full + s, 2)
                    cute.arch.mbarrier_init(tma_empty + s, 1)
                cute.arch.mbarrier_init(tmem_full, 1)
                cute.arch.mbarrier_init(recv_bar, 1)
                # Peers arrive on recv_bar, so publish the inits cluster-wide.
                cute.arch.mbarrier_init_fence()
                # Every peer sends all mma_n columns, unfilled token rows included.
                cute.arch.mbarrier_arrive_and_expect_tx(
                    recv_bar,
                    (mma_n + split_k - 1 - rank) // split_k * split_k * BM * 4,
                )
        elif warp == 1:
            with cute.arch.elect_one():
                nvvm.prefetch(tm_w.get_ptr().ir_value(), tensormap=True)
                nvvm.prefetch(tm_x.get_ptr().ir_value(), tensormap=True)

        cute.arch.sync_threads()

        if warp == WARP_LOAD_W:
            tmap_ptr = tm_w.get_ptr().toint()
            stage = Int32(0)
            parity = Int32(1)
            for i in cutlass.range(k_steps, unroll=1):
                cute.arch.mbarrier_wait(tma_empty + stage, parity)
                with cute.arch.elect_one():
                    bar = tma_full + stage
                    cute.arch.mbarrier_arrive_and_expect_tx(bar, Int32(W_STAGE_BYTES))
                    for box in cutlass.range_constexpr(self.w_boxes):
                        _tma_g2s_2d(
                            s_w_addr + stage * W_STAGE_BYTES + box * (W_STAGE_BYTES // self.w_boxes),
                            tmap_ptr,
                            (k_begin + i) * BK,
                            block * (BM // self.w_boxes) + box * (n // self.w_boxes),
                            bar,
                            Int64(EVICT_FIRST),
                        )
                stage = (stage + 1) % stages
                if stage == 0:
                    parity ^= 1

        elif warp == WARP_LOAD_X:
            cute.arch.griddepcontrol_wait()
            # Every block's CTAs read the same token tile, so keep it in L2.
            tmap_ptr = tm_x.get_ptr().toint()
            stage = Int32(0)
            parity = Int32(1)
            for i in cutlass.range(k_steps, unroll=1):
                cute.arch.mbarrier_wait(tma_empty + stage, parity)
                with cute.arch.elect_one():
                    bar = tma_full + stage
                    cute.arch.mbarrier_arrive_and_expect_tx(bar, box_rows * BK * 2)
                    _tma_g2s_2d(
                        s_x_addr + stage * X_STAGE_BYTES,
                        tmap_ptr,
                        (k_begin + i) * BK,
                        first,
                        bar,
                        Int64(EVICT_NORMAL),
                    )
                stage = (stage + 1) % stages
                if stage == 0:
                    parity ^= 1

        elif warp == WARP_MMA:
            cute.arch.barrier(barrier_id=BAR_TMEM_ALLOC, number_of_threads=2 * 32)
            _tcgen05.fence_after_thread_sync()
            tmem_base = taddr[0]
            desc_hi = Uint32(_tcgen05.make_sdesc_128B_swizzle(0) >> 32)
            # SwapAB: M = the weight rows, N = tokens.
            instr_desc = _tcgen05.make_bf16_idesc(BM, mma_n)
            # Only the descriptors' low word (start address >> 4, below 2^14 in
            # shared memory) varies, so keep their arithmetic 32-bit.
            w_start = Uint32(s_w_addr) >> 4
            x_start = Uint32(s_x_addr) >> 4
            stage = Int32(0)
            parity = Int32(0)
            for i in cutlass.range(k_steps, unroll=1):
                # Build the descriptors before the wait so only MMAs follow it;
                # LLVM would otherwise sink them past the wait loop. 16 BF16
                # columns of a K step are 32 bytes = 2 descriptor units.
                a_start = w_start + Uint32(stage) * (W_STAGE_BYTES >> 4)
                b_start = x_start + Uint32(stage) * (X_STAGE_BYTES >> 4)
                a_descs = [
                    _smem_desc(desc_hi, a_start + 2 * k_sub)
                    for k_sub in range(BK // 16)
                ]
                b_descs = [
                    _smem_desc(desc_hi, b_start + 2 * k_sub)
                    for k_sub in range(BK // 16)
                ]
                cute.arch.mbarrier_wait(tma_full + stage, parity)
                _tcgen05.fence_after_thread_sync()
                for k_sub in cutlass.range_constexpr(BK // 16):
                    _tcgen05.mma_f16(
                        tmem_base,
                        a_descs[k_sub],
                        b_descs[k_sub],
                        instr_desc,
                        i > 0 or k_sub > 0,
                        1,
                    )
                _tcgen05.commit(tma_empty + stage)
                wrap = stage + 1 == stages
                stage = cutlass.select_(wrap, Int32(0), stage + 1)
                parity = cutlass.select_(wrap, parity ^ 1, parity)
            _tcgen05.commit(tmem_full)

        elif warp == WARP_PDL:
            # The preceding boundary advances the mailbox stage.
            cute.arch.griddepcontrol_wait()
            if const_expr(early_pdl):
                cute.arch.griddepcontrol_launch_dependents()

        elif warp < DRAIN_WARPS:
            cute.arch.griddepcontrol_wait()
            if warp == 0:
                cute.arch.alloc_tmem(TMEM_COLS, taddr.iterator)
                # No further allocations. A dependent CTA can now start.
                cute.arch.relinquish_tmem_alloc_permit()
                _tcgen05.fence_before_thread_sync()
                cute.arch.barrier(barrier_id=BAR_TMEM_ALLOC, number_of_threads=2 * 32)
            cute.arch.mbarrier_wait(tmem_full, Int32(0))
            _tcgen05.fence_after_thread_sync()

        cute.arch.sync_threads()
        # Every CTA's MMAs are done (its rings are free for partials) and its recv
        # barrier is armed.
        cute.arch.cluster_arrive_relaxed()
        cute.arch.cluster_wait()

        if warp < DRAIN_WARPS:
            tmem_base = taddr[0]
            # Scatter single tokens chunk by chunk (each eight-column chunk
            # reaches every owner).
            for col in cutlass.range_constexpr(0, mma_n, 8):
                tmem_vals = _tcgen05.ld(warp * 32, tmem_base + col, "32x32b", 8)
                _tcgen05.wait_ld()
                for token in cutlass.range_constexpr(col, col + 8):
                    dst = cute.local_tile(
                        s_partials[None, token // split_k, rank], (1,), (tidx,)
                    )
                    cute.arch.store_async_dsmem(
                        dst.iterator,
                        recast_val(tmem_vals[token - col], Int32),
                        recv_bar,
                        token % split_k,
                    )

            _tcgen05.fence_before_thread_sync()
            cute.arch.barrier(barrier_id=BAR_DRAIN, number_of_threads=DRAIN_WARPS * 32)
            if warp == 0:
                _tcgen05.fence_after_thread_sync()
                cute.arch.dealloc_tmem(
                    cute.make_ptr(Float32, tmem_base, cute.AddressSpace.tmem),
                    TMEM_COLS,
                )

        # Peers st.async into our smem, so a CTA-scope wait suffices; cluster scope
        # would only add an L1 invalidate (CCTL.IVALL).
        cute.arch.mbarrier_wait(recv_bar, 0)
        cute.arch.cluster_arrive_relaxed()

        # Reduce: sum the owned tokens' partials in rank order. Two rows per warp
        # give each lane a full 16-byte store.
        s_rows = cute.logical_divide(s_partials, (8, None, None))
        vecs = 16 // self.w_boxes
        warp_rows = 32 // vecs
        col = block * (8 * vecs) + 8 * (lane % vecs)
        for group in cutlass.range(
            warp_rows * warp, owned_tokens, warp_rows * NUM_WARPS
        ):
            row = group + lane // vecs
            if row < owned_tokens:
                vec = (None, lane % vecs)
                acc = s_rows[vec, row, 0].load()
                for r in cutlass.range_constexpr(1, split_k):
                    acc = acc + s_rows[vec, row, r].load()
                if const_expr(self.swiglu):
                    vec = (None, lane % vecs + vecs)
                    up = s_rows[vec, row, 0].load()
                    for r in cutlass.range_constexpr(1, split_k):
                        up = up + s_rows[vec, row, r].load()
                    g = cute.make_rmem_tensor((8,), Float32)
                    u = cute.make_rmem_tensor((8,), Float32)
                    g.store(acc.to(BFloat16).to(Float32))
                    u.store(up.to(BFloat16).to(Float32))
                    for e in cutlass.range_constexpr(8):
                        ex = cute.math.exp2(g[e] * Float32(-1.4426950408889634), fastmath=True)
                        g[e] = g[e] * cute.arch.rcp_approx(ex + Float32(1.0)) * u[e]
                    acc = g.load()
                values = acc.to(BFloat16)
                token = first + rank + row * split_k
                if const_expr(g_out is not None):
                    dst = cute.domain_offset((token, col), g_out)
                    cute.arch.store(
                        dst.iterator,
                        values,
                        level1_eviction_priority="evict_no_allocate",
                    )

        # All incoming stores completed before arrival.
        cute.arch.cluster_wait()
        if const_expr(not early_pdl):  # noqa: SIM102
            if warp == WARP_PDL:
                cute.arch.griddepcontrol_launch_dependents()


@cache
def compile_gemm(cfg, n, k, early=None, max_stages=99, swiglu=False):
    m = cute.sym_int32()
    o = n // 2 if swiglu else n
    x = make_fake_tensor(BFloat16, (m, k), (k, 1), assumed_align=16)
    w = make_fake_tensor(BFloat16, (n, k), (k, 1), assumed_align=16)
    out = make_fake_tensor(BFloat16, (m, o), (o, 1), assumed_align=16)
    return compile_cute(SmallMTcgen05(*cfg, None, early, max_stages, swiglu), x, w, out, None)


def default_cfg(m, n=8192):
    return pick_cfg(m, n // BM, num_compute_units(torch.cuda.current_device()))


def gemm(x, w, out, cfg=None, early=None, max_stages=99, swiglu=False):
    n, k = w.shape
    compile_gemm(cfg or default_cfg(x.shape[0], n), n, k, early, max_stages, swiglu)(x, w, out, None)
    return out
