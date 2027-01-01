# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ergo's fused sublayer collectives and residual norms.

With a replicated residual, each rank multicasts BF16 partial rows into
Lamport mailboxes `[3, tp, capacity, H]`. The o-proj has one
part. MoE with EP has two, one for routed experts and one for the shared
expert. The consumer (grid `(m, 8)`, clusters of 8
CTAs of 128 threads, 8 columns per thread) polls every rank's fragments,
sums them in rank order in FP32 and rounds once to BF16, re-arms the slots,
then per row in FP32:

    shared = bf16(shared / sqrt(mean(shared**2) + eps) * shared_scale)
    branch = bf16(branch + shared)                       # two parts only
    branch = branch * rsqrt(mean(branch**2) + eps) * post_weight
    stream = branch_coef * branch + residual_coef * stream  # in place
    out = bf16(stream * rsqrt(mean(stream**2) + eps) * next_weight)

All weights are FP32. Not bitwise the stock path: the stock all-reduce sums
in its own order, and the gated add is fused differently.

The MoE boundary's routed partial is finalized and published by its own
launch first (`publish_kernel`): per token, the sum over this rank's
routes of `weight * bf16(route * rsqrt(mean(route**2) + eps) * expert_norm[slot])`
(the stock `fused_post_expert_finalize` with `round_routes`), multicast into
this rank's slot. Every partial is thus published by a kernel that waits on
no other rank and runs before the boundary on its rank, so the boundary's
clusters need not be co-resident: a grid of any size makes progress.

With TP experts, rank `t % tp` owns token t. Each rank sends the owner eight
route partials and one shared partial. The owner sums each in rank order
in FP32 and rounds once to BF16, then computes in FP32:

    routed = bf16(sum_k weight_k * route_k * rsqrt(mean(route_k**2) + eps)
                  * expert_norm[id_k])               # FlashInfer's TP finalize
    branch = bf16(routed + shared), shared normed as above

With a replicated residual the owner multicasts `branch`. With a sharded
residual, o-proj sends partials to the same token owners as MoE. Both
boundaries apply the norms and residual update on the owner, then gather
the normalized BF16 rows. Only the owned FP32 rows are live. In each
rank's slot, row 2 * (token // tp) holds an o-proj partial or a requested
aux snapshot. The next row holds the normalized output.
With EP, each rank sends its local routed sum and shared partial to the
owner. Their slots must stay separate from the gather so the multicast
cannot overwrite a slower rank's unread inputs.
Send, reduce and combine use separate grids. Each rank finishes sending
before it polls, so waiters cannot block senders.

Route and branch share three mailbox stages. Every batch includes token
zero. Consuming it at step k+1 requires every rank to have sent at k+1,
so all ranks have finished reading k before anyone can send k+2.
"""

import functools
import os

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as cu_utils
import torch
import torch.distributed as dist
from cutlass import BFloat16, Float32, Int32, Int64, Uint32, const_expr
from cutlass._mlir import ir
from cutlass._mlir.dialects import llvm
from cutlass.cute.runtime import make_fake_compact_tensor
from cutlass.cutlass_dsl import T, dsl_user_op

from sgl_nvidia_mega.ergo.wtx.v.cute_utils import recast_val
from sgl_nvidia_mega.ergo.wtx.v.models.muse_spark.nvidia.specialized_decode.cutedsl.common.host import (
    assert_not_capturing,
)
from sgl_nvidia_mega.ergo.wtx.v.models.muse_spark.nvidia.specialized_decode.cutedsl.common.mailbox import (
    SPIN_TIMEOUT_NS,
    LamportMailbox,
    poll,
    poll_at,
    rearm,
    spin_deadline,
)
from sgl_nvidia_mega.ergo.wtx.v.models.muse_spark.nvidia.specialized_decode.cutedsl.common.policy import (
    FP32_ADDS,
)
from sgl_nvidia_mega.ergo.wtx.v.models.muse_spark.nvidia.specialized_decode.cutedsl.common.primitives import (
    ACTIVE_STAGE,
    _asm,
    _f32_op,
    add_rn,
    bf16x2_to_f32x2,
    div_full_f32,
    fma_rn,
    mul_rn,
    pack_bf16x2_rn,
    pack_bf16x8_rn,
    regs,
    rsqrt_approx_f32,
    store_global_u32x2,
    LAMPORT_GENERATIONS,
    NEXT_STAGE,
    bf16x8_to_packed_u32x4,
    current_cu_stream,
    fragment_has_negative_zero,
    load_bf16x8_as_f32,
    load_f32x8,
    load_global_u32x4,
    load_volatile_u32,
    make_fake_dynamic_compact_tensor,
    map_shared_to_peer,
    packed_u32x4_to_bf16x8,
    sanitize_negative_zero_u32x4,
    stmc_bf16x8,
    store_f32x8,
    store_global_u32,
    store_global_u32x4,
    store_lamport_sentinel_u32x4,
    store_shared_cluster_f32,
    to_cute,
    to_cute_dynamic,
)
from sgl_nvidia_mega.ergo.wtx.v.models.muse_spark.nvidia.specialized_decode.cutedsl.oproj import (
    all_reduce_dual_norm,
)
from sgl_nvidia_mega.ergo.wtx.v.utils.math_utils import cdiv, round_up

H = 8192
INV_H = 1.0 / H
VEC_BF16 = 8
THREADS = 128
CLUSTER_N = H // (THREADS * VEC_BF16)
NWARPS = THREADS // 32
NSLOT = CLUSTER_N * NWARPS
assert NSLOT == 32  # One warp reduces all the warp sums for a row.

TOP_K = 8
# Combine splits the eight routes and the shared row across three groups.
TP_PARTS = TOP_K + 1
GROUPS = 3
GROUP_PARTS = TP_PARTS // GROUPS


# ---- g23: FP32 route partials and MegaMoE / SGLang numerics ----
RW = 2 * H  # route mailbox row width in BF16 units (H FP32)
RTHREADS = 256
SENT32 = 0xFFFFFFFF


@dsl_user_op
def _u32x4_to_f32x4(packed, *, loc=None, ip=None):
    v = llvm.bitcast(ir.VectorType.get([4], T.f32(), loc=loc), packed.ir_value(loc=loc, ip=ip), loc=loc, ip=ip)
    return cute.TensorSSA(v, 4, Float32)


@dsl_user_op
def _dirty32(packed, *, loc=None, ip=None) -> Uint32:
    return Uint32(_asm(
        T.i32(), [packed[i].ir_value(loc=loc, ip=ip) for i in range(4)],
        "{\n\t.reg .u32 m;\n\tmax.u32 m, $1, $2;\n\tmax.u32 $0, $3, $4;\n\tmax.u32 $0, $0, m;\n\t}",
        "=r,r,r,r,r", side_effects=False, loc=loc, ip=ip))


@dsl_user_op
def _sqrt_approx(a: Float32, *, loc=None, ip=None) -> Float32:
    return _f32_op("sqrt.approx.f32 $0, $1;", "=f,f", (a,), loc, ip)


@cute.jit
def _fetch32(values, i: cutlass.Constexpr[int], pointer):
    got = load_global_u32x4(pointer, volatile=True)
    for k in cutlass.range_constexpr(4):
        values[i, k] = got[k]
    dirty = Uint32(0)
    if _dirty32(got) == Uint32(SENT32):
        dirty = Uint32(1 << i)
    return dirty


@cute.jit
def _poll32(base, stride: Int64, count: cutlass.Constexpr[int], frags: cutlass.Constexpr[int], timeout_ns: cutlass.Constexpr[int]):
    n = count * frags
    values = cute.make_rmem_tensor(cute.make_layout((n, 4)), Uint32)
    pending = Uint32(0)
    for i in cutlass.range_constexpr(n):
        pending = pending | _fetch32(values, i, base + (Int64(i % count) * stride + 8 * (i // count)))
    deadline = Int64(0)
    while pending != Uint32(0):
        deadline = spin_deadline(deadline, timeout_ns)
        again = Uint32(0)
        for i in cutlass.range_constexpr(n):
            if ((pending >> Uint32(i)) & Uint32(1)) != Uint32(0):
                again = again | _fetch32(values, i, base + (Int64(i % count) * stride + 8 * (i // count)))
        pending = again
    return values


def _route_rows(live):
    """Rows per sender block: the FP32 partials, then room for the BF16 sums."""
    return live + (live + 1) // 2


def _ssa(v):
    f = cute.make_rmem_tensor(cute.make_layout((len(v),)), Float32)
    for i in range(len(v)):
        f[i] = v[i]
    return f.load()


def _factor(total, eps):
    return rsqrt_approx_f32(add_rn(div_full_f32(total, Float32(H)), eps))


@cute.jit
def sum_squares(x, buf, mbar, index: cutlass.Constexpr):
    # Each warp sends its partial to the same slot in every CTA.
    lane = cute.arch.lane_idx()
    slot = cute.arch.block_idx_in_cluster() * NWARPS + cute.arch.warp_idx()
    partial = cute.arch.warp_reduction_sum((x * x).reduce(cute.ReductionOp.ADD, 0.0, 0))
    sums = buf + index * NSLOT
    ready = mbar + index
    if cute.arch.thread_idx()[0] == 0:
        cute.arch.mbarrier_arrive_and_expect_tx(ready, NSLOT * 4)
    if lane < CLUSTER_N:
        cute.arch.store_async_dsmem(
            sums + slot, recast_val(partial, Int32), ready, lane
        )
    cute.arch.mbarrier_wait(ready, 0)
    return cute.arch.warp_reduction_sum(cute.arch.load(sums + lane, Float32))


@cute.jit
def dual_norm(buf, mbar, branch, residual, post_w, branch_c, residual_c, next_w, eps):
    post_sum = sum_squares(branch, buf, mbar, 0)
    r = _factor(post_sum, eps)
    b, pw, bc, rc, rs, nw = regs(branch), regs(post_w), regs(branch_c), regs(residual_c), regs(residual), regs(next_w)
    rs = [fma_rn(bc[i], mul_rn(mul_rn(b[i], r), pw[i]), mul_rn(rc[i], rs[i])) for i in range(8)]
    residual = _ssa(rs)
    next_sum = sum_squares(residual, buf, mbar, 1)
    r2 = _factor(next_sum, eps)
    return residual, pack_bf16x8_rn([mul_rn(mul_rn(rs[i], r2), nw[i]) for i in range(8)]).load()


@cute.jit
def route_squares(values, squares, first_part, rank, warp, lane):
    # All CTAs must have entered before we write their shared memory.
    cute.arch.cluster_wait()
    for j in cutlass.range_constexpr(GROUP_PARTS):
        x = values[j, None].load()
        square = (x * x).reduce(cute.ReductionOp.ADD, 0.0, 0)
        square = cute.arch.warp_reduction_sum(square)
        if lane < CLUSTER_N:
            slot = (first_part + j) * NSLOT + rank * NWARPS + warp % NWARPS
            peer = cute.arch.map_dsmem_ptr(squares + slot, lane)
            cute.arch.inline_ptx(
                "st.shared::cluster.f32 [{$r0}], {$r1};",
                read_only_args=[peer.ir_value(), square],
            )
    cute.arch.cluster_arrive()


@cute.jit
def combine_routes(values, scales, weights, shared_w, squares, handoff, eps, shared_eps, first_part, group, thread, lane, raw: cutlass.Constexpr[bool] = False):
    """MegaMoE combine: acc = fma(bf16(y * gain), w * rsqrt(ssq / H + eps), acc).
    Then SGLang's branch = bf16(bf16(acc) + bf16(shared / rms * sw))."""
    acc = cute.make_rmem_tensor(cute.make_layout((VEC_BF16,)), Float32)
    acc.fill(0.0)
    sh = cute.make_rmem_tensor(cute.make_layout((VEC_BF16,)), Float32)
    sh.fill(0.0)
    for j in cutlass.range_constexpr(GROUP_PARTS):
        base = squares + (first_part + j) * NSLOT
        total = cute.arch.warp_reduction_sum(cute.arch.load(base + lane, Float32))
        if first_part + j < TOP_K:
            f = mul_rn(weights[j], rsqrt_approx_f32(add_rn(mul_rn(total, Float32(INV_H)), eps)))
            for q in cutlass.range_constexpr(4):
                g0, g1 = bf16x2_to_f32x2(pack_bf16x2_rn(mul_rn(values[j, 2 * q], scales[j, 2 * q]), mul_rn(values[j, 2 * q + 1], scales[j, 2 * q + 1])))
                acc[2 * q] = fma_rn(g0, f, acc[2 * q])
                acc[2 * q + 1] = fma_rn(g1, f, acc[2 * q + 1])
        elif const_expr(raw):
            for i in cutlass.range_constexpr(VEC_BF16):
                sh[i] = values[j, i]
        else:
            rms = _sqrt_approx(add_rn(div_full_f32(total, Float32(H)), shared_eps))
            for q in cutlass.range_constexpr(4):
                s0, s1 = bf16x2_to_f32x2(pack_bf16x2_rn(
                    mul_rn(div_full_f32(values[j, 2 * q], rms), shared_w[2 * q]), mul_rn(div_full_f32(values[j, 2 * q + 1], rms), shared_w[2 * q + 1])))
                sh[2 * q] = s0
                sh[2 * q + 1] = s1
    if group > 0:
        slot = ((group - 1) * THREADS + thread) * VEC_BF16
        for i in cutlass.range_constexpr(VEC_BF16):
            cute.arch.store((handoff + (slot + i)).llvm_ptr, acc[i])
    if group == GROUPS - 1:
        slot = ((GROUPS - 1) * THREADS + thread) * VEC_BF16
        for i in cutlass.range_constexpr(VEC_BF16):
            cute.arch.store((handoff + (slot + i)).llvm_ptr, sh[i])
    cute.arch.barrier()
    out = cute.make_rmem_tensor(cute.make_layout((4,)), Uint32)
    out.fill(Uint32(0))
    out2 = cute.make_rmem_tensor(cute.make_layout((4,)), Uint32)
    out2.fill(Uint32(0))
    if group == 0:
        for g in cutlass.range_constexpr(GROUPS - 1):
            slot = (g * THREADS + thread) * VEC_BF16
            for i in cutlass.range_constexpr(VEC_BF16):
                acc[i] = add_rn(acc[i], cute.arch.load((handoff + (slot + i)).llvm_ptr, Float32))
        slot = ((GROUPS - 1) * THREADS + thread) * VEC_BF16
        for q in cutlass.range_constexpr(4):
            s0 = cute.arch.load((handoff + (slot + 2 * q)).llvm_ptr, Float32)
            s1 = cute.arch.load((handoff + (slot + 2 * q + 1)).llvm_ptr, Float32)
            if const_expr(raw):
                out[q] = pack_bf16x2_rn(acc[2 * q], acc[2 * q + 1])
                out2[q] = pack_bf16x2_rn(s0, s1)
            else:
                r0, r1 = bf16x2_to_f32x2(pack_bf16x2_rn(acc[2 * q], acc[2 * q + 1]))
                out[q] = pack_bf16x2_rn(add_rn(r0, s0), add_rn(r1, s1))
    return out.load(), out2.load()


ROUNDS = 3  # EP also normalizes the shared expert.
SMEM_BYTES = ROUNDS * (8 + NSLOT * 4)
# The MoE boundary's route sums of squares [TOP_K, NSLOT].
FINALIZE_SMEM_BYTES = TOP_K * NSLOT * 4


class _ErgoBoundaryKernel:
    def __init__(
        self,
        *,
        tp: int,
        rank: int,
        capacity: int,
        parts: int,
        tp_experts: bool,
        eps: float,
        expert_eps: float,
        timeout_ns: int,
    ) -> None:
        self.tp, self.rank, self.capacity, self.parts = tp, rank, capacity, parts
        self.tp_experts = tp_experts
        self.raw = False
        # Route mailbox rows per rank: the parts of the tokens one rank owns.
        self.live_rows = cdiv(capacity, tp) * TP_PARTS
        self.route_rows = _route_rows(self.live_rows)
        self.gather_threads = THREADS if parts == 2 else 512
        # EP receives routed and shared rows after the two gather slots.
        self.ep_offset = 2 * cdiv(capacity, tp)
        self.eps, self.expert_eps, self.timeout_ns = eps, expert_eps, timeout_ns

    @cute.jit
    def consume(
        self,
        mailbox: cute.Tensor,
        stage_state: cute.Tensor,
        shared_mailbox: cute.Tensor,
        shared_stage_state: cute.Tensor,
        stream_rows: cute.Tensor,
        post_weight: cute.Tensor,
        branch_coef: cute.Tensor,
        residual_coef: cute.Tensor,
        next_weight: cute.Tensor,
        shared_scale: cute.Tensor,
        out: cute.Tensor,
        scatter: tuple | None,
        m: Int32,
        stream: cuda.CUstream,
    ) -> None:
        rows = m
        if const_expr(scatter is not None):
            assert scatter is not None
            rows = cute.ceil_div(m - scatter[0], self.tp)
        self.consume_kernel(
            mailbox,
            stage_state,
            shared_mailbox,
            shared_stage_state,
            stream_rows,
            post_weight,
            branch_coef,
            residual_coef,
            next_weight,
            shared_scale,
            out,
            scatter,
        ).launch(
            grid=(rows, CLUSTER_N, 1),
            block=(THREADS, 1, 1),
            cluster=(1, CLUSTER_N, 1),
            smem=SMEM_BYTES,
            stream=stream,
            use_pdl=True,
        )

        if const_expr(scatter is not None):
            assert scatter is not None
            self.gather(mailbox, stage_state, out, scatter[2], m, stream)

    @cute.jit
    def slot(self, stage: Uint32, r: int | Int32, token: Int32, column: Int64) -> Int64:
        """Element offset of rank `r`'s fragment `column` of row `token`."""
        return (
            (Int64(stage) * self.tp + Int64(r)) * self.capacity + Int64(token)
        ) * H + column

    @cute.kernel
    def consume_kernel(
        self,
        mailbox: cute.Tensor,
        stage_state: cute.Tensor,
        shared_mailbox: cute.Tensor,
        shared_stage_state: cute.Tensor,
        stream_rows: cute.Tensor,
        post_weight: cute.Tensor,
        branch_coef: cute.Tensor,
        residual_coef: cute.Tensor,
        next_weight: cute.Tensor,
        shared_scale: cute.Tensor,
        out: cute.Tensor,
        scatter: tuple | None,
    ) -> None:
        tp, parts = self.tp, self.parts
        ep_scatter = const_expr(scatter is not None and parts == 2)
        mailboxes = (mailbox, shared_mailbox)
        stage_states = (stage_state, shared_stage_state)
        # TP experts: the owner's finished branch row alone.
        polled = (0,) if const_expr(self.tp_experts) else tuple(range(parts))
        tidx, _, _ = cute.arch.thread_idx()
        row, cy, _ = cute.arch.block_idx()
        token = row
        inbox = (row, row)
        if const_expr(scatter is not None):
            assert scatter is not None
            token = row * tp + scatter[0]
            if const_expr(ep_scatter):
                first = self.ep_offset + 2 * row
                inbox = (first, first + 1)
            else:
                inbox = (2 * row,)
        smem = cu_utils.SmemAllocator()
        mbar = smem.allocate_array(cutlass.Int64, num_elems=ROUNDS)
        buf = smem.allocate_array(Float32, num_elems=ROUNDS * NSLOT)
        fragment = cy * THREADS + tidx
        column = Int64(fragment) * VEC_BF16
        row_element = Int64(token) * H + column

        # Weights do not change between calls: load before the PDL wait.
        post_w = load_f32x8(post_weight, column)
        branch_c = load_f32x8(branch_coef, column)
        residual_c = load_f32x8(residual_coef, column)
        next_w = load_f32x8(next_weight, column)
        scale = post_w
        if const_expr(parts == 2 and not self.tp_experts):
            scale = load_f32x8(shared_scale, column)
        if tidx == 0:
            for i in cutlass.range_constexpr(ROUNDS):
                cute.arch.mbarrier_init(mbar + i, 1)
        cute.arch.mbarrier_init_fence()
        cute.arch.cluster_arrive_relaxed()

        cute.arch.griddepcontrol_wait()
        # The next kernel may start its weight loads now; it reads our outputs
        # only after its own wait (for our completion).
        cute.arch.griddepcontrol_launch_dependents()
        residual = load_f32x8(stream_rows, row_element)

        # The EP scatter sends both parts through one mailbox.
        active = (0,) if const_expr(ep_scatter) else polled
        stages = [
            load_volatile_u32(stage_states[p].iterator + ACTIVE_STAGE) for p in active
        ]
        if const_expr(ep_scatter):
            stages = (stages[0], stages[0])
        if const_expr(self.tp_experts):
            src = self.slot(stages[0], token % tp, token, column)
            owned = mailbox.iterator + src
            packed = cute.make_rmem_tensor(cute.make_layout((4,)), Uint32)
            deadline = Int64(0)
            # Always true; a runtime value keeps the poll a device loop.
            dirty = fragment >= Int32(0)
            while dirty:
                got = load_global_u32x4(owned, volatile=True)
                dirty = fragment_has_negative_zero(got)
                for w in cutlass.range_constexpr(4):
                    packed[w] = got[w]
                if dirty:
                    deadline = spin_deadline(deadline, self.timeout_ns)
            branch = packed_u32x4_to_bf16x8(packed.load()).to(Float32)
        else:
            packed = cute.make_rmem_tensor(cute.make_layout((parts, tp, 4)), Uint32)
            packed.fill(Uint32(0))
            deadline = Int64(0)
            # Always true; a runtime value keeps the poll a device loop.
            dirty = fragment >= Int32(0)
            while dirty:
                dirty = False
                for p in polled:
                    for r in cutlass.range_constexpr(tp):
                        src = self.slot(stages[p], r, inbox[p], column)
                        ptr = mailboxes[p].iterator + src
                        got = load_global_u32x4(ptr, volatile=True)
                        dirty = dirty | fragment_has_negative_zero(got)
                        for w in cutlass.range_constexpr(4):
                            packed[p, r, w] = got[w]
                if dirty:
                    deadline = spin_deadline(deadline, self.timeout_ns)
        if row == 0 and fragment == 0:
            for p in active:
                store_global_u32(
                    stage_states[p].iterator + NEXT_STAGE,
                    (stages[p] + Uint32(1)) % Uint32(LAMPORT_GENERATIONS),
                )
        if const_expr(self.tp_experts):
            store_lamport_sentinel_u32x4(Int64(owned.toint()))
        else:
            sums = [
                all_reduce_dual_norm.rank_order_sum(
                    packed[p, None, None], tp, FP32_ADDS, self.capacity, False
                )
                .load()
                .to(BFloat16)
                .to(Float32)
                for p in polled
            ]
            branch, shared = sums[0], sums[-1]
            for p in polled:
                for r in cutlass.range_constexpr(tp):
                    src = self.slot(stages[p], r, inbox[p], column)
                    store_lamport_sentinel_u32x4(
                        Int64((mailboxes[p].iterator + src).toint())
                    )

        cute.arch.cluster_wait()
        eps = Float32(self.eps)
        if const_expr(parts == 2 and not self.tp_experts):
            shared_sum = sum_squares(shared, buf, mbar, 2)
            rms = cute.math.sqrt(shared_sum * INV_H + eps)
            shared = (shared / rms * scale).to(BFloat16).to(Float32)
            branch = (branch + shared).to(BFloat16).to(Float32)
        residual, result = dual_norm(
            buf, mbar, branch, residual, post_w, branch_c, residual_c, next_w, eps
        )
        # No CTA may exit while a peer still reads its shared memory.
        cute.arch.cluster_arrive()
        cute.arch.cluster_wait()
        store_f32x8(stream_rows, row_element, residual)
        if const_expr(scatter is None):
            store_global_u32x4(Int64((out.iterator + row_element).toint()), result)
        else:
            assert scatter is not None
            owner, multicast, aux = scatter
            dst = self.slot(stages[0], owner, 2 * row + 1, column)
            if const_expr(aux is not None):
                snapshot = residual.to(BFloat16).bitcast(Uint32)
                stmc_bf16x8(
                    multicast + (dst - H) * 2, sanitize_negative_zero_u32x4(snapshot)
                )
            stmc_bf16x8(multicast + dst * 2, sanitize_negative_zero_u32x4(result))

    @cute.jit
    def gather(
        self,
        mailbox: cute.Tensor,
        stage_state: cute.Tensor,
        out: cute.Tensor,
        aux: cute.Tensor | None,
        m: Int32,
        stream: cuda.CUstream,
    ) -> None:
        self.gather_kernel(mailbox, stage_state, out, aux).launch(
            grid=(H // (VEC_BF16 * self.gather_threads), m, 1),
            block=(self.gather_threads, 1, 1),
            stream=stream,
            use_pdl=True,
        )

    @cute.kernel
    def gather_kernel(
        self,
        mailbox: cute.Tensor,
        stage_state: cute.Tensor,
        out: cute.Tensor,
        aux: cute.Tensor | None,
    ) -> None:
        cy, token, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        column = Int64(cy * self.gather_threads + tid) * VEC_BF16
        dst = Int64(token) * H + column
        # Let QKV prefetch weights. Poll only once all local owners have sent.
        if const_expr(self.parts == 2):
            cute.arch.griddepcontrol_launch_dependents()
        cute.arch.griddepcontrol_wait()
        stage = load_volatile_u32(stage_state.iterator + ACTIVE_STAGE)
        if const_expr(self.parts == 1):
            cute.arch.griddepcontrol_launch_dependents()
        elif self.tp_experts and token == 0 and cy == 0 and tid == 0:
            store_global_u32(
                stage_state.iterator + NEXT_STAGE,
                (stage + Uint32(1)) % Uint32(LAMPORT_GENERATIONS),
            )
        row = 2 * (token // self.tp) + 1
        src = mailbox.iterator + self.slot(stage, token % self.tp, row, column)
        if const_expr(aux is not None):
            assert aux is not None
            aux_src = src + (-H)
            snapshot = poll_at(aux_src, (0,), self.timeout_ns)
            rearm(aux_src)
            store_global_u32x4(
                Int64((aux.iterator + dst).toint()), snapshot[0, None].load()
            )
        values = poll_at(src, (0,), self.timeout_ns)
        rearm(src)
        store_global_u32x4(Int64((out.iterator + dst).toint()), values[0, None].load())

    @cute.jit
    def publish(
        self,
        routes: cute.Tensor,
        permuted_idx: cute.Tensor,
        topk_ids: cute.Tensor,
        topk_weights: cute.Tensor,
        norm_scale: cute.Tensor,
        stage_state: cute.Tensor,
        multicast: Int64,
        local_offset: Int32,
        num_local: Int32,
        scatter: tuple | None,
        sharded: tuple | None,
        m: Int32,
        stream: cuda.CUstream,
    ) -> None:
        self.publish_kernel(
            routes,
            permuted_idx,
            topk_ids,
            topk_weights,
            norm_scale,
            stage_state,
            multicast,
            local_offset,
            num_local,
            scatter,
        ).launch(
            grid=(m, CLUSTER_N, 1),
            block=(THREADS, 1, 1),
            cluster=(1, CLUSTER_N, 1),
            smem=FINALIZE_SMEM_BYTES,
            stream=stream,
            use_pdl=True,
        )

        if const_expr(sharded is not None):
            assert sharded is not None
            shared_scale, outputs = sharded
            residual, norms, mailbox, out, aux = outputs
            self.consume(
                mailbox,
                stage_state,
                mailbox,
                stage_state,
                residual,
                *norms,
                shared_scale,
                out,
                (Int32(self.rank), multicast, aux),
                m,
                stream,
            )

    @cute.kernel
    def publish_kernel(
        self,
        routes: cute.Tensor,
        permuted_idx: cute.Tensor,
        topk_ids: cute.Tensor,
        topk_weights: cute.Tensor,
        norm_scale: cute.Tensor,
        stage_state: cute.Tensor,
        multicast: Int64,
        local_offset: Int32,
        num_local: Int32,
        scatter: tuple | None,
    ) -> None:
        """Normalize the local experts and combine their weighted outputs.
        Multicast the result or send it and the shared partial to the owner.
        Each cluster exchanges 32 warp sums per route through shared memory."""
        tidx, _, _ = cute.arch.thread_idx()
        token, cy, _ = cute.arch.block_idx()
        smem = cu_utils.SmemAllocator()
        squares = smem.allocate_array(Float32, num_elems=TOP_K * NSLOT)
        column = Int64(cy * THREADS + tidx) * VEC_BF16
        lane = cute.arch.lane_idx()
        warp = cute.arch.warp_idx()
        rank = cute.arch.block_idx_in_cluster()
        cute.arch.cluster_arrive_relaxed()
        cute.arch.griddepcontrol_wait()
        # The boundary may start its weight loads; it reads the mailbox only
        # after its own wait (for our completion).
        cute.arch.griddepcontrol_launch_dependents()
        cute.arch.cluster_wait()
        values = cute.make_rmem_tensor(cute.make_layout((TOP_K, VEC_BF16)), Float32)
        scales = cute.make_rmem_tensor(cute.make_layout((TOP_K, VEC_BF16)), Float32)
        rows = cute.make_rmem_tensor(cute.make_layout((TOP_K,)), Int32)
        slots = cute.make_rmem_tensor(cute.make_layout((TOP_K,)), Int32)
        route_weights = cute.make_rmem_tensor(cute.make_layout((TOP_K,)), Float32)
        # Every load is issued before the first exchange: the routes' indices,
        # then their rows, norm scales and weights.
        for k in cutlass.range_constexpr(TOP_K):
            route = Int64(token) * TOP_K + k
            rows[k] = permuted_idx[route]
            slots[k] = topk_ids[route] - local_offset
            route_weights[k] = topk_weights[route]
        for k in cutlass.range_constexpr(TOP_K):
            slot = slots[k]
            if rows[k] < 0 or Uint32(slot) >= Uint32(num_local):
                slot = Int32(-1)
            slots[k] = slot
            if slot >= 0:
                values[k, None].store(
                    load_bf16x8_as_f32(routes, Int64(rows[k]) * H + column)
                )
                scales[k, None].store(load_f32x8(norm_scale, Int64(slot) * H + column))
        for k in cutlass.range_constexpr(TOP_K):
            if slots[k] >= 0:
                x = values[k, None].load()
                square = (x * x).reduce(cute.ReductionOp.ADD, 0.0, 0)
                square = cute.arch.warp_reduction_sum(square)
                if lane < CLUSTER_N:
                    peer = map_shared_to_peer(
                        squares + (k * NSLOT + rank * NWARPS + warp), lane
                    )
                    store_shared_cluster_f32(peer, square)
        cute.arch.cluster_arrive()
        cute.arch.cluster_wait()
        acc = cute.make_rmem_tensor(cute.make_layout((VEC_BF16,)), Float32)
        acc.fill(0.0)
        eps = Float32(self.expert_eps)
        for k in cutlass.range_constexpr(TOP_K):
            if slots[k] >= 0:
                square = cute.arch.load(squares + (k * NSLOT + lane), Float32)
                total = cute.arch.warp_reduction_sum(square)
                y = values[k, None].load() * cute.math.rsqrt(total * INV_H + eps)
                y = (y * scales[k, None].load()).to(BFloat16).to(Float32)
                acc.store(acc.load() + y * route_weights[k])
        stage = load_volatile_u32(stage_state.iterator + NEXT_STAGE)
        result = sanitize_negative_zero_u32x4(acc.load().to(BFloat16).bitcast(Uint32))
        if const_expr(scatter is not None):
            assert scatter is not None
            shared, peers = scatter
            peer = Int64(0)
            for r in cutlass.range_constexpr(self.tp):
                if token % self.tp == Int32(r):
                    peer = peers[r]
            row = self.ep_offset + 2 * (token // self.tp)
            dst = peer + self.slot(stage, self.rank, row, column) * 2
            mine = load_global_u32x4(shared.iterator + Int64(token) * H + column)
            store_global_u32x4(dst, result)
            store_global_u32x4(dst + 2 * H, sanitize_negative_zero_u32x4(mine))
        else:
            element = self.slot(stage, self.rank, token, column)
            stmc_bf16x8(multicast + element * 2, result)

        if token == 0 and cy == 0 and tidx == 0:
            store_global_u32(stage_state.iterator + ACTIVE_STAGE, stage)

    @cute.jit
    def tp_send(
        self,
        routes: cute.Tensor | None,
        permuted_idx: cute.Tensor,
        topk_ids: cute.Tensor,
        shared: cute.Tensor,
        peer_slots: tuple[Int64, ...],
        stage_state: cute.Tensor,
        m: Int32,
        stream: cuda.CUstream,
    ) -> None:
        self.tp_send_kernel(
            routes,
            permuted_idx,
            topk_ids,
            shared,
            peer_slots,
            stage_state,
        ).launch(
            grid=(CLUSTER_N, 1 if const_expr(routes is None) else TP_PARTS, m),
            block=(THREADS, 1, 1),
            stream=stream,
            use_pdl=True,
        )

    @cute.jit
    def tp_finish(
        self,
        permuted_idx: cute.Tensor,
        topk_ids: cute.Tensor,
        topk_weights: cute.Tensor,
        norm_scale: cute.Tensor,
        shared_scale: cute.Tensor,
        route_mailbox: cute.Tensor,
        stage_state: cute.Tensor,
        multicast: Int64,
        tp_rank: Int32,
        sharded: tuple | None,
        m: Int32,
        stream: cuda.CUstream,
    ) -> None:
        # Ranks with no tokens still participate in the PDL chain.
        owned = cute.ceil_div(cutlass.max(Int32(1), m - tp_rank), self.tp)
        self.tp_reduce_kernel(
            route_mailbox,
            stage_state,
            tp_rank,
            m,
            topk_ids,
        ).launch(
            grid=(TP_PARTS, CLUSTER_N, owned),
            block=(RTHREADS, 1, 1),
            stream=stream,
            use_pdl=True,
        )
        smem = TP_PARTS * NSLOT * 4 + GROUPS * THREADS * VEC_BF16 * 4
        if const_expr(sharded is not None):
            smem += SMEM_BYTES
        self.tp_combine_kernel(
            permuted_idx,
            topk_ids,
            topk_weights,
            norm_scale,
            shared_scale,
            route_mailbox,
            stage_state,
            multicast,
            tp_rank,
            sharded,
            m,
        ).launch(
            grid=(owned, CLUSTER_N, 1),
            block=(GROUPS * THREADS, 1, 1),
            cluster=(1, CLUSTER_N, 1),
            smem=smem,
            stream=stream,
            use_pdl=True,
        )
        if const_expr(sharded is not None):
            assert sharded is not None
            _, _, mailbox, out, aux = sharded
            self.gather(mailbox, stage_state, out, aux, m, stream)

    @cute.kernel
    def tp_send_kernel(
        self,
        routes: cute.Tensor | None,
        permuted_idx: cute.Tensor,
        topk_ids: cute.Tensor,
        shared: cute.Tensor,
        peer_slots: tuple[Int64, ...],
        stage_state: cute.Tensor,
    ) -> None:
        tid, _, _ = cute.arch.thread_idx()
        cy, part, token = cute.arch.block_idx()
        column = Int64(cy * THREADS + tid) * VEC_BF16
        owner = token % self.tp
        part_row = Int64(token // self.tp) * TP_PARTS + Int64(part)
        peer = Int64(0)
        for r in cutlass.range_constexpr(self.tp):
            if owner == Int32(r):
                peer = peer_slots[r]
        if const_expr(routes is None):
            # The reducer skips masked routes itself.
            missing = Int32(0)
        else:
            # Routing is ready before FC2. Wait only for the partials.
            assert routes is not None
            route = Int64(token) * TOP_K + cutlass.min(part, TOP_K - 1)
            row = permuted_idx[route]
            valid = Int32((topk_ids[route] >= 0) & (row >= 0) & (part < TOP_K))
            routed_ptr = routes.iterator + Int64(cutlass.max(row, 0)) * H + column
        shared_ptr = shared.iterator + Int64(token) * H + column
        cute.arch.griddepcontrol_wait()
        stage = load_volatile_u32(stage_state.iterator + NEXT_STAGE)
        slot = (Int64(stage) * self.tp * self.route_rows + part_row) * RW
        dst = peer + 2 * slot
        if const_expr(routes is None):
            mine = load_global_u32x4(shared_ptr)
            store_global_u32x4(dst + 2 * TOP_K * RW + 2 * column, sanitize_negative_zero_u32x4(mine))
            if missing != 0:
                for k in cutlass.range_constexpr(TOP_K):
                    if (missing & Int32(1 << k)) != 0:
                        store_global_u32x4(dst + 2 * k * RW + 4 * column, (Uint32(0),) * 4)
                        store_global_u32x4(dst + 2 * k * RW + 4 * column + 16, (Uint32(0),) * 4)
        else:
            # Diagnostic path: BF16 rows widened to FP32.
            if part == TOP_K:
                store_global_u32x4(dst + 2 * column, sanitize_negative_zero_u32x4(load_global_u32x4(shared_ptr)))
            else:
                wide = packed_u32x4_to_bf16x8(load_global_u32x4(routed_ptr, valid)).to(Float32).bitcast(Uint32)
                w8 = cute.make_rmem_tensor(cute.make_layout((8,)), Uint32)
                w8.store(wide)
                store_global_u32x4(dst + 4 * column, (w8[0], w8[1], w8[2], w8[3]))
                store_global_u32x4(dst + 4 * column + 16, (w8[4], w8[5], w8[6], w8[7]))
        cute.arch.griddepcontrol_launch_dependents()
        if token == 0 and part == 0 and cy == 0 and tid == 0:
            store_global_u32(stage_state.iterator + ACTIVE_STAGE, stage)

    @cute.kernel
    def tp_reduce_kernel(
        self,
        route_mailbox: cute.Tensor,
        stage_state: cute.Tensor,
        tp_rank: Int32,
        m: Int32,
        topk_ids: cute.Tensor,
    ) -> None:
        tid, _, _ = cute.arch.thread_idx()
        part, cy, group_idx = cute.arch.block_idx()
        per = H // (CLUSTER_N * RTHREADS)  # columns per thread
        column = Int64(cy * RTHREADS + tid) * per
        token = group_idx * self.tp + tp_rank
        part_row = Int64(group_idx) * TP_PARTS + Int64(part)
        stage = Int64(load_volatile_u32(stage_state.iterator + NEXT_STAGE))
        slot = (stage * self.tp * self.route_rows + part_row) * RW
        cute.arch.griddepcontrol_wait()
        cute.arch.griddepcontrol_launch_dependents()
        if token < m:
            stride = Int64(self.route_rows * RW)
            local = Int64((route_mailbox.iterator + (tp_rank * stride + self.live_rows * RW + part_row * H + column)).toint())
            live = Int32(0)
            if part < TOP_K:
                live = topk_ids[Int64(token) * TOP_K + part]
            if (part < TOP_K) & (live < 0):
                # Masked route: nobody sends partials for it.
                store_global_u32x2(local, (Uint32(0), Uint32(0)))
            elif part < TOP_K:
                base = route_mailbox.iterator + (slot + 2 * column)
                got = _poll32(base, stride, self.tp, per // 4, self.timeout_ns)
                for f in cutlass.range_constexpr(per // 4):
                    total = cute.make_rmem_tensor(cute.make_layout((4,)), Float32)
                    total.fill(0.0)
                    for r in cutlass.range_constexpr(self.tp):
                        # Another group may fill this rank's own sender slot next time.
                        store_global_u32x4(Int64((base + (r * stride + 8 * f)).toint()), (Uint32(SENT32),) * 4)
                        total.store(total.load() + _u32x4_to_f32x4(got[f * self.tp + r, None].load()))
                    store_global_u32x2(local + 8 * f, (pack_bf16x2_rn(total[0], total[1]), pack_bf16x2_rn(total[2], total[3])))
            elif tid % (8 // per) == 0:
                base16 = route_mailbox.iterator + (slot + column)
                got16 = poll(base16, stride, self.tp, self.timeout_ns)
                total16 = cute.make_rmem_tensor(cute.make_layout((VEC_BF16,)), Float32)
                total16.fill(0.0)
                for r in cutlass.range_constexpr(self.tp):
                    if tp_rank != Int32(r):
                        rearm(base16 + r * stride)
                    total16.store(total16.load() + packed_u32x4_to_bf16x8(got16[r, None].load()).to(Float32))
                store_global_u32x4(local, bf16x8_to_packed_u32x4(total16.load().to(BFloat16)))

    @cute.kernel
    def tp_combine_kernel(
        self,
        permuted_idx: cute.Tensor,
        topk_ids: cute.Tensor,
        topk_weights: cute.Tensor,
        norm_scale: cute.Tensor,
        shared_scale: cute.Tensor,
        route_mailbox: cute.Tensor,
        stage_state: cute.Tensor,
        multicast: Int64,
        tp_rank: Int32,
        sharded: tuple | None,
        m: Int32,
    ) -> None:
        tp = self.tp
        tidx, _, _ = cute.arch.thread_idx()
        group_idx, cy, _ = cute.arch.block_idx()
        token = group_idx * tp + tp_rank
        if token < m:
            smem = cu_utils.SmemAllocator()
            if const_expr(sharded is not None):
                mbar = smem.allocate_array(Int64, num_elems=ROUNDS)
                buf = smem.allocate_array(Float32, num_elems=ROUNDS * NSLOT)
                if tidx == 0:
                    cute.arch.mbarrier_init(mbar, 1)
                    cute.arch.mbarrier_init(mbar + 1, 1)
                cute.arch.mbarrier_init_fence()
            squares = smem.allocate_array(Float32, num_elems=TP_PARTS * NSLOT)
            handoff = smem.allocate_array(
                Float32, num_elems=GROUPS * THREADS * VEC_BF16
            )
            warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
            group = warp // NWARPS
            thread = tidx % THREADS
            column = Int64(cy * THREADS + thread) * VEC_BF16
            lane = cute.arch.lane_idx()
            rank = cute.arch.block_idx_in_cluster()
            first_part = group * GROUP_PARTS
            # Immutable during publish, so prefetch before the PDL wait.
            if const_expr(sharded is not None):
                assert sharded is not None
                stream_rows, norms, _, _, aux = sharded
                stream_pos = Int64(token) * H + column
                residual = load_f32x8(stream_rows, stream_pos)
                post_w, branch_c, residual_c, next_w = [
                    load_f32x8(w, column) for w in norms
                ]
            shared_w = cute.make_rmem_tensor(cute.make_layout((VEC_BF16,)), Float32)
            shared_w.store(load_f32x8(shared_scale, column))
            cute.arch.cluster_arrive_relaxed()
            weights = cute.make_rmem_tensor(cute.make_layout((GROUP_PARTS,)), Float32)
            scales = cute.make_rmem_tensor(
                cute.make_layout((GROUP_PARTS, VEC_BF16)), Float32
            )
            for j in cutlass.range_constexpr(GROUP_PARTS):
                route = Int64(token) * TOP_K + cutlass.min(first_part + j, TOP_K - 1)
                expert = topk_ids[route]
                weights[j] = Float32(0.0)
                if (expert >= 0) & (permuted_idx[route] >= 0):
                    weights[j] = topk_weights[route]
                scales[j, None].store(
                    load_f32x8(norm_scale, Int64(cutlass.max(expert, 0)) * H + column)
                )

            cute.arch.griddepcontrol_wait()
            cute.arch.griddepcontrol_launch_dependents()
            first = Int64(group_idx) * TP_PARTS + Int64(first_part)
            values = cute.make_rmem_tensor(
                cute.make_layout((GROUP_PARTS, VEC_BF16)), Float32
            )
            for j in cutlass.range_constexpr(GROUP_PARTS):
                pos = tp_rank * self.route_rows * RW + self.live_rows * RW + (first + j) * H + column
                ptr = route_mailbox.iterator + pos
                values[j, None].store(
                    packed_u32x4_to_bf16x8(load_global_u32x4(ptr)).to(Float32)
                )
            route_squares(values, squares, first_part, rank, warp, lane)
            cute.arch.cluster_wait()
            result, result2 = combine_routes(
                values,
                scales,
                weights,
                shared_w,
                squares,
                handoff,
                Float32(self.expert_eps),
                Float32(self.eps),
                first_part,
                group,
                thread,
                lane,
                self.raw,
            )
            if group == 0:
                stage = load_volatile_u32(stage_state.iterator + NEXT_STAGE)
                if const_expr(sharded is not None):
                    updated, packed = dual_norm(
                        buf,
                        mbar,
                        packed_u32x4_to_bf16x8(result).to(Float32),
                        residual,
                        post_w,
                        branch_c,
                        residual_c,
                        next_w,
                        Float32(self.eps),
                    )
                    store_f32x8(stream_rows, stream_pos, updated)
                    element = self.slot(stage, tp_rank, 2 * group_idx + 1, column)
                    if const_expr(aux is not None):
                        snapshot = bf16x8_to_packed_u32x4(updated.to(BFloat16))
                        stmc_bf16x8(
                            multicast + (element - H) * 2,
                            sanitize_negative_zero_u32x4(snapshot),
                        )
                else:
                    element = self.slot(stage, tp_rank, token, column)
                    packed = result
                    if const_expr(self.raw):
                        other = self.slot(stage, (tp_rank + 1) % tp, token, column)
                        stmc_bf16x8(multicast + other * 2, sanitize_negative_zero_u32x4(result2))
                stmc_bf16x8(
                    multicast + element * 2, sanitize_negative_zero_u32x4(packed)
                )
            if const_expr(sharded is not None):
                # All groups stay resident until peer norm reads finish.
                cute.arch.cluster_arrive()
                cute.arch.cluster_wait()
        else:
            cute.arch.griddepcontrol_wait()
            cute.arch.griddepcontrol_launch_dependents()


@functools.cache
def _compile_tp_send(tp: int, capacity: int):
    """Compile the senders with FlashInfer rows and, for persistent MoE, without."""
    assert_not_capturing("the Ergo boundary")
    kernel = _ErgoBoundaryKernel(
        tp=tp,
        rank=0,
        capacity=capacity,
        parts=2,
        tp_experts=True,
        eps=0.0,
        expert_eps=0.0,
        timeout_ns=SPIN_TIMEOUT_NS,
    )
    rows = make_fake_dynamic_compact_tensor(BFloat16, alignment=16, divisibility=H)
    index = make_fake_dynamic_compact_tensor(Int32, alignment=4, divisibility=TOP_K)
    return tuple(
        cute.compile(
            kernel.tp_send,
            routes,
            index,
            index,
            rows,
            tuple(Int64(0) for _ in range(tp)),
            make_fake_compact_tensor(Int32, (2,), assumed_align=4),
            Int32(capacity),
            current_cu_stream(),
        )
        for routes in (rows, None)
    )


@functools.cache
def _compile(
    tp: int,
    rank: int,
    capacity: int,
    parts: int,
    tp_experts: bool,
    eps: float,
    expert_eps: float,
    mailbox_numel: int,
    local_experts: int,
    route_numel: int,
    sharded: bool,
    save_aux: bool = False,
):
    """Compile the consumer and, for MoE, the TP or EP publisher."""
    assert_not_capturing("the Ergo boundary")
    kernel = _ErgoBoundaryKernel(
        tp=tp,
        rank=rank,
        capacity=capacity,
        parts=parts,
        tp_experts=tp_experts,
        eps=eps,
        expert_eps=expert_eps,
        timeout_ns=SPIN_TIMEOUT_NS,
    )
    vector = make_fake_compact_tensor(Float32, (H,), assumed_align=32)
    mailbox = make_fake_compact_tensor(BFloat16, (mailbox_numel,), assumed_align=16)
    stage = make_fake_compact_tensor(Int32, (2,), assumed_align=4)
    rows = make_fake_dynamic_compact_tensor(BFloat16, alignment=16, divisibility=H)
    residual = make_fake_dynamic_compact_tensor(Float32, alignment=32, divisibility=H)
    consumer = None
    if not sharded or parts == 1:
        consumer = cute.compile(
            kernel.consume,
            mailbox,
            stage,
            mailbox,
            stage,
            residual,
            vector,
            vector,
            vector,
            vector,
            vector,
            rows,
            (Int32(0), Int64(0), None) if sharded else None,
            Int32(capacity),
            current_cu_stream(),
        )
    if parts == 1:
        return consumer, None
    index = make_fake_dynamic_compact_tensor(Int32, alignment=4, divisibility=TOP_K)
    weights = make_fake_dynamic_compact_tensor(Float32, alignment=4, divisibility=TOP_K)
    norm_scale = make_fake_compact_tensor(
        Float32, (local_experts * H,), assumed_align=32
    )
    outputs = None
    if sharded:
        outputs = (residual, (vector,) * 4, mailbox, rows, rows if save_aux else None)
    if tp_experts:
        route_box = make_fake_compact_tensor(BFloat16, (route_numel,), assumed_align=16)
        publisher = cute.compile(
            kernel.tp_finish,
            index,
            index,
            weights,
            norm_scale,
            vector,
            route_box,
            stage,
            Int64(0),
            Int32(0),
            outputs,
            Int32(capacity),
            current_cu_stream(),
        )
        return consumer, publisher
    publisher = cute.compile(
        kernel.publish,
        rows,
        index,
        index,
        weights,
        norm_scale,
        stage,
        Int64(0),
        Int32(0),
        Int32(local_experts),
        (rows, tuple(Int64(0) for _ in range(tp))) if sharded else None,
        (vector, outputs) if sharded else None,
        Int32(capacity),
        current_cu_stream(),
    )
    return consumer, publisher


class FusedBoundary:
    """Allocate mailboxes collectively for one boundary type. TP experts
    need a route mailbox. Only replicated EP needs a shared mailbox."""

    def __init__(
        self,
        group,
        *,
        tp: int,
        rank: int,
        capacity: int,
        parts: int,
        device,
        tp_experts: bool = False,
        replicated_rows: tuple[int, ...] = (),
    ) -> None:
        assert_not_capturing("FusedBoundary")
        if tp_experts:
            assert parts == 2
        if parts == 2 and not tp_experts:
            # Each owner has a slot for every token of a whole group.
            capacity = round_up(capacity, tp)
        self.parts, self.capacity, self.tp_experts = parts, capacity, tp_experts
        self.replicated_ep_rows = () if tp_experts or parts == 1 else replicated_rows
        self.mailboxes = tuple(
            LamportMailbox(
                group, tp=tp, rank=rank, capacity=capacity, width=H, device=device
            )
            for _ in range(2 if self.replicated_ep_rows else 1)
        )
        self.publisher = self.mailboxes[0].compile_publish()
        self.routes = None
        if parts == 2 and not tp_experts:
            self.ep_peers = tuple(map(Int64, self.mailboxes[0].peers))
        if tp_experts:
            self.routes = LamportMailbox(
                group,
                tp=tp,
                rank=rank,
                capacity=_route_rows(cdiv(capacity, tp) * TP_PARTS),
                width=RW,
                device=device,
            )
            # FP32 route rows idle at the NaN word 0xFFFFFFFF.
            live = cdiv(capacity, tp) * TP_PARTS
            box = self.routes.tensor[:, :, :live].view(3, tp, -1, TP_PARTS, RW)
            box[:, :, :, :TOP_K].view(torch.int32).fill_(-1)
            torch.cuda.synchronize()
            dist.barrier(group=group)
            # Route layout [stage, sender, part row, RW]. Select our slot once.
            stride = self.routes.capacity * RW * self.routes.tensor.element_size()
            self.peer_slots = tuple(
                address + rank * stride for address in self.routes.peers
            )
            self.senders = _compile_tp_send(tp, capacity)

    def tp_send(self, rows, permuted, ids, shared) -> None:
        """Send this rank's TP partials to the token owners. `rows` is None
        when FC2 writes the live routes to the mailbox itself. Then this needs
        only `shared` and the routing metadata, so it may run beside the routed
        experts, but join it before `BoundBoundary.publish` starts polling."""
        m = ids.shape[0]
        assert self.tp_experts and 1 <= m <= self.capacity
        assert permuted.shape == ids.shape == (m, TOP_K)
        assert permuted.dtype == ids.dtype == torch.int32
        assert permuted.is_contiguous() and ids.is_contiguous()
        assert shared.shape == (m, H) and shared.is_contiguous()
        if rows is not None:
            assert rows.shape[1] == H and rows.is_contiguous()
            rows = to_cute_dynamic(rows.view(-1), 16, divisibility=H)
        self.senders[rows is None](
            rows,
            to_cute_dynamic(permuted.view(-1), 4, divisibility=TOP_K),
            to_cute_dynamic(ids.view(-1), 4, divisibility=TOP_K),
            to_cute_dynamic(shared.view(-1), 16, divisibility=H),
            tuple(map(Int64, self.peer_slots)),
            self.mailboxes[0].stage_view,
            Int32(m),
            current_cu_stream(),
        )

    @functools.cached_property
    def route_slots(self) -> torch.Tensor:
        """FC2 destinations in token/top-k order. The stage changes on replay."""
        box = self.routes
        assert box is not None
        return torch.tensor(
            [
                self.peer_slots[t % box.tp] + 2 * RW * (t // box.tp * TP_PARTS + k)
                for t in range(self.capacity)
                for k in range(TOP_K)
            ],
            device=box.tensor.device,
            dtype=torch.int64,
        )

    def bind(
        self,
        eps: float,
        layer_weights: tuple[torch.Tensor | None, ...],
        experts: tuple[torch.Tensor, int, float] | None = None,
        *,
        sp_rows: tuple[int, ...] = (),
    ):
        """`layer_weights`: (post_weight, branch_coef, residual_coef,
        next_weight, shared_scale or None), FP32 [H] each. `experts` (two
        parts): the per-expert norm scales FP32 [local experts, H], the first
        local expert and the norms' eps (with TP experts, all of them from
        0)."""
        if (experts is not None) != (self.parts == 2):
            raise ValueError("the experts' finalize goes with two parts")
        mailbox = self.mailboxes[0]
        norm_scale, local_offset, expert_eps = (
            experts
            if experts is not None
            else (torch.zeros(1, H, device=mailbox.tensor.device), 0, 0.0)
        )
        local = norm_scale.numel() // H
        if self.tp_experts and local_offset != 0:
            raise ValueError("TP experts are all local")
        routes = self.routes
        args = (
            mailbox.tp,
            0 if self.tp_experts else mailbox.rank,  # TP passes rank at launch.
            self.capacity,
            self.parts,
            self.tp_experts,
            float(eps),
            float(expert_eps),
            mailbox.tensor.numel(),
            local,
            0 if routes is None else routes.tensor.numel(),
        )
        consumer, publisher = _compile(*args, sharded=False)
        sp_consumer = sp_publishers = None
        if sp_rows:
            assert min(sp_rows) >= mailbox.tp and max(sp_rows) <= self.capacity
            if self.parts == 1:
                sp_consumer, _ = _compile(*args, sharded=True)
            else:
                sp_publishers = tuple(
                    _compile(*args, sharded=True, save_aux=aux)[1]
                    for aux in (False, True)
                )
        *weights, shared_scale = layer_weights
        if (shared_scale is not None) != (self.parts == 2):
            raise ValueError("the shared-expert scale goes with two parts")
        views = []
        for weight in (
            *weights,
            shared_scale if shared_scale is not None else weights[0],
        ):
            if (
                weight is None
                or weight.shape != (H,)
                or weight.dtype != torch.float32
                or not weight.is_contiguous()
            ):
                raise ValueError(f"boundary weights must be contiguous FP32 [{H}]")
            views.append(to_cute(weight, 32))
        if experts is not None and (
            norm_scale.dtype != torch.float32
            or norm_scale.shape != (local, H)
            or not norm_scale.is_contiguous()
        ):
            raise ValueError(f"expert norm scales must be contiguous FP32 [local, {H}]")
        finalize = None
        if routes is not None:
            finalize = (
                publisher,
                to_cute(norm_scale.view(-1), 32),
                views[-1],
                routes.view,
                mailbox.stage_view,
                Int64(mailbox.multicast),
                Int32(mailbox.rank),
            )
        elif publisher is not None:
            finalize = (
                publisher,
                to_cute(norm_scale.view(-1), 32),
                mailbox.stage_view,
                Int64(mailbox.multicast),
                Int32(local_offset),
                Int32(local),
            )
        return BoundBoundary(
            self, consumer, tuple(views), finalize, sp_rows, sp_consumer, sp_publishers
        )


class BoundBoundary:
    def __init__(
        self,
        owner: FusedBoundary,
        consumer,
        views: tuple,
        finalize: tuple | None,
        sp_rows: tuple[int, ...],
        sp_consumer,
        sp_publishers,
    ) -> None:
        self.sp_rows = sp_rows
        self.sp_consumer, self.sp_publishers = sp_consumer, sp_publishers
        self.owner, self.consumer, self.views = owner, consumer, views
        self.finalize = finalize
        first, last = owner.mailboxes[0], owner.mailboxes[-1]
        self.mailbox_views = (
            first.view,
            first.stage_view,
            last.view,
            last.stage_view,
        )

    def publish(
        self, rows, permuted, ids, weights, shared=None, *, sharded=None
    ) -> None:
        """Finalize routed FC2 rows and the TP shared partial. Both are None
        if `FusedBoundary.tp_send` already ran and is joined into this stream.
        With SP, update owned residuals and gather outputs and optional aux."""
        m = ids.shape[0]
        assert self.finalize is not None and 1 <= m <= self.owner.capacity
        tp_experts = self.owner.tp_experts
        if tp_experts:
            assert (rows is None) == (shared is None)
        else:
            assert rows.shape[1] == H and rows.is_contiguous()
            assert (shared is not None) == (sharded is not None)
        assert permuted.shape == ids.shape == weights.shape == (m, TOP_K)
        assert permuted.dtype == ids.dtype == torch.int32
        assert weights.dtype == torch.float32
        assert (
            permuted.is_contiguous() and ids.is_contiguous() and weights.is_contiguous()
        )
        assert (m in self.sp_rows) == (sharded is not None)
        if tp_experts and shared is not None:
            self.owner.tp_send(rows, permuted, ids, shared)
        publisher, *finalize = self.finalize
        inputs = (
            to_cute_dynamic(permuted.view(-1), 4, divisibility=TOP_K),
            to_cute_dynamic(ids.view(-1), 4, divisibility=TOP_K),
            to_cute_dynamic(weights.view(-1), 4, divisibility=TOP_K),
        )
        outputs = None
        if sharded is not None:
            stream, out, aux = sharded
            publisher = self.sp_publishers[aux is not None]
            outputs = (
                to_cute_dynamic(stream.view(-1), 32, divisibility=H),
                self.views[:4],
                self.mailbox_views[0],
                to_cute_dynamic(out.view(-1), 16, divisibility=H),
                to_cute_dynamic(aux.view(-1), 16, divisibility=H)
                if aux is not None
                else None,
            )
        if tp_experts:
            finalize.append(outputs)
        else:
            inputs = (to_cute_dynamic(rows.view(-1), 16, divisibility=H), *inputs)
            if shared is not None:
                assert shared.shape == (m, H) and shared.is_contiguous()
                shared = to_cute_dynamic(shared.view(-1), 16, divisibility=H)
                finalize.extend(
                    ((shared, self.owner.ep_peers), (self.views[-1], outputs))
                )
            else:
                assert m in self.owner.replicated_ep_rows
                finalize.extend((None, None))
        publisher(*inputs, *finalize, Int32(m), current_cu_stream())

    def run(
        self, partial: torch.Tensor | None, stream: torch.Tensor, out: torch.Tensor
    ) -> None:
        """All-reduce this rank's partials and run the boundary: `stream`
        (FP32 `[m, H]`) in place, `out` (BF16 `[m, H]`). `partial` (one part,
        BF16 `[m, H]`) is published into the mailbox, or None when its
        producer has already written this rank's slot. Two parts: `publish`
        and (without TP experts) the shared expert's publish must be ordered
        before this call (on this stream, or joined into it)."""
        owner = self.owner
        m = stream.shape[0]
        assert 1 <= m <= owner.capacity
        assert stream.shape == (m, H) and stream.dtype == torch.float32
        assert out.shape == (m, H) and out.dtype == torch.bfloat16
        assert stream.is_contiguous() and out.is_contiguous()
        if partial is not None:
            assert owner.parts == 1
            assert partial.shape == (m, H) and partial.is_contiguous()
            owner.mailboxes[0].publish(owner.publisher, partial)
        consumer, scatter = self.consumer, None
        if m in self.sp_rows:
            assert self.sp_consumer is not None and partial is None
            consumer = self.sp_consumer
            box = owner.mailboxes[0]
            scatter = (Int32(box.rank), Int64(box.multicast), None)
        consumer(
            *self.mailbox_views,
            to_cute_dynamic(stream.view(-1), 32, divisibility=H),
            *self.views,
            to_cute_dynamic(out.view(-1), 16, divisibility=H),
            scatter,
            Int32(m),
            current_cu_stream(),
        )

@functools.cache
def _compile_raw(tp, capacity, eps, expert_eps, local_experts, route_numel):
    assert_not_capturing("the Ergo boundary")
    kernel = _ErgoBoundaryKernel(tp=tp, rank=0, capacity=capacity, parts=2, tp_experts=True, eps=eps,
                                 expert_eps=expert_eps, timeout_ns=SPIN_TIMEOUT_NS)
    kernel.raw = True
    index = make_fake_dynamic_compact_tensor(Int32, alignment=4, divisibility=TOP_K)
    weights = make_fake_dynamic_compact_tensor(Float32, alignment=4, divisibility=TOP_K)
    return cute.compile(
        kernel.tp_finish, index, index, weights,
        make_fake_compact_tensor(Float32, (local_experts * H,), assumed_align=32),
        make_fake_compact_tensor(Float32, (H,), assumed_align=32),
        make_fake_compact_tensor(BFloat16, (route_numel,), assumed_align=16),
        make_fake_compact_tensor(Int32, (2,), assumed_align=4),
        Int64(0), Int32(0), None, Int32(capacity), current_cu_stream())


def _parts(self, permuted, ids, weights, shared_out, routed_out, rows=None, shared=None):
    """Eager diagnostic: replicated (reduced shared, routed) BF16 [m, H], as SGLang's
    forward_parts returns them. Call after tp_send. Not for CUDA graphs."""
    import time
    o = self.owner
    m = ids.shape[0]
    if shared is not None:
        o.tp_send(rows, permuted, ids, shared)
    _, *fin = self.finalize
    kern = _compile_raw(o.mailboxes[0].tp, o.capacity, *self._raw_args, o.routes.tensor.numel())
    kern(to_cute_dynamic(permuted.view(-1), 4, divisibility=TOP_K), to_cute_dynamic(ids.view(-1), 4, divisibility=TOP_K),
         to_cute_dynamic(weights.view(-1), 4, divisibility=TOP_K), *fin, None, Int32(m), current_cu_stream())
    box = o.mailboxes[0]
    torch.cuda.synchronize()
    st = int(box.stage_state[ACTIVE_STAGE])
    tp = box.tp
    view = box.tensor.view(torch.int16)[st]
    tok = torch.arange(m, device=view.device)
    own = tok % tp
    t0 = time.monotonic()
    while True:
        a, b = view[own, tok], view[(own + 1) % tp, tok]
        if not bool(((a == -32768) | (b == -32768)).any()):
            break
        if time.monotonic() - t0 > 60:
            raise RuntimeError("parts: timeout")
    routed_out.copy_(a.view(torch.bfloat16)); shared_out.copy_(b.view(torch.bfloat16))
    view[own, tok] = -32768; view[(own + 1) % tp, tok] = -32768
    box.stage_state[NEXT_STAGE] = (st + 1) % LAMPORT_GENERATIONS
    torch.cuda.synchronize()
    return shared_out, routed_out


BoundBoundary.parts = _parts
_bind = FusedBoundary.bind


def _bind_raw(self, eps, layer_weights, experts=None, *, sp_rows=()):
    b = _bind(self, eps, layer_weights, experts, sp_rows=sp_rows)
    if experts is not None:
        b._raw_args = (float(eps), float(experts[2]), experts[0].numel() // H)
    return b


FusedBoundary.bind = _bind_raw
