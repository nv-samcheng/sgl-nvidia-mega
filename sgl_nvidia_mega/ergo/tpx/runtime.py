# SPDX-License-Identifier: Apache-2.0
"""TP-sharded routed experts for Ergo decode and verify steps on TP8.

Every rank holds 1/8 of the intermediate width of all 256 experts, so the expert work of a step is
split evenly whatever the routing. A persistent kernel (vendored from vLLM's Ergo specialized decode,
vllm-project/vllm#78632) runs FC1 and FC2 and writes each route's partial to the rank that owns the
token; the owner reduces, normalizes and combines the routes and the shared expert.

FC2 partials travel in FP32 and are rounded once to BF16 after the sum. Quantization scales, the
per-expert norm and combine follow DeepGEMM MegaMoE; the boundary follows SGLang's
ergo_moe_out_norm_residual_norm.
"""

import logging
import sys
from pathlib import Path
from types import SimpleNamespace

import torch

from sglang.kernels.jit.utils import cache_once, is_arch_support_pdl, load_jit, make_cpp_args

logger = logging.getLogger(__name__)

SGLANG_READS = {
    "kernels/jit/utils/__init__.py": ("cache_once", "is_arch_support_pdl", "load_jit", "make_cpp_args"),
}

E, K, H, TP, I, TILE = 256, 8, 8192, 8, 512, 8
MAX_ROWS = 256
# front.cuh metadata layout
_TILE_EXPERT = 4
_TILE_LIMIT = _TILE_EXPERT + 512
_COUNTERS = _TILE_LIMIT + 512
_EXP2PERM = _COUNTERS + 512
_PERM2TOK = _EXP2PERM + MAX_ROWS * K
# Steps of at least WIDE_ROWS rows use 32-row tiles (0 keeps 8-row tiles everywhere).
WIDE_TILE = 32
WIDE_ROWS = 64
# SGLANG_OPT_ERGO_TP_EXPERTS_SCHED: per row count, the expert kernel claims FC1 jobs late (so starting beside
# the shared expert does not stall FC2), the second fused front routes, and the shared expert may be issued first.
# Entries: (max rows, late claim, front ("v1" or fast_front2 settings), shared expert first, expert CTAs or 0).
SCHED = False
SCHED_STOCK = (  # beside the stock shared-expert GEMMs
    (8, True, {"g": 1}, False, 0),
    (16, True, {"g": 0}, False, 0),
    (32, True, {"g": 1}, False, 0),
    (64, True, {"g": 0}, False, 0),
)
SCHED_NARROW = (  # beside the attention chain's few-CTA shared-expert GEMMs
    (8, True, {"g": 1}, False, 0),
    (16, True, "v1", False, 0),
    (64, True, "v1", True, 152),
)
_PERM_ROWS = 10240  # >= (256 + (256 * 8 - 256) / 32) * 32
_META_SIZE = _PERM2TOK + _PERM_ROWS + 4

_perm_cache = {}


@cache_once
def _front():
    args = make_cpp_args(is_arch_support_pdl())
    return load_jit(
        "ergo_tpx_front",
        *args,
        cuda_files=[str(Path(__file__).with_name("front.cuh").resolve())],
        cuda_wrappers=[(f, f"ergo_tpx::Front<{args}>::{f}") for f in ("run", "run_wide")],
    )


def _shuffle(w, s):
    """TRT-LLM row shuffle of packed MXFP4 [n, rows, k/2] and its UE8M0 scales [n, rows, k/32]."""
    from flashinfer.fp4_quantization import nvfp4_block_scale_interleave
    from flashinfer.fused_moe.core import get_w2_permute_indices_with_cache

    wp = get_w2_permute_indices_with_cache(_perm_cache, w[0], 128).to(w.device).long()
    sp = get_w2_permute_indices_with_cache(_perm_cache, s[0], 128, num_elts_per_sf=16).to(s.device).long()
    n, r, c = s.shape
    w = w.index_select(1, wp)
    s = nvfp4_block_scale_interleave(s.index_select(1, sp).reshape(n * r, c)).reshape(n, r, c)
    return w.contiguous(), s.contiguous()


def _exchange(t, dim, all_to_all):
    """[32, ...] EP shard -> [256, ...] TP shard along `dim`."""
    n = t.shape[0]
    parts = t.view(torch.uint8).chunk(TP, dim=dim)
    send = torch.stack(parts).contiguous()  # [8 dest, 32, ...]
    recv = torch.empty_like(send)
    all_to_all(recv, send)
    return recv.view(TP * n, *recv.shape[2:])


def reshard(w1, s1, w2, s2, all_to_all):
    """This rank's TP shard of all experts from every rank's EP shard, in the kernel's layout.
    w1 [32, 4096, 4096], s1 [32, 4096, 256], w2 [32, 8192, 2048], s2 [32, 8192, 128] uint8."""
    a, b = _shuffle(_exchange(w1, 1, all_to_all), _exchange(s1, 1, all_to_all))
    c, d = _shuffle(_exchange(w2, 2, all_to_all), _exchange(s2, 2, all_to_all))
    return a, b, c, d


def auto_front(rows):
    """Fastest routing front per row count, measured in the server."""
    return "base" if rows <= 8 else "fast" if rows <= 16 else "fused"


def _narrow_shared(rows):
    """Whether this call's shared expert runs on the attention chain's few-CTA GEMMs."""
    ac = sys.modules.get("sglang.srt.layers.attention.ergo_attn_chain")
    return ac is not None and getattr(ac, "_beside", False) and ac.SH_MIN <= rows <= ac.SH_MAX


def schedule(rows):
    """(late claim, fast_front2 config or None, shared expert first, CTAs) for `rows`, or None."""
    if not SCHED:
        return None
    narrow = _narrow_shared(rows)
    key = (rows, narrow)
    if key not in _sched_cache:
        hit = None
        for limit, late, front, first, ctas in SCHED_NARROW if narrow else SCHED_STOCK:
            if rows <= limit:
                hit = (late, None if front == "v1" else front, first, ctas)
                break
        _sched_cache[key] = hit
    return _sched_cache[key]


_sched_cache = {}


def default_ctas(rows, overlap):
    # Measured in the server: leave SMs for the shared expert where the fused front ends early.
    return 140 if overlap and 32 < rows <= 64 else 152


class Runtime:
    """Process-wide mailboxes and scratch. Construction is collective over `group`."""

    def __init__(self, group, rank, capacity, device):
        from .v.models.ergo.nvidia.ops import routed_moe as rm
        from .v.models.ergo.nvidia.specialized_decode import boundary as bd

        assert 1 <= capacity <= MAX_ROWS
        self.rm, self.rank, self.capacity, self.device = rm, rank, capacity, device
        self.front = _front()
        self.fast = None  # FastFront, set by enable_fast_front
        self.front_mode = "base"  # auto | base | fast | fused | fusedlate
        if rm.WIDTH != 4 or not rm.MEGA_SCALE:
            raise ValueError("TP experts need FP32 FC2 partials and MegaMoE scales")
        rm.compiled_moe()
        rm.compiled_moe(WIDE_TILE)
        self.fast2 = None
        if SCHED:
            rm.compiled_moe(TILE, True)
            rm.compiled_moe(WIDE_TILE, True)
        self.fb = bd.FusedBoundary(group, tp=TP, rank=rank, capacity=capacity, parts=2, device=device, tp_experts=True)
        self.slots = self.fb.route_slots
        self.stage = self.fb.mailboxes[0].stage_state
        self.stride = self.fb.routes.tensor.stride(0)
        self.mailbox_bytes = self.fb.routes.tensor.shape[-1] * self.fb.routes.tensor.element_size() // H
        i32 = dict(dtype=torch.int32, device=device)
        self.meta = torch.zeros(_META_SIZE, **i32)
        self.dest = torch.zeros(_PERM_ROWS, dtype=torch.int64, device=device)
        self.ticket = torch.zeros(1, **i32)
        self.ids = torch.zeros(capacity, K, **i32)
        self.weights = torch.zeros(capacity, K, dtype=torch.float32, device=device)
        self.q = torch.empty(capacity, H, dtype=torch.float8_e4m3fn, device=device)
        self.sf = torch.empty(capacity, H // 32, dtype=torch.uint8, device=device)
        self.side = torch.cuda.Stream(device=device)
        self.forked, self.routed, self.done = (torch.cuda.Event() for _ in range(3))
        self._views = {}
        self.group, self.sparse = group, None

    def enable_fast_front(self, mode="fused"):
        from .fast_front import FastFront

        self.fast = FastFront(self.device)
        self.front_mode = mode
        if SCHED:
            from .fast_front2 import FastFront2

            self.fast2 = FastFront2(self.device)
            logger.info("Ergo TP experts schedule enabled")

    def views(self, m, tile=None):
        if tile is None:
            tile = WIDE_TILE if WIDE_ROWS and m >= WIDE_ROWS else TILE
        v = self._views.get((m, tile))
        if v is None:
            t = self.rm.max_ctas(m, tile)
            mt = self.meta
            slot = SimpleNamespace(
                tile_n=tile,
                num_non_exiting_ctas=mt[0:1],
                cta_idx_xy_to_batch_idx=mt[_TILE_EXPERT : _TILE_EXPERT + t],
                cta_idx_xy_to_mn_limit=mt[_TILE_LIMIT : _TILE_LIMIT + t],
                permuted_idx_to_token_idx=mt[_PERM2TOK : _PERM2TOK + t * tile + 1],
                expanded_idx_to_permuted_idx=mt[_EXP2PERM : _EXP2PERM + m * K],
            )
            v = self._views[m, tile] = (
                slot, mt[_COUNTERS : _COUNTERS + t], self.ids[:m], self.weights[:m],
                slot.expanded_idx_to_permuted_idx.view(m, K), self.q[:m], self.sf[:m],
            )  # fmt: skip
        return v

    def bind(self, weights, gain, post_w, branch_c, residual_c, next_w, shared_w, eps, scale):
        return Layer(self, weights, gain, (post_w, branch_c, residual_c, next_w, shared_w), eps, scale)

    def enable_sparse(self):
        """Collective."""
        from .sparse import chain

        self.sparse = chain.Chain(self, self.group)
        return self.sparse


class Layer:
    def __init__(self, rt, weights, gain, norms, eps, scale):
        self.rt, self.w, self.scale = rt, weights, float(scale)
        norms = tuple(n.data.float().contiguous() for n in norms)
        self.gain = gain.data.float().contiguous()
        self.norms = norms
        self.bound = rt.fb.bind(float(eps), norms, (self.gain, 0, float(eps)))
        self.job = torch.zeros(1, dtype=torch.int32, device=rt.device)
        self.eps, self.sp = eps, None

    def forward(self, x, res, router, bias, shared, num_non_padded=None, mode="overlap", ctas=0, inplace=True):
        """(new fp32 residual, bf16 next input). router(x) -> fp32 logits; shared(x) -> this rank's partial."""
        rt, m = self.rt, x.shape[0]
        sp = self.sp if self.sp is not None and rt.sparse.covers(self, m) else None
        slot, counters, ids, wts, perm, q, sf = rt.views(m, TILE if sp is not None else None)
        overlap = mode != "serial"
        plan = schedule(m) if overlap and rt.fast2 is not None and rt.front_mode in ("auto", "fused") else None
        late, front2, first, grid = plan or (False, None, False, 0)
        rt.rm.CTAS = ctas or grid or default_ctas(m, overlap)
        rt.rm.LATE_CLAIM_ROWS = m if late else 0
        sh = None
        if overlap:
            rt.forked.record()
            if first:
                # Capture order decides which branch claims SMs first.
                with torch.cuda.stream(rt.side):
                    rt.forked.wait()
                    sh = shared(x).contiguous()
        bufs = (q, sf, ids, wts, rt.meta, rt.slots, rt.dest, rt.ticket, self.scale)
        gate = getattr(router, "gate", None)
        fm = auto_front(m) if rt.front_mode == "auto" else rt.front_mode
        if front2 is not None and gate is not None:
            from .fast_front2 import cfg

            rt.fast2.fused(x, gate, bias, num_non_padded, *bufs, cfg(**front2, wide=int(slot.tile_n != TILE)))
        elif (fm in ("fused", "fusedlate") or plan) and gate is not None and m <= 64:
            rt.fast.early = fm != "fusedlate" and m > 8
            (rt.fast.fused if slot.tile_n == TILE else rt.fast.fused_wide)(x, gate, bias, num_non_padded, *bufs)
        else:
            front = rt.front if fm == "base" else rt.fast
            (front.run if slot.tile_n == TILE else front.run_wide)(x, router(x), bias, num_non_padded, *bufs)
        if sp is not None:
            return self._forward_sparse(sp, x, res, shared, sh, overlap, inplace, slot, counters, q, sf)
        if overlap:
            rt.routed.record()
            rt.rm.routed_moe(q, sf, *self.w, slot, self.job, counters, rt.dest, rt.stage, rt.stride)
            with torch.cuda.stream(rt.side):
                if sh is None:
                    rt.forked.wait()
                    sh = shared(x).contiguous()
                rt.routed.wait()
                rt.fb.tp_send(None, perm, ids, sh)
                rt.done.record()
            rt.done.wait()
            sh.record_stream(torch.cuda.current_stream())
        else:
            sh = shared(x).contiguous()
            rt.rm.routed_moe(q, sf, *self.w, slot, self.job, counters, rt.dest, rt.stage, rt.stride)
            rt.fb.tp_send(None, perm, ids, sh)
        self.bound.publish(None, perm, ids, wts, None)
        # The consumer updates the residual in place; no caller reads the old one afterwards.
        out_res = res if inplace and res.is_contiguous() and res.data_ptr() % 32 == 0 else res.clone(memory_format=torch.contiguous_format)
        out = torch.empty_like(x)
        self.bound.run(None, out_res, out)
        return out_res, out

    def routed(self, x, ids, weights):
        """Replicated BF16 routed output for given routes (startup check)."""
        if self.w[2] is None:
            return self.routed_sparse(x, ids, weights)[1]
        rt, m = self.rt, x.shape[0]
        slot, counters, i, w, perm, q, sf = rt.views(m)
        i.copy_(ids)
        w.copy_(weights)
        rt.rm.CTAS = default_ctas(m, False)
        rt.rm.LATE_CLAIM_ROWS = m if rt.fast2 is not None and m <= 64 else 0
        if rt.fast2 is not None:
            rt.fast2.run(x, None, self.norms[0][:E], None, q, sf, i, w, rt.meta, rt.slots, rt.dest, rt.ticket, self.scale, int(slot.tile_n != TILE))
        else:
            front = rt.fast or rt.front
            (front.run if slot.tile_n == TILE else front.run_wide)(x, None, self.norms[0][:E], None, q, sf, i, w, rt.meta, rt.slots, rt.dest, rt.ticket, self.scale)
        rt.rm.routed_moe(q, sf, *self.w, slot, self.job, counters, rt.dest, rt.stage, rt.stride)
        zero = torch.zeros_like(x)
        return self.bound.parts(perm, i, w, torch.empty_like(x), torch.empty_like(x), shared=zero)[1]

    def _forward_sparse(self, sp, x, res, shared, sh, overlap, inplace, slot, counters, q, sf):
        rt = self.rt
        if overlap:
            sp.experts(q, sf, slot, counters, rt.rm.CTAS)
            with torch.cuda.stream(rt.side):
                if sh is None:
                    rt.forked.wait()
                    sh = shared(x).contiguous()
                sp.send(sh)
                rt.done.record()
            rt.done.wait()
            sh.record_stream(torch.cuda.current_stream())
        else:
            sh = shared(x).contiguous()
            sp.send(sh)
            sp.experts(q, sf, slot, counters, rt.rm.CTAS)
        sp.combine(x.shape[0])
        out_res = res if inplace and res.is_contiguous() and res.data_ptr() % 32 == 0 else res.clone(memory_format=torch.contiguous_format)
        out = torch.empty_like(x)
        self.bound.run(None, out_res, out)
        return out_res, out

    def routed_sparse(self, x, ids, weights, shared=None):
        """(reduced shared, routed) through the sparse path for given routes (startup check)."""
        rt, m = self.rt, x.shape[0]
        slot, counters, i, w, perm, q, sf = rt.views(m, TILE)
        i.copy_(ids)
        w.copy_(weights)
        front = rt.fast or rt.front
        front.run(x, None, self.norms[0][:E], None, q, sf, i, w, rt.meta, rt.slots, rt.dest, rt.ticket, self.scale)
        self.sp.send(torch.zeros_like(x) if shared is None else shared)
        self.sp.experts(q, sf, slot, counters, default_ctas(m, False))
        return self.sp.parts(m)
