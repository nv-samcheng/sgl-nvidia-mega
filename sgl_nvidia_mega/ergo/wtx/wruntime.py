# SPDX-License-Identifier: Apache-2.0
"""Hybrid EP x TP8 routed experts for Ergo decode under attention DP.

The EP group is NG groups of 8 ranks, one per attention-DP group. Group g holds experts [g*EL, (g+1)*EL), each
split 8 ways by intermediate width inside the group. Every call, each rank routes its 1/8 slice of its group's
rows and the groups exchange MXFP8 rows and route ids. Each group runs the TP8 persistent kernel (vLLM's Ergo
specialized decode, vllm-project/vllm#78632) on its own experts and writes FP32 FC2 partials straight to the
rank that owns the token. The owner reduces, normalizes and combines exactly as the TP8 runtime does.

All ranks must call with the same row count, in the same order.
"""

import os
import struct
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.distributed as dist
import torch.distributed._symmetric_memory as symm_mem

from sglang.kernels.jit.utils import cache_once, load_jit

SGLANG_READS = {"kernels/jit/utils/__init__.py": ("cache_once", "load_jit")}

E, K, H, TP, TILE = 256, 8, 8192, 8, 8
MAX_TOTAL = 512
_MAXT = 1024
_TE, _TL, _TC, _PT = 4, 4 + _MAXT, 4 + 2 * _MAXT, 4 + 3 * _MAXT
_PERM = 16384
_META = _PT + _PERM + 4
_perm_cache = {}


@cache_once
def _front():
    return load_jit("ergo_wtx_front", cuda_files=[str(Path(__file__).with_name("wfront.cuh").resolve())],
                    cuda_wrappers=[("run", "ergo_wtx::WFront::run")])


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
    n = t.shape[0]
    send = torch.stack(t.view(torch.uint8).chunk(TP, dim=dim)).contiguous()
    recv = torch.empty_like(send)
    all_to_all(recv, send)
    return recv.view(TP * n, *recv.shape[2:])


def reshard(w1, s1, w2, s2, all_to_all):
    """This rank's TP shard of its group's experts from the group's EP shards, in the kernel's layout."""
    a, b = _shuffle(_exchange(w1, 1, all_to_all), _exchange(s1, 1, all_to_all))
    c, d = _shuffle(_exchange(w2, 2, all_to_all), _exchange(s2, 2, all_to_all))
    return a, b, c, d


class WRuntime:
    """Process-wide mailboxes and scratch. Construction is collective over `world`."""

    def __init__(self, world, group, capacity, device, wide_rows=96):
        self.world = world
        self.rank = dist.get_rank(world)
        self.W = dist.get_world_size(world)
        self.ng = self.W // TP
        self.g, self.s = divmod(self.rank, TP)
        self.el = E // self.ng
        assert self.W in (16, 32) and dist.get_rank(group) == self.s
        assert capacity % TP == 0 and 8 <= capacity <= min(256, MAX_TOTAL // self.ng)
        os.environ["WTX_EXPERTS"] = str(self.el)
        from .v.models.ergo.nvidia.ops import routed_moe as rm
        from .v.models.ergo.nvidia.specialized_decode import boundary as bd
        from .v.models.muse_spark.nvidia.specialized_decode.cutedsl.common import mailbox as mb

        assert rm.EXPERTS == self.el
        if rm.WIDTH != 4 or not rm.MEGA_SCALE:
            raise ValueError("TP experts need FP32 FC2 partials and MegaMoE scales")
        self.rm, self.cap, self.device, self.wide_rows = rm, capacity, device, wide_rows
        self.front = _front()
        for t in (8, 16, 32):
            rm.compiled_moe(t)
        mb.ROUTE_WORLD = world
        try:
            self.fb = bd.FusedBoundary(group, tp=TP, rank=self.s, capacity=capacity, parts=2, device=device,
                                       tp_experts=True)
        finally:
            mb.ROUTE_WORLD = None
        self.stage = self.fb.mailboxes[0].stage_state
        box = self.fb.routes
        self.stride = box.tensor.stride(0)
        self.mailbox_bytes = box.tensor.shape[-1] * box.tensor.element_size() // H
        if self.mailbox_bytes != 4:
            raise ValueError("TP experts need FP32 route mailboxes")
        blk = box.capacity * 2 * H * 2
        n = self.ng * capacity
        size = 2 * n * (H + 512 + 16) + 2 * capacity * 64
        self.xbuf = symm_mem.empty((size,), dtype=torch.uint8, device=device)
        self.xbuf.zero_()
        self.xbuf[:2 * n * H].fill_(255)
        self.xh = symm_mem.rendezvous(self.xbuf, world)
        torch.cuda.synchronize()
        dist.barrier(group=world)
        mc = int(self.xh.multicast_ptr or 0)
        if not mc:
            raise RuntimeError("hybrid TP experts need NVLink multicast over the EP group")
        self.q = torch.zeros(n, H, dtype=torch.uint8, device=device).view(torch.float8_e4m3fn)
        self.sf = torch.zeros(n, H // 32, dtype=torch.uint8, device=device)
        peers = [int(p) for p in self.xh.buffer_ptrs] + [0] * (32 - self.W)
        slots = [p + self.s * blk for p in box.world_peers] + [0] * (32 - self.W)
        raw = struct.pack("<32q32q3q4i", *peers, *slots, mc, self.q.data_ptr(), self.sf.data_ptr(),
                          self.rank, self.ng, capacity, 0)
        self.cx = torch.frombuffer(bytearray(raw), dtype=torch.int64).clone().to(device)
        i32 = dict(dtype=torch.int32, device=device)
        self.meta = torch.zeros(_META, **i32)
        self.dest = torch.zeros(_PERM, dtype=torch.int64, device=device)
        self.state = torch.zeros(4, **i32)
        # Only the rows this rank owns (t % 8 == s) are filled.
        self.ids = torch.full((capacity, K), -1, **i32)
        self.weights = torch.zeros(capacity, K, device=device)
        self.side = torch.cuda.Stream(device=device)
        self.forked, self.done = torch.cuda.Event(), torch.cuda.Event()
        self.nsend = 128
        self._views = {}

    def tile_for(self, m):
        tot = m * self.ng
        if not self.wide_rows or tot < self.wide_rows:
            return 8
        return 16 if tot <= 256 else 32

    def views(self, m, tile):
        v = self._views.get((m, tile))
        if v is None:
            r = m * self.ng * K
            f = min(self.el, r)
            t = f + (r - f) // tile
            mt = self.meta
            slot = SimpleNamespace(tile_n=tile, max_tiles=t, num_non_exiting_ctas=mt[0:1],
                                   cta_idx_xy_to_batch_idx=mt[_TE:_TE + t], cta_idx_xy_to_mn_limit=mt[_TL:_TL + t],
                                   permuted_idx_to_token_idx=mt[_PT:_PT + t * tile + 1])
            v = self._views[m, tile] = (slot, mt[_TC:_TC + t], self.ids[:m], self.weights[:m])
        return v

    def bind(self, weights, gain, norms, eps, scale):
        return WLayer(self, weights, gain, norms, eps, scale)


class WLayer:
    def __init__(self, rt, weights, gain, norms, eps, scale):
        self.rt, self.w, self.scale = rt, weights, float(scale)
        self.norms = tuple(n.data.float().contiguous() for n in norms)
        self.gain = gain.data.float().contiguous()
        self.bound = rt.fb.bind(float(eps), self.norms, (self.gain, 0, float(eps)))
        self.job = torch.zeros(1, dtype=torch.int32, device=rt.device)

    def _experts(self, x, logits, bias, nvalid, in_ids, in_wts, tile, ctas):
        rt, m = self.rt, x.shape[0]
        tile = tile or rt.tile_for(m)
        slot, cnt, ids, wts = rt.views(m, tile)
        rt.rm.CTAS = ctas or 152
        rt.front.run(rt.cx, x, logits, bias, nvalid, in_ids, in_wts, ids, wts, rt.meta, rt.dest, rt.state,
                     rt.ng, rt.nsend, tile.bit_length() - 1, self.scale)
        rt.rm.routed_moe(rt.q, rt.sf, *self.w, slot, self.job, cnt, rt.dest, rt.stage, rt.stride)
        return ids, wts

    def forward(self, x, res, router, bias, shared, nvalid=None, mode="overlap", ctas=0, tile=0, inplace=True):
        """(new fp32 residual, bf16 next input). router(rows) -> fp32 logits; nvalid bounds this rank's slice."""
        rt, m = self.rt, x.shape[0]
        c = m // TP
        rows = x[rt.s * c:(rt.s + 1) * c]
        if mode != "serial":
            rt.forked.record()
            ids, wts = self._experts(x, router(rows), bias, nvalid, None, None, tile, ctas)
            with torch.cuda.stream(rt.side):
                rt.forked.wait()
                sh = shared(x).contiguous()
                rt.fb.tp_send(None, ids, ids, sh)
                rt.done.record()
            rt.done.wait()
            sh.record_stream(torch.cuda.current_stream())
        else:
            sh = shared(x).contiguous()
            ids, wts = self._experts(x, router(rows), bias, nvalid, None, None, tile, ctas)
            rt.fb.tp_send(None, ids, ids, sh)
        self.bound.publish(None, ids, ids, wts, None)
        out_res = res if inplace and res.is_contiguous() and res.data_ptr() % 32 == 0 else res.clone(
            memory_format=torch.contiguous_format)
        out = torch.empty_like(x)
        self.bound.run(None, out_res, out)
        return out_res, out

    def routed(self, x, in_ids, in_wts, tile=0):
        """Replicated BF16 routed output for given routes (startup check)."""
        ids, wts = self._experts(x, None, self.norms[0][:E], None, in_ids, in_wts, tile, 140)
        zero = torch.zeros_like(x)
        return self.bound.parts(ids, ids, wts, torch.empty_like(x), torch.empty_like(x), shared=zero)[1]
