"""Exact-zero sparse W2 for the TP-sharded Ergo experts.

FC1 stays split by intermediate channels. Its epilogue multicasts the MXFP8 intermediate to all eight
ranks. Each rank then computes 1024 output channels of W2 over the full K, skipping channels that are
exactly zero for every token of an 8-token tile, exchanges FP32 sums of squares for the per-expert norm,
combines its channels and hands the branch rows to the boundary's consumer.

Weights and activations are re-encoded exactly into e4m3; accumulation is FP32. Tiles the encoding cannot
hold take an FP32 SIMT path over the same operands.
"""
import ctypes
import logging
import os
import time

import torch
import torch.distributed as dist

from . import kern as KN
from .pack import pack

logger = logging.getLogger("sglang.ergo_sparse_w2")
E, K, H, TP = 256, 8, 8192, 8
MAX_ROWS = 128

ACTIVE = True
# "a-b:rows[-max],..." : layers a..b use the sparse path for `rows`..`max` rows (0 = never).
# Fitted on a 63-layer standalone sweep, shifted per layer group by the gap to an in-server v1 crossover.
DEFAULT_PLAN = "1-8:16,9-14:24,15-22:32,43-63:32"  # 39 layers, 21 GiB per rank
PLANS = {"1": DEFAULT_PLAN, "auto": DEFAULT_PLAN, "early": "1-8:16,9-14:24",  # 13 layers, 7 GiB
         "lean": "1-14:16,15-18:32,53-63:32",  # 25 layers, 13 GiB
         "full": DEFAULT_PLAN + ",23-42:48-96"}  # 59 layers, 30 GiB
LOAD = ""
PLAN = os.environ.get("SGLANG_OPT_ERGO_SPARSE_W2", "")
# Layers of the plan that keep only the sparse W2 copy and use it at every row count ("all" = the whole plan).
# Saves 0.53 GiB per layer and costs a little below the plan's lower row bound.
REPLACE = os.environ.get("SGLANG_OPT_ERGO_SPARSE_W2_REPLACE", "")
LIMIT = int(os.environ.get("SGLANG_OPT_ERGO_SPARSE_W2_MAX_ROWS", str(MAX_ROWS)))
CTAS = int(os.environ.get("SGLANG_OPT_ERGO_SPARSE_W2_CTAS", "152"))     # FC1 grid, 0 = runtime default
GRID = int(os.environ.get("SGLANG_OPT_ERGO_SPARSE_W2_GRID", "152"))     # W2 grid
FGRID = int(os.environ.get("SGLANG_OPT_ERGO_SPARSE_W2_FGRID", "0"))     # front grid cap, 0 = one per tile
COMB = int(os.environ.get("SGLANG_OPT_ERGO_SPARSE_W2_COMB", "0"))      # 1 = two-kernel combine
# 1 = PDL-chained W2 and combine kernels with the v2 combine (bit-identical to v1); 0 = v1 kernels.
V2 = int(os.environ.get("SGLANG_OPT_ERGO_SPARSE_W2_V2", "1"))
# 1 = FC1 encodes live channels itself (frag.py) instead of the separate front kernel.
FRAG = int(os.environ.get("SGLANG_OPT_ERGO_SPARSE_W2_FRAG", "1"))
FRAG_LOAD = FRAG
FCLR = int(os.environ.get("SGLANG_OPT_ERGO_SPARSE_W2_FCLR", "1"))  # where frag mailboxes are re-armed
MONITOR = int(os.environ.get("SGLANG_OPT_ERGO_SPARSE_W2_MONITOR", "0"))  # seconds between reports, 0 = off


def parse(plan):
    """'1-14:24,20,43-63:32-96' -> {layer: (min rows, max rows)}. '1', 'auto', 'early', 'full' name preset plans."""
    if plan in ("", "0"):
        return {}
    plan = PLANS.get(plan, plan)
    out = {}
    for item in plan.split(","):
        rng, _, rows = item.strip().partition(":")
        a, _, b = rng.partition("-")
        lo, _, hi = rows.partition("-")
        for l in range(int(a), int(b or a) + 1):
            if int(lo or 1) > 0:
                out[l] = (int(lo or 1), int(hi or MAX_ROWS))
            else:
                out.pop(l, None)
    return out


_plans = {}


def enabled():
    return bool(PLAN and PLAN != "0")


def wanted(layer):
    return layer in parse(LOAD or PLAN)


def replaces(layer, max_rows):
    """Whether `layer` drops its dense W2 copy."""
    if REPLACE in ("", "0"):
        return False
    if max_rows > min(LIMIT, MAX_ROWS):
        raise ValueError(f"SGLANG_OPT_ERGO_SPARSE_W2_REPLACE needs SGLANG_OPT_ERGO_TP_EXPERTS_MAX_ROWS <= {min(LIMIT, MAX_ROWS)}")
    sel = parse(PLAN if REPLACE == "all" else REPLACE)
    return layer in sel and layer in parse(PLAN)


def span(layer):
    p = _plans.get(PLAN)
    if p is None:
        p = _plans[PLAN] = parse(PLAN)
    return p.get(layer, (1, 0))


def build(w2, s2, exchange, group):
    """Collective. N-split shard of W2 in the sparse layout, or None when any rank cannot encode it exactly."""
    wts = pack(exchange(w2, 1), exchange(s2, 1))
    ok = torch.tensor([0 if wts is None else 1])
    dist.all_reduce(ok, op=dist.ReduceOp.MIN, group=group)
    return wts if int(ok) else None


class Chain:
    def __init__(self, rt, group):
        import torch.distributed._symmetric_memory as symm_mem

        self.rt, dev = rt, rt.device
        self.L = KN.lib()
        rt.rm.compiled_fc1()
        box = rt.fb.mailboxes[0]
        self.box, self.cap = box, rt.fb.capacity
        self.rows = min(rt.capacity, LIMIT, MAX_ROWS)
        self.nslots = rt.rm.max_ctas(self.rows, 8)
        self.keep = []

        def sym(nbytes, fill):
            t = symm_mem.empty((nbytes // 4,), dtype=torch.int32, device=dev)
            h = symm_mem.rendezvous(t, group)
            self.keep.append((t, h))
            t.fill_(fill)
            return t, h

        xs = self.nslots * 8 * KN.KC
        xt, xh = sym(3 * xs, -1)
        _, sh = sym(3 * TP * self.cap * KN.NC * 2, -0x7FFF8000)
        qt, qh = sym(3 * self.cap * TP * 48, -1)
        if not (xh.multicast_ptr and qh.multicast_ptr and box.multicast):
            raise RuntimeError("sparse W2 needs NVLink multicast memory")
        self.ctx = KN.Ctx(xt.data_ptr(), xs, (KN.P * 8)(*[int(p) for p in sh.buffer_ptrs]), qt.data_ptr(),
                          int(qh.multicast_ptr), int(box.multicast), box.stage_state.data_ptr(), rt.rank, self.cap, box.capacity, 0)
        self.cref = ctypes.byref(self.ctx)
        self.mcd = torch.zeros(self.nslots * 8 + 8, dtype=torch.int64, device=dev)
        self.mcd[0] = int(xh.multicast_ptr) + rt.rank * 512
        self.mcd[1] = xs
        self.inter = (torch.zeros(self.nslots * 8, 512, dtype=torch.uint8, device=dev),
                      torch.zeros(self.nslots, 2048, dtype=torch.uint8, device=dev))
        self.sc = KN.Scratch(self.nslots, dev)
        slot = rt.views(8, 8)[0]
        self.nsl, self.eid, self.lim = (t.data_ptr() for t in (slot.num_non_exiting_ctas, slot.cta_idx_xy_to_batch_idx, slot.cta_idx_xy_to_mn_limit))
        self.fa = self.sc.fargs(self.nsl, self.lim)
        self.fref = ctypes.byref(self.fa)
        if MONITOR and rt.rank == 0:
            self._monitor()
        self.frag = None
        if FRAG_LOAD and hasattr(rt.rm, "compiled_frag"):
            from .frag import Frag

            self.frag = Frag(self, group)
        logger.info("Ergo sparse W2 kernels: v2=%d frag=%d", V2, int(bool(FRAG) and self.frag is not None))
        torch.cuda.synchronize()
        dist.barrier(group=group)

    def _monitor(self):
        """Diagnostic: mirror the fallback count to pinned host memory and log changes."""
        import threading

        self.mon = torch.zeros(4, dtype=torch.int32).pin_memory()
        p = self.mon.data_ptr()
        self.sc.ov[4:6] = torch.tensor([p], dtype=torch.int64).view(torch.int32)

        def loop():
            last = 0
            while True:
                time.sleep(MONITOR)
                n = int(self.mon[0])
                if n != last:
                    logger.warning("Ergo sparse W2: %d tiles took the FP32 fallback so far", n)
                    last = n

        threading.Thread(target=loop, daemon=True).start()

    def covers(self, layer, m):
        if layer.sp is not None and layer.sp.only:
            return True
        if not ACTIVE or layer.sp is None or m > self.rows:
            return False
        lo, hi = span(layer.sp.lid)
        return lo <= m <= hi

    def bind(self, layer, wts, lid, eps):
        layer.sp = SparseLayer(self, layer, wts, lid, eps)

    def fallbacks(self):
        return int(self.sc.ov[1])


class SparseLayer:
    def __init__(self, ch, layer, wts, lid, eps):
        self.ch, self.layer, self.wts, self.lid = ch, layer, wts, lid
        rt = ch.rt
        self.wa = ch.sc.wargs(wts, ch.nsl, ch.eid, ch.lim)
        self.wref = ctypes.byref(self.wa)
        self.ca = KN.CArgs(ch.sc.y.data_ptr(), rt.views(8, 8)[4].data_ptr(), rt.ids.data_ptr(), rt.weights.data_ptr(),
                           layer.gain.data_ptr(), layer.norms[4].data_ptr(), float(eps), float(eps), 0, 0)
        self.caref = ctypes.byref(self.ca)
        w1, s1, w2, s2 = layer.w
        self.only = w2 is None  # no dense W2 copy left: always sparse
        # The FC1-only kernel never reads W2.
        self.fc1w = (w1, s1, w2 if w2 is not None else w1, s2 if s2 is not None else s1)
        if ch.frag is not None:
            self.fwa = ch.frag.wargs(wts)
            self.fwref = ctypes.byref(self.fwa)

    def experts(self, q, sf, slot, counters, ctas):
        ch, rt, m = self.ch, self.ch.rt, q.shape[0]
        if FRAG and ch.frag is not None:
            ch.frag.experts(self, q, sf, slot, counters, CTAS or ctas, GRID, FCLR, bool(V2))
            return
        rt.rm.routed_moe_fc1(q, sf, *self.fc1w, slot, self.layer.job, counters, ch.mcd, rt.stage, ch.inter, CTAS or ctas)
        st = KN.stream()
        g = rt.rm.max_ctas(m, 8)
        ch.ctx.pad = 1 if V2 else 0
        KN.ck(ch.L.k1_front(ch.cref, ch.fref, -FGRID if FGRID and FGRID < g else g, st))
        KN.ck((ch.L.k2_w2 if V2 else ch.L.k1_w2)(self.wref, GRID, st))

    def send(self, sh):
        assert sh.dtype == torch.bfloat16 and sh.is_contiguous() and sh.shape[1] == H
        KN.ck(self.ch.L.k1_ssend(self.ch.cref, sh.data_ptr(), sh.shape[0], KN.stream()))

    def combine(self, m, raw=0):
        self.ca.m, self.ca.raw = m, raw
        KN.ck((self.ch.L.k2_comb if V2 else self.ch.L.k1_comb)(self.ch.cref, self.caref, COMB, KN.stream()))

    def parts(self, m):
        """Eager diagnostic: replicated (reduced shared, routed)."""
        self.combine(m, 1)
        torch.cuda.synchronize()
        st = self.ch.box.stage_state
        s = int(st[1])
        view = self.ch.box.tensor.view(torch.int16)[s]
        tok = torch.arange(m, device=view.device)
        own = tok % TP
        t0 = time.monotonic()
        while True:
            a, b = view[own, tok], view[(own + 1) % TP, tok]
            if not bool(((a == -32768) | (b == -32768)).any()):
                break
            if time.monotonic() - t0 > 60:
                raise RuntimeError("sparse W2 parts: timeout")
        r, sh = a.view(torch.bfloat16).clone(), b.view(torch.bfloat16).clone()
        view[own, tok] = -32768
        view[(own + 1) % TP, tok] = -32768
        st[0] = (s + 1) % 3
        torch.cuda.synchronize()
        return sh, r
