# SPDX-License-Identifier: Apache-2.0
"""Bit-exact output-split routed experts for Ergo decode over 8, 16 or 32 ranks.

Every rank holds 1/W of each expert: 4096/W rows of FC1 and 8192/W output channels of FC2 over the full
intermediate width. The persistent expert kernel (after vLLM's Ergo specialized decode, vllm-project/vllm#78632,
and g23's output-split variant) multicasts its MXFP8 FC1 output to all ranks, so each FC2 value is one full-K
FP32 sum rounded once to BF16. The per-expert norm and the combine repeat DeepGEMM MegaMoE's arithmetic.

The inputs are the ones MegaMoE's pre-dispatch writes: `x` e4m3 [>=R, 8192], `x_sf` int32 [>=R, 64],
`ids` int64 [>=R, 8] and `wts` fp32 [>=R, 8]. All ranks must call with the same R in the same order.
"""

import struct
from pathlib import Path

import torch
import torch.distributed as dist
import torch.distributed._symmetric_memory as symm_mem

from sglang.kernels.jit.utils import cache_once, load_jit

SGLANG_READS = {"kernels/jit/utils/__init__.py": ("cache_once", "load_jit")}

E, K, H, I = 256, 8, 8192, 4096
MAX_TOTAL = 640
OPT = 1 | 128  # wait for inputs inside the kernel; claim the next job late
# Sum of the 64 per-tile partials. Served: `shared` or `pre` (the same sum, started beside the expert kernel).
# `fixed`, `rev` and `local` are for tests only.
SUMS = {"fixed": 0, "shared": 1, "local": 2, "rev": 3, "pre": 4, "early": 5}
# Receivers of a token's output: its 8-rank group, every rank (tests, fixed R only), or its owner.
DLV = {"group": 0, "all": 1, "owner": 2}
_perm_cache = {}


@cache_once
def _chain(world):
    return load_jit("ergo_xsx8_chain", str(world), cuda_files=[str(Path(__file__).with_name("chain.cuh").resolve())],
                    cuda_wrappers=[(n, f"ergo_xsx8::Chain::{n}") for n in ("front", "comb")],
                    extra_cuda_cflags=[f"-DXSX_W={world}"])


def shuffle(w, s):
    """TRT-LLM row shuffle of packed MXFP4 [n, rows, k/2] and its UE8M0 scales [n, rows, k/32]."""
    from flashinfer.fp4_quantization import nvfp4_block_scale_interleave
    from flashinfer.fused_moe.core import get_w2_permute_indices_with_cache

    wp = get_w2_permute_indices_with_cache(_perm_cache, w[0], 128).to(w.device).long()
    sp = get_w2_permute_indices_with_cache(_perm_cache, s[0], 128, num_elts_per_sf=16).to(s.device).long()
    n, r, c = s.shape
    w = w.index_select(1, wp)
    s = nvfp4_block_scale_interleave(s.index_select(1, sp).reshape(n * r, c)).reshape(n, r, c)
    return w.contiguous(), s.contiguous()


def _exchange(t, world, all_to_all):
    send = torch.stack(t.view(torch.uint8).chunk(world, dim=1)).contiguous()
    recv = torch.empty_like(send)
    all_to_all(recv, send)
    return recv.view(world * t.shape[0], *recv.shape[2:])


def reshard(w1, s1, w2, s2, world, all_to_all):
    """This rank's row shards of all 256 experts from the EP shards, in the kernel's layout."""
    x = lambda t: _exchange(t, world, all_to_all)
    return (*shuffle(x(w1), x(s1)), *shuffle(x(w2), x(s2)))


def max_tiles(total, tile):
    r = total * K
    f = min(E, r)
    return f + (r - f) // tile


class Runtime:
    """Process-wide mailboxes and scratch. Construction is collective over `world`."""

    def __init__(self, world, capacity, device, tiles=(8,), small=160, nsend=16, ctas=150, sums="shared",
                 dlv="group", shape=82, ncta=0, fuse=0, kmax=None, opts=(OPT,)):
        """capacity: rows per rank. `small`: up to this many global rows use the smallest tile."""
        self.world = world
        self.rank = rank = dist.get_rank(world)
        self.W = W = dist.get_world_size(world)
        assert W in (8, 16, 32) and 1 <= capacity and capacity * W <= MAX_TOTAL
        from . import wmoe

        self.cap, self.device, self.nsend, self.small = capacity, device, nsend, small
        self.ctas, self.sums, self.dlv, self.shape, self.ncta, self.fuse = ctas, sums, dlv, shape, ncta, fuse
        self.i1, self.nc = I // W, H // W
        self.mod = _chain(W)
        self.tiles = tuple(sorted(tiles))
        self.opt = opts[0]
        self.kern = {(t, o): wmoe.compiled(tile=t, i1=self.i1, n2=self.nc, k2=I, xmode=1, npeer=W, ssq=4, opt=o)
                     for t in self.tiles for o in opts}
        cap = capacity * W
        self.total = cap
        lim = {t: min(cap, (kmax or {}).get(t, cap)) for t in self.tiles}
        self.lim = lim
        maxt = -(-max(max_tiles(lim[t], t) for t in self.tiles) // 4) * 4
        rows = -(-max(max_tiles(lim[t], t) * t for t in self.tiles) // 96) * 96
        self.maxt, self.rows = maxt, rows
        obrows = cap if dlv == "all" else capacity * 8
        sizes = dict(q=2 * cap * H, s=2 * cap * 256, id=2 * cap * 96, bar=256, cnt=maxt * 4, i=rows * I,
                     c=maxt * 16384, qr=2 * rows * 256, tot=2 * cap * 32, ob=2 * obrows * H * 2)
        off, o = {}, 0
        for n, sz in sizes.items():
            off[n] = o
            o += -(-sz // 4096) * 4096
        self.off, self.sizes = off, sizes
        self.mem = symm_mem.empty((o,), dtype=torch.uint8, device=device)
        self.mem.zero_()
        reg = self.reg
        self.clear()
        self.h = symm_mem.rendezvous(self.mem, world)
        peers = [int(p) for p in self.h.buffer_ptrs]
        mc = int(self.h.multicast_ptr or 0)
        if not mc:
            raise RuntimeError("output-split experts need NVLink multicast over the EP group")
        me = peers[rank]
        self.q, self.s = reg("q").view(2 * cap, H), reg("s").view(2 * cap, 256)
        self.buf = (reg("i").view(rows, I), reg("c").view(maxt, 16384))
        self.y = torch.zeros((rows, self.nc), dtype=torch.bfloat16, device=device)
        self.acc = torch.zeros(cap * K, dtype=torch.float32, device=device)
        i32 = lambda n: torch.zeros(n, dtype=torch.int32, device=device)
        self.st, self.tbase, self.job = i32(32), i32(maxt), i32(2)
        r = cap * K
        self.meta = mt = i32(4 + 2 * maxt + 2 * r + rows + 128)
        self.m = (mt[0:1], mt[4:4 + maxt], mt[4 + maxt:4 + 2 * maxt], mt[4 + 2 * maxt + 2 * r:])
        self.perm = mt[4 + 2 * maxt:4 + 2 * maxt + r]
        raw = struct.pack(f"<{W + 13}q8i", *peers, mc, *[off[n] for n in ("q", "s", "id", "bar", "qr", "tot", "ob")],
                          self.st.data_ptr(), self.tbase.data_ptr(), mt.data_ptr(), self.y.data_ptr(),
                          self.acc.data_ptr(), rank, cap, maxt, rows, obrows, 0, 0, 0)
        self.cx = torch.frombuffer(bytearray(raw), dtype=torch.int64).clone().to(device)
        tab = [0] * 112
        tab[0:8] = [self.y.data_ptr(), 0, mc + off["i"], mc + off["c"], rank * self.i1 // 128, me + off["cnt"],
                    self.tbase.data_ptr(), mc + off["cnt"]]
        tab[104:109] = [self.st.data_ptr(), me + off["bar"], 0, 0, rank]
        self.tab = torch.tensor(tab, dtype=torch.int64, device=device)
        self.nbytes = o
        torch.cuda.synchronize()
        dist.barrier(group=world)

    def reg(self, n):
        return self.mem[self.off[n]:self.off[n] + self.sizes[n]]

    def clear(self):
        for n in ("qr", "tot", "ob"):
            self.reg(n).view(torch.int32).fill_(-1)

    def tile_for(self, rows):
        return self.tiles[0] if rows * self.W <= self.small else self.tiles[-1]

    def bind(self, weights, gain, eps):
        return Layer(self, weights, gain, eps)


class Layer:
    def __init__(self, rt, weights, gain, eps):
        self.rt, self.eps = rt, float(eps)
        n = (E * rt.i1, E * rt.i1, E * rt.nc, E * rt.nc)
        self.w = tuple(t.view(torch.uint8).view(m, -1) for t, m in zip(weights, n))
        self.gain = gain.data[:, rt.rank * rt.nc:(rt.rank + 1) * rt.nc].float().contiguous()

    def front(self, x, x_sf, ids, wts, rows, tile=0, nsend=0):
        rt = self.rt
        tile = tile or rt.tile_for(rows)
        assert rows * rt.W <= rt.lim[tile]
        rt.mod.front(rt.cx, x, x_sf, ids, wts, rows, rt.total, tile.bit_length() - 1, nsend or rt.nsend)
        return tile

    def experts(self, tile, ctas=0, opt=0):
        rt = self.rt
        rt.kern[tile, opt or rt.opt](*self.w, rt.q, rt.s, *rt.buf, rt.tab, *rt.m, rt.job[:1], rt.job[1:], ctas or rt.ctas)

    def comb(self, rows, out, sums=None, dlv=None, shape=0, ncta=None, fuse=None, dbg=None):
        rt = self.rt
        rt.mod.comb(rt.cx, self.gain, out, dbg, rows, self.eps, SUMS[sums or rt.sums], DLV[dlv or rt.dlv],
                    shape or rt.shape, rt.ncta if ncta is None else ncta, rt.fuse if fuse is None else fuse)
        return out

    def run(self, tile, rows, out, ctas=0, opt=0, **kw):
        self.experts(tile, ctas, opt)
        return self.comb(rows, out, **kw)

    def __call__(self, x, x_sf, ids, wts, rows, out, tile=0, nsend=0, **kw):
        return self.run(self.front(x, x_sf, ids, wts, rows, tile, nsend), rows, out, **kw)
