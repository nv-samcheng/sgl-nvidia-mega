# SPDX-License-Identifier: Apache-2.0
"""Output-split TP routed experts for Ergo decode over 16 or 32 ranks.

Every rank holds 1/W of each expert: 4096/W rows of FC1 and 8192/W output channels of FC2 over the full
intermediate width. The persistent expert kernel (after vLLM's Ergo specialized decode, vllm-project/vllm#78632)
multicasts its MXFP8 FC1 output to all ranks, so each FC2 value is one full-K FP32 sum rounded once to BF16.
Only per-route sums of squares and the combined slices cross ranks after that.

Each call, every rank supplies R rows and receives the routed output of those rows. All ranks must call with
the same R in the same order.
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
_perm_cache = {}


@cache_once
def _chain(world):
    return load_jit("ergo_spx_chain", str(world), cuda_files=[str(Path(__file__).with_name("chain.cuh").resolve())],
                    cuda_wrappers=[(n, f"ergo_spx::Chain::{n}") for n in ("front", "comb")],
                    extra_cuda_cflags=[f"-DSPX_W={world}"])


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


def _exchange(t, world, all_to_all):
    send = torch.stack(t.view(torch.uint8).chunk(world, dim=1)).contiguous()
    recv = torch.empty_like(send)
    all_to_all(recv, send)
    return recv.view(world * t.shape[0], *recv.shape[2:])


def reshard(w1, s1, w2, s2, world, all_to_all):
    """This rank's row shards of all 256 experts from the EP shards, in the kernel's layout."""
    x = lambda t: _exchange(t, world, all_to_all)
    return (*_shuffle(x(w1), x(s1)), *_shuffle(x(w2), x(s2)))


def max_tiles(total, tile):
    r = total * K
    f = min(E, r)
    return f + (r - f) // tile


class Runtime:
    """Process-wide mailboxes and scratch. Construction is collective over `world`."""

    def __init__(self, world, capacity, device, tiles=(8, 32), small=160, nsend=16):
        """capacity: rows per rank. `small`: up to this many global rows use the smallest tile."""
        self.world = world
        self.rank = rank = dist.get_rank(world)
        self.W = W = dist.get_world_size(world)
        assert W in (16, 32) and 1 <= capacity and capacity * W <= MAX_TOTAL
        from . import wmoe

        self.cap, self.device, self.nsend, self.small = capacity, device, nsend, small
        self.i1, self.nc = I // W, H // W
        self.mod = _chain(W)
        self.tiles = tuple(sorted(tiles))
        self.kern = {t: wmoe.compiled(tile=t, i1=self.i1, n2=self.nc, k2=I, xmode=1, npeer=W, ssq=3, opt=OPT)
                     for t in self.tiles}
        cap = capacity * W
        self.total = cap
        maxt = -(-max(max_tiles(cap, t) for t in self.tiles) // 4) * 4
        rows = -(-max(max_tiles(cap, t) * t for t in self.tiles) // 96) * 96
        nf = self.nc // 128
        sizes = dict(q=2 * cap * H, s=2 * cap * 256, id=2 * cap * 96, bar=256, cnt=maxt * 4, i=rows * I,
                     c=maxt * 16384, qr=2 * rows * W * nf * 4, ob=2 * capacity * H * 2)
        off, o = {}, 0
        for n, sz in sizes.items():
            off[n] = o
            o += -(-sz // 4096) * 4096
        self.mem = symm_mem.empty((o,), dtype=torch.uint8, device=device)
        self.mem.zero_()
        reg = lambda n: self.mem[off[n]:off[n] + sizes[n]]
        reg("qr").view(torch.int32).fill_(-1)
        reg("ob").view(torch.int16).fill_(-32768)
        self.h = symm_mem.rendezvous(self.mem, world)
        peers = [int(p) for p in self.h.buffer_ptrs]
        mc = int(self.h.multicast_ptr or 0)
        if not mc:
            raise RuntimeError("split experts need NVLink multicast over the EP group")
        me = peers[rank]
        self.q, self.s = reg("q").view(2 * cap, H), reg("s").view(2 * cap, 256)
        self.buf = (reg("i").view(rows, I), reg("c").view(maxt, 16384))
        self.y = torch.zeros((rows, self.nc), dtype=torch.bfloat16, device=device)
        i32 = lambda n: torch.zeros(n, dtype=torch.int32, device=device)
        self.st, self.tbase, self.job = i32(32), i32(maxt), i32(2)
        r = cap * K
        self.meta = mt = i32(4 + 2 * maxt + 2 * r + rows + 128)
        self.m = (mt[0:1], mt[4:4 + maxt], mt[4 + maxt:4 + 2 * maxt], mt[4 + 2 * maxt + 2 * r:])
        self.dbg = i32(capacity * K).view(capacity, K)
        raw = struct.pack(f"<{W + 11}q4i", *peers, mc, *[off[n] for n in ("q", "s", "id", "bar", "qr", "ob")],
                          self.st.data_ptr(), self.tbase.data_ptr(), mt.data_ptr(), self.y.data_ptr(),
                          rank, cap, maxt, rows)
        self.cx = torch.frombuffer(bytearray(raw), dtype=torch.int64).clone().to(device)
        tab = [0] * 112
        tab[0:8] = [self.y.data_ptr(), 0, mc + off["i"], mc + off["c"], rank * self.i1 // 128, me + off["cnt"],
                    self.tbase.data_ptr(), mc + off["cnt"]]
        tab[104:109] = [self.st.data_ptr(), me + off["bar"], 0, 0, rank]
        self.tab = torch.tensor(tab, dtype=torch.int64, device=device)
        self.nbytes = o
        torch.cuda.synchronize()
        dist.barrier(group=world)

    def tile_for(self, rows):
        return self.tiles[0] if rows * self.W <= self.small else self.tiles[-1]

    def bind(self, weights, gain, bias, eps, scale):
        return Layer(self, weights, gain, bias, eps, scale)


class Layer:
    def __init__(self, rt, weights, gain, bias, eps, scale):
        self.rt, self.eps, self.scale = rt, float(eps), float(scale)
        n = (E * rt.i1, E * rt.i1, E * rt.nc, E * rt.nc)
        self.w = tuple(t.view(torch.uint8).view(m, -1) for t, m in zip(weights, n))
        self.gain = gain.data[:, rt.rank * rt.nc:(rt.rank + 1) * rt.nc].float().contiguous()
        self.bias = bias.data.float().contiguous()

    def front(self, x, routes, weights=None, nvalid=None, tile=0, dbg=False):
        """routes: fp32 logits [R, 256], or ids [R, 8] with `weights`."""
        rt = self.rt
        tile = tile or rt.tile_for(x.shape[0])
        rt.mod.front(rt.cx, x, routes, weights, self.bias, nvalid, rt.dbg if dbg else None, rt.total,
                     tile.bit_length() - 1, rt.nsend, self.scale)
        return tile

    def run(self, tile, out, ctas=152):
        rt = self.rt
        rt.kern[tile](*self.w, rt.q, rt.s, *rt.buf, rt.tab, *rt.m, rt.job[:1], rt.job[1:], ctas)
        rt.mod.comb(rt.cx, self.gain, out, self.eps)
        return out

    def __call__(self, x, routes, weights=None, nvalid=None, out=None, ctas=152, tile=0, dbg=False):
        tile = self.front(x, routes, weights, nvalid, tile, dbg)
        return self.run(tile, torch.empty_like(x) if out is None else out, ctas)
