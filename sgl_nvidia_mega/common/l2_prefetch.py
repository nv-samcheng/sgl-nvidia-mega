# SPDX-License-Identifier: Apache-2.0
"""L2 prefetch of static weights, issued on a side stream during latency-bound phases.

At batch 1 the decode step alternates bandwidth-bound GEMV/MoE phases with latency-bound
phases (fused AR+mHC boundaries, KDA cluster core, routing, sparse MLA, indexer top-k) during
which HBM is almost idle. ``prefetch`` warms L2 with (part of) the *next* bandwidth-bound op's
weights during such a phase, so the next op streams fewer bytes from HBM.

* Kernel: ``cp.async.bulk.prefetch.L2.global`` (TMA bulk prefetch, sm_90+), or per-128-byte
  ``prefetch.global.L2::evict_last`` (``use_bulk=False``). It issues the prefetches and exits; the
  data moves into L2 asynchronously. Nothing is read into registers or written anywhere, so
  enabling it cannot change any result (bit-exact by construction): it only changes where the
  consumer's loads are served from.
* "head" ranges prefetch the first bytes of each tensor. "strided" ranges prefetch the first
  ``seg`` bytes of every ``period`` bytes, i.e. a uniform fraction of every row block, so every CTA
  of a statically-partitioned GEMV gets the same share of L2 hits (a GEMV's time is its slowest
  CTA, so a head prefetch that speeds up only the CTAs owning the first rows buys little).
* Launched WITHOUT programmatic dependent launch: on the side stream it must start only after
  the op that precedes the latency phase has finished (else it would compete with that op's
  stream and be evicted by it), and it never delays the main stream.

Self-contained: needs only torch and cuda-python (NVRTC + driver), both in the image.
"""

from __future__ import annotations

import ctypes
import functools
import logging
import os
from typing import Iterable, List, NamedTuple, Optional, Sequence

import torch

THREADS = 128
MAX_RANGES_PER_LAUNCH = 4
MAX_BULK_BYTES = 64 * 1024  # bytes per bulk prefetch instruction (conservative)
LINE = 128

SOURCE = r"""
typedef unsigned long long u64;
extern "C" __global__ void __launch_bounds__(128) l2_prefetch_ranges(
    u64 b0, u64 n0, u64 p0, u64 s0,
    u64 b1, u64 n1, u64 p1, u64 s1,
    u64 b2, u64 n2, u64 p2, u64 s2,
    u64 b3, u64 n3, u64 p3, u64 s3,
    int use_bulk)
{
    const u64 tid = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    const u64 nthr = (u64)gridDim.x * blockDim.x;
    const u64 bs[4] = {b0, b1, b2, b3};
    const u64 ns[4] = {n0, n1, n2, n3};
    const u64 ps[4] = {p0, p1, p2, p3};
    const u64 ss[4] = {s0, s1, s2, s3};
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        const u64 n = ns[r], period = ps[r], seg = ss[r];
        if (n == 0 || period == 0 || seg == 0) continue;
        const u64 nseg = (n + period - 1) / period;
        for (u64 i = tid; i < nseg; i += nthr) {
            const u64 off = i * period;
            u64 len = n - off;
            if (len > seg) len = seg;
            const u64 addr = bs[r] + off;
            if (use_bulk) {
                const unsigned int sz = (unsigned int)(len & ~15ull);
                if (sz) {
                    asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;"
                                 :: "l"(addr), "r"(sz) : "memory");
                }
            } else {
                for (u64 o = 0; o < len; o += 128) {
                    asm volatile("prefetch.global.L2::evict_last [%0];" :: "l"(addr + o));
                }
            }
        }
    }
}
"""


class Range(NamedTuple):
    """Prefetch [base + i*period, base + i*period + seg) for every i with i*period < nbytes."""

    base: int
    nbytes: int
    period: int
    seg: int


def _round_down(x: int, a: int) -> int:
    return (x // a) * a


def _span(t: torch.Tensor) -> tuple[int, int]:
    """(ptr, nbytes) of the memory a tensor's elements live in (contiguous or not)."""
    if t.is_contiguous():
        return t.data_ptr(), t.numel() * t.element_size()
    st = t.untyped_storage()
    return st.data_ptr(), st.nbytes()


def unique_spans(tensors: Iterable[Optional[torch.Tensor]]) -> List[tuple[int, int]]:
    out, seen = [], set()
    for t in tensors:
        if t is None or not isinstance(t, torch.Tensor) or not t.is_cuda or t.numel() == 0:
            continue
        ptr, nb = _span(t)
        if ptr in seen:
            continue
        seen.add(ptr)
        out.append((ptr, nb))
    return out


def head_ranges(spans: Sequence[tuple[int, int]], budget: int) -> List[Range]:
    """The first ``budget`` bytes of the spans, in order."""
    out = []
    left = budget
    for ptr, nb in spans:
        if left < LINE:
            break
        base = _round_down(ptr, 16)
        take = _round_down(min(nb + (ptr - base), left), LINE)
        if take <= 0:
            continue
        out.append(Range(base, take, MAX_BULK_BYTES, MAX_BULK_BYTES))
        left -= take
    return out


def strided_ranges(spans: Sequence[tuple[int, int]], budget: int, period: int = 4096) -> List[Range]:
    """A uniform fraction min(1, budget/total) of every ``period`` bytes of every span."""
    total = sum(nb for _, nb in spans)
    if total <= 0 or budget < LINE:
        return []
    if budget >= total:
        return head_ranges(spans, total + LINE * len(spans))
    seg = _round_down(int(period * budget / total), LINE)
    if seg <= 0:
        return []
    out = []
    for ptr, nb in spans:
        base = _round_down(ptr, 16)
        out.append(Range(base, nb + (ptr - base), period, seg))
    return out


def ranges_bytes(ranges: Sequence[Range]) -> int:
    tot = 0
    for r in ranges:
        full, rem = divmod(r.nbytes, r.period)
        tot += full * min(r.seg, r.period) + min(rem, r.seg)
    return tot


@functools.lru_cache(maxsize=None)
def _kernel(device_index: int):
    from sgl_nvidia_mega.common import jit

    device = torch.device("cuda", device_index)
    with torch.cuda.device(device):
        torch.zeros(1, device=device)  # make the primary context current
        major, minor = torch.cuda.get_device_capability(device)
        cubin = jit.compile_source(SOURCE, "l2_prefetch_ranges", f"sm_{major}{minor}a", ("-std=c++17",))
        return jit.load(cubin, "l2_prefetch_ranges", (THREADS, 1, 1), 0)


def precompile(device_index: Optional[int] = None) -> None:
    _kernel(torch.cuda.current_device() if device_index is None else device_index)


def _launch_group(kernel, group: Sequence[Range], stream: int, use_bulk: bool, max_ctas: int) -> None:
    from sgl_nvidia_mega.common import jit

    cu = jit.driver()
    nseg = 0
    flat = []
    for r in list(group) + [Range(0, 0, 0, 0)] * (MAX_RANGES_PER_LAUNCH - len(group)):
        if r.nbytes:
            nseg += -(-r.nbytes // r.period) * (1 if use_bulk else max(1, r.seg // LINE))
        flat += [ctypes.c_uint64(r.base), ctypes.c_uint64(r.nbytes), ctypes.c_uint64(r.period),
                 ctypes.c_uint64(r.seg)]
    flat.append(ctypes.c_int(1 if use_bulk else 0))
    grid = max(1, min(max_ctas, -(-nseg // (THREADS * 4))))
    addresses = [ctypes.addressof(a) for a in flat]
    params = (ctypes.c_void_p * len(addresses))(*addresses)
    jit.check(
        cu.cuLaunchKernel(kernel.function, grid, 1, 1, THREADS, 1, 1, 0, cu.CUstream(stream),
                          ctypes.addressof(params), 0),
        "cuLaunchKernel(l2_prefetch_ranges)",
    )


def prefetch(ranges: Sequence[Range], stream: Optional[torch.cuda.Stream] = None,
             use_bulk: bool = True, max_ctas: int = 16) -> None:
    """Launch the prefetch of ``ranges`` on ``stream`` (default: current). Graph-capturable."""
    ranges = [r for r in ranges if r.nbytes > 0 and r.seg > 0]
    if not ranges:
        return
    stream = stream if stream is not None else torch.cuda.current_stream()
    kernel = _kernel(stream.device.index if stream.device.index is not None else torch.cuda.current_device())
    for i in range(0, len(ranges), MAX_RANGES_PER_LAUNCH):
        _launch_group(kernel, ranges[i:i + MAX_RANGES_PER_LAUNCH], stream.cuda_stream, use_bulk, max_ctas)


# ---------------------------------------------------------------------------------------------
# Fast many-CTA issuer (R2). The legacy kernel above issues from <= 16 CTAs and measured only
# ~250 GB/s (kbench2 l2pf), far too slow to warm a 50 MB weight inside a ~10 us AR+mHC window.
# ``l2_stream_ranges`` spreads the ranges over every SM:
#   mode 0 "ld"      ld.global.nc.L1::no_allocate v4 loads, L2 evict_normal (data really moves;
#                    8 x 16 B in flight per lane, 512 B per warp step); results are folded into a
#                    register that is never stored (the condition is never true).
#   mode 1 "ldlast"  same with L2::evict_last.
#   mode 2 "pl2"     prefetch.global.L2 per 128 B line (fire and forget), evict_normal.
#   mode 3 "pl2last" prefetch.global.L2::evict_last.
#   mode 4 "bulk"    cp.async.bulk.prefetch.L2 in 4 KB chunks, one chunk per thread step.
# Ranges come from a device table [n, 4] int64 (base, nbytes, period, seg), so one launch covers
# any number of tensors and the launch is graph-capturable with stable arguments. Nothing is
# written: every consumer result is bit-identical with the prefetch on or off.
# ---------------------------------------------------------------------------------------------
FAST_THREADS = 512
FAST_MODES = {"ld": 0, "ldlast": 1, "pl2": 2, "pl2last": 3, "bulk": 4}
FAST_SOURCE = r"""
typedef unsigned long long u64;
#define UNROLL 8
extern "C" __global__ void __launch_bounds__(512) l2_stream_ranges(
    const long long* __restrict__ table, int nranges, int mode, unsigned int* __restrict__ sink)
{
    const int lane = threadIdx.x & 31;
    const u64 gwarp = ((u64)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const u64 nwarps = ((u64)gridDim.x * blockDim.x) >> 5;
    const u64 gtid = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    const u64 nthr = (u64)gridDim.x * blockDim.x;
    unsigned int acc = 0;
    u64 pol;
    asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol));
    for (int r = 0; r < nranges; ++r) {
        const u64 base = (u64)table[4 * r + 0];
        const u64 n = (u64)table[4 * r + 1];
        const u64 period = (u64)table[4 * r + 2];
        u64 seg = (u64)table[4 * r + 3];
        if (n == 0 || period == 0 || seg == 0) continue;
        if (seg > n) seg = n;
        if (seg > period) seg = period;
        const u64 nseg = (n + period - 1) / period;
        if (mode <= 1) {
            // unit = 512 B (one warp step of 32 x 16 B)
            const u64 upseg = (seg + 511) / 512;
            const u64 nunits = nseg * upseg;
            for (u64 u0 = gwarp; u0 < nunits; u0 += nwarps * UNROLL) {
                unsigned int v[UNROLL][4];
#pragma unroll
                for (int j = 0; j < UNROLL; ++j) {
                    v[j][0] = v[j][1] = v[j][2] = v[j][3] = 0u;
                    const u64 u = u0 + (u64)j * nwarps;
                    if (u < nunits) {
                        const u64 s = u / upseg;
                        const u64 within = (u - s * upseg) * 512 + (u64)lane * 16;
                        u64 len = n - s * period;
                        if (len > seg) len = seg;
                        if (within + 16 <= len) {
                            const u64 a = base + s * period + within;
                            if (mode == 0) {
                                asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
                                             : "=r"(v[j][0]), "=r"(v[j][1]), "=r"(v[j][2]), "=r"(v[j][3]) : "l"(a));
                            } else {
                                asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
                                             : "=r"(v[j][0]), "=r"(v[j][1]), "=r"(v[j][2]), "=r"(v[j][3]) : "l"(a), "l"(pol));
                            }
                        }
                    }
                }
#pragma unroll
                for (int j = 0; j < UNROLL; ++j) acc ^= v[j][0] ^ v[j][1] ^ v[j][2] ^ v[j][3];
            }
        } else if (mode <= 3) {
            // unit = 128 B line, one per thread
            const u64 lpseg = (seg + 127) / 128;
            const u64 nunits = nseg * lpseg;
            for (u64 u = gtid; u < nunits; u += nthr) {
                const u64 s = u / lpseg;
                const u64 within = (u - s * lpseg) * 128;
                u64 len = n - s * period;
                if (len > seg) len = seg;
                if (within < len) {
                    const u64 a = base + s * period + within;
                    if (mode == 2) asm volatile("prefetch.global.L2 [%0];" :: "l"(a));
                    else asm volatile("prefetch.global.L2::evict_last [%0];" :: "l"(a));
                }
            }
        } else {
            // unit = 4 KB chunk (or the segment, if shorter), one per thread
            const u64 cpseg = (seg + 4095) / 4096;
            const u64 nunits = nseg * cpseg;
            for (u64 u = gtid; u < nunits; u += nthr) {
                const u64 s = u / cpseg;
                const u64 within = (u - s * cpseg) * 4096;
                u64 len = n - s * period;
                if (len > seg) len = seg;
                if (within < len) {
                    u64 sz = len - within;
                    if (sz > 4096) sz = 4096;
                    sz &= ~15ull;
                    const u64 a = (base + s * period + within) & ~15ull;
                    if (sz) asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(a), "r"((unsigned int)sz) : "memory");
                }
            }
        }
    }
    if (acc == 0x9e3779b9u && sink != 0) sink[0] = acc;  // keeps the loads alive; never true in practice
}
"""


@functools.lru_cache(maxsize=None)
def _fast_kernel(device_index: int):
    from sgl_nvidia_mega.common import jit

    device = torch.device("cuda", device_index)
    with torch.cuda.device(device):
        torch.zeros(1, device=device)
        major, minor = torch.cuda.get_device_capability(device)
        cubin = jit.compile_source(FAST_SOURCE, "l2_stream_ranges", f"sm_{major}{minor}a", ("-std=c++17",))
        return jit.load(cubin, "l2_stream_ranges", (FAST_THREADS, 1, 1), 0)


def fast_precompile(device_index: Optional[int] = None) -> None:
    _fast_kernel(torch.cuda.current_device() if device_index is None else device_index)


# Optional SM103 PL2 issuer.  The eager planner cuts each weight span into
# disjoint tiles.  A CTA takes a single 16-byte descriptor from launch
# parameters.  Its warps issue lines for eight segments each, with no loop
# over other weights, integer division or fetch from a global range table.
# Set SGLANG_NVIDIA_MEGA_L2_PREFETCH_TILED=1 before building the plans.
# Set it to 2 to additionally specialize fully populated, ten-line DSA
# periods.  The addresses are always calculated from the live plan.
# Only mode pl2 with automatic CTA count is eligible.  Other modes and
# unrepresentable plans continue to use the existing table-driven kernel.
_TILE_SEGMENTS = 128
_TILE_CAPACITY = 256
_TILE_THREADS = 4 * _TILE_SEGMENTS
_TILE_SOURCE = r"""
using u64 = unsigned long long;
struct Tile { u64 base; unsigned period; unsigned short segments, lines; };
struct Plan { Tile tiles[256]; };
static_assert(sizeof(Plan) == 4096, "bad launch parameter layout");
extern "C" __global__ void __launch_bounds__(512) l2_pl2_tiles(const __grid_constant__ Plan plan) {
    const Tile t = plan.tiles[blockIdx.x];
    const unsigned s = threadIdx.x >> 2;
    const unsigned col = threadIdx.x & 3;
    if (s >= t.segments) return;
    const u64 base = t.base + u64(s) * t.period;
    #pragma unroll
    for (unsigned i = 0; i < 32; i += 4) {
        if (col + i < t.lines) {
            const u64 addr = base + (col + i) * 128;
            asm volatile("prefetch.global.L2 [%0];" :: "l"(addr));
        }
    }
}
"""


_STRIP_SOURCE = r"""
using u64 = unsigned long long;
struct StripPlan { u64 bases[256]; };
static_assert(sizeof(StripPlan) == 2048, "bad launch parameter layout");
extern "C" __global__ void __launch_bounds__(256) l2_pl2_strips(const __grid_constant__ StripPlan plan) {
    // Two lanes per 4 KiB period, exactly ten 128-byte lines.
    const unsigned s = threadIdx.x >> 1;
    const unsigned col = threadIdx.x & 1;
    const u64 base = plan.bases[blockIdx.x] + s * 4096 + col * 128;
    #pragma unroll
    for (unsigned i = 0; i < 10; i += 2) {
        const u64 addr = base + i * 128;
        asm volatile("prefetch.global.L2 [%0];" :: "l"(addr));
    }
}
"""


class _Tile(ctypes.Structure):
    _fields_ = [("base", ctypes.c_uint64), ("period", ctypes.c_uint32),
                ("segments", ctypes.c_uint16), ("lines", ctypes.c_uint16)]


def _plan_tiles(ranges: Sequence[Range]):
    """Partition precisely the lines issued by mode pl2, including short last periods."""
    tiles = []
    for base, n, period, seg in ranges:
        if n <= 0 or seg <= 0:
            continue
        if not (0 < period < 1 << 32 and base > 0 and base + n <= 1 << 64):
            return None
        seg = min(seg, period)
        # head_ranges describes a contiguous span as 64 KiB periods.
        if n <= seg or (seg == period and period % LINE == 0):
            period = seg = 4096
        if seg > 4096:
            return None
        full, tail = divmod(n, period)
        lines = (seg + LINE - 1) // LINE
        tail_lines = (min(tail, seg) + LINE - 1) // LINE
        if tail_lines == lines:
            full += 1
            tail_lines = 0
        count = (full + _TILE_SEGMENTS - 1) // _TILE_SEGMENTS
        if len(tiles) + count + bool(tail_lines) > _TILE_CAPACITY:
            return None
        for i in range(0, full, _TILE_SEGMENTS):
            tiles.append(_Tile(base + i * period, period, min(full - i, _TILE_SEGMENTS), lines))
        if tail_lines:
            tiles.append(_Tile(base + full * period, period, 1, tail_lines))
    if not tiles:
        return None
    return len(tiles), (_Tile * _TILE_CAPACITY)(*tiles)


def _plan_strips(tiles):
    """Use only full 128-segment tiles with ten lines per 4 KiB period."""
    count, descriptors = tiles
    if any(t.period != 4096 or t.segments != 128 or t.lines != 10 for t in descriptors[:count]):
        return None
    return count, (ctypes.c_uint64 * _TILE_CAPACITY)(*(t.base for t in descriptors[:count]))


@functools.lru_cache(maxsize=None)
def _tile_kernel(device_index: int, strip: bool):
    from sgl_nvidia_mega.common import jit

    with torch.cuda.device(device_index):
        try:
            if strip:
                source, symbol, threads = _STRIP_SOURCE, "l2_pl2_strips", 256
            else:
                source, symbol, threads = _TILE_SOURCE, "l2_pl2_tiles", _TILE_THREADS
            cubin = jit.compile_source(source, symbol, "sm_103a", ("-std=c++17",))
            kernel = jit.load(cubin, symbol, (threads, 1, 1), 0)
        except (RuntimeError, OSError) as exc:
            logging.getLogger(__name__).warning("PL2 tile setup failed, reverting to range table: %s", exc)
            return None
        logging.getLogger(__name__).info("SM103 PL2 %s ready on device %d", symbol, device_index)
        return kernel


class FastPlan:
    """Device-resident range table for ``l2_stream_ranges`` (build eagerly, outside capture)."""

    def __init__(self, ranges: Sequence[Range], device: torch.device):
        rows = [[int(r.base), int(r.nbytes), int(r.period), int(r.seg)] for r in ranges
                if r.nbytes > 0 and r.seg > 0]
        self.n = len(rows)
        self.nbytes = ranges_bytes(ranges)
        self.table = torch.tensor(rows if rows else [[0, 0, 0, 0]], dtype=torch.int64, device=device)
        self.tiles = None
        tiled = os.getenv("SGLANG_NVIDIA_MEGA_L2_PREFETCH_TILED")
        if (tiled in ("1", "2")
                and self.table.is_cuda and torch.cuda.get_device_capability(self.table.device) == (10, 3)
                and not torch.cuda.is_current_stream_capturing()):
            self.tiles = _plan_tiles(ranges)
            if self.tiles is not None:
                strip = _plan_strips(self.tiles) if tiled == "2" else None
                self.tiles = strip or self.tiles
                self.tile_kernel = _tile_kernel(self.table.device.index, strip is not None)
                if self.tile_kernel is None:
                    self.tiles = None


def fast_prefetch(plan: FastPlan, stream: Optional[torch.cuda.Stream] = None, mode: str = "ld",
                  ctas: int = 0) -> None:
    """Launch the many-CTA prefetch of ``plan`` on ``stream`` (no PDL). Graph-capturable."""
    if plan.n == 0:
        return
    from sgl_nvidia_mega.common import jit

    stream = stream if stream is not None else torch.cuda.current_stream()
    dev = stream.device.index if stream.device.index is not None else torch.cuda.current_device()
    if plan.tiles is not None and mode == "pl2" and ctas <= 0 and dev == plan.table.device.index:
        grid, tiles = plan.tiles
        params = (ctypes.c_void_p * 1)(ctypes.addressof(tiles))
        cu = jit.driver()
        jit.check(
            cu.cuLaunchKernel(plan.tile_kernel.function, grid, 1, 1, *plan.tile_kernel.block, 0,
                              cu.CUstream(stream.cuda_stream), ctypes.addressof(params), 0),
            "cuLaunchKernel(SM103 PL2)",
        )
        return
    kernel = _fast_kernel(dev)
    if ctas <= 0:
        ctas = torch.cuda.get_device_properties(dev).multi_processor_count
    cu = jit.driver()
    args = [ctypes.c_uint64(plan.table.data_ptr()), ctypes.c_int(plan.n),
            ctypes.c_int(FAST_MODES[mode]), ctypes.c_uint64(0)]
    params = (ctypes.c_void_p * len(args))(*[ctypes.addressof(a) for a in args])
    jit.check(
        cu.cuLaunchKernel(kernel.function, int(ctas), 1, 1, FAST_THREADS, 1, 1, 0,
                          cu.CUstream(stream.cuda_stream), ctypes.addressof(params), 0),
        "cuLaunchKernel(l2_stream_ranges)",
    )


class SideStreamPrefetcher:
    """Forks a side stream off the current stream, prefetches there, joins lazily.

    ``issue`` makes the side stream wait for everything already queued on the current stream
    (so the prefetch starts when the preceding op is done) and launches the prefetch there; the
    current stream does NOT wait for it. ``join`` makes the current stream wait for the side
    stream (call it before a CUDA-graph capture ends, e.g. at the end of every decoder layer;
    by then the prefetch kernels have long retired, so the join costs no time)."""

    def __init__(self, device: torch.device, use_bulk: bool = True, max_ctas: int = 16,
                 issuer: str = "legacy", fast_ctas: int = 0):
        self.stream = torch.cuda.Stream(device=device)
        self.use_bulk = use_bulk
        self.max_ctas = max_ctas
        self.issuer = issuer  # "legacy" (l2_prefetch_ranges) or a FAST_MODES key
        self.fast_ctas = fast_ctas
        self.pending = False
        self.issued = 0

    def issue(self, ranges: Sequence[Range]) -> None:
        if not ranges:
            return
        cur = torch.cuda.current_stream()
        self.stream.wait_stream(cur)
        if isinstance(ranges, FastPlan):
            fast_prefetch(ranges, self.stream, self.issuer, self.fast_ctas)
        else:
            prefetch(ranges, self.stream, self.use_bulk, self.max_ctas)
        self.pending = True
        self.issued += 1

    def join(self) -> None:
        if self.pending:
            torch.cuda.current_stream().wait_stream(self.stream)
            self.pending = False


def env_mb(name: str, default: float) -> int:
    raw = os.environ.get(name, "").strip()
    try:
        return int(float(raw) * (1 << 20)) if raw else int(default * (1 << 20))
    except ValueError:
        return int(default * (1 << 20))
