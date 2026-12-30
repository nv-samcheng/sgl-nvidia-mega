# SPDX-License-Identifier: Apache-2.0
"""PDL weight-preloading BF16 GEMV for batch-1 MTP decode (M <= 8 rows), y = x @ W^T.

At batch 1 each BF16 linear (KDA qkvbfg / o_proj, MLA q_b / o_proj, ...) follows a latency-bound
phase (KDA cluster recurrence, AR+mHC boundary, sparse MLA) during which HBM is idle. A stock
GEMV launched with programmatic dependent launch (PDL) sits at ``griddepcontrol.wait`` and only
starts streaming its weights once the previous kernel has finished. This kernel instead:

  1. on entry (before ``griddepcontrol.wait``): TMA bulk-copies its CTA's weight rows
     [16*MT rows x K] into shared memory (static weights never depend on the previous kernel);
  2. ``griddepcontrol.wait``; loads x (M x K, L2-resident) into mma B fragments in registers;
     ``griddepcontrol.launch_dependents``;
  3. waits for its weight tile, runs mma.m16n8k16 (BF16 in, FP32 accumulate) over its K slice per
     warp, reduces the 8 warps' partials in shared memory in a fixed order, stores BF16.

So when the CTA is resident during the previous kernel, the weight stream is hidden under it and
the post-dependency time is ~launch tail + a few hundred cycles of smem mma. CTAs that are not
resident yet (more tiles than free SM smem) just stream after they start: always correct.

Numerics: BF16 products are exact in FP32; FP32 accumulation; only the accumulation order
differs from cuBLAS/FlashInfer split-K (Q2). Deterministic (fixed order).
"""

from __future__ import annotations

import ctypes
import functools
from typing import Optional

import torch

WARPS = 8
THREADS = 32 * WARPS

SOURCE = r"""
typedef unsigned int u32;
typedef unsigned long long u64;
typedef unsigned short u16;
#ifndef PG_K
#error PG_K
#endif
#ifndef PG_MT
#define PG_MT 2
#endif
#define PG_R (16 * PG_MT)
#define PG_WARPS 8
#define PG_KW (PG_K / PG_WARPS)          // K slice per warp
#define PG_KS (PG_KW / 16)               // k16 steps per warp
#define PG_ROWB (PG_K * 2 + 16)          // padded smem row stride in bytes (conflict-free ldmatrix)

static __device__ __forceinline__ u32 smem_u32(const void* p) {
  u64 a;
  asm("cvta.to.shared.u64 %0, %1;" : "=l"(a) : "l"((u64)p));
  return (u32)a;
}

extern "C" __global__ void __launch_bounds__(256, 1) preload_gemv(
    const u16* __restrict__ W, const u16* __restrict__ X, u16* __restrict__ Y,
    int N, int ldx, int ldy, int M)
{
  extern __shared__ __align__(128) unsigned char smem[];
  unsigned char* tile = smem;
  u64* bar = (u64*)(smem + PG_R * PG_ROWB);
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int row0 = blockIdx.x * PG_R;
  int rows = N - row0; if (rows > PG_R) rows = PG_R;
  const u32 bar_a = smem_u32(bar);

  // ---- 1. weight tile -> smem, before the dependency wait
  if (tid == 0) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(bar_a) : "memory");
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  }
  __syncthreads();
  if (warp == 0) {
    if (lane == 0) {
      const u32 bytes = (u32)rows * (u32)(PG_K * 2);
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bar_a), "r"(bytes) : "memory");
    }
    __syncwarp();
    for (int r = lane; r < rows; r += 32) {
      const u32 dst = smem_u32(tile + r * PG_ROWB);
      const u64 src = (u64)(W + (u64)(row0 + r) * PG_K);
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                   :: "r"(dst), "l"(src), "r"((u32)(PG_K * 2)), "r"(bar_a) : "memory");
    }
  }

  // ---- 2. dependency, then x into B fragments (n = lane/4 token, k pairs along K)
  asm volatile("griddepcontrol.wait;" ::: "memory");
  const int n = lane >> 2, q = lane & 3;
  u32 b0[PG_KS], b1[PG_KS];
  const int kbase = warp * PG_KW;
#pragma unroll
  for (int s = 0; s < PG_KS; ++s) {
    if (n < M) {
      const u32* xr = (const u32*)(X + (u64)n * ldx + kbase + 16 * s);
      b0[s] = xr[q];
      b1[s] = xr[4 + q];
    } else {
      b0[s] = 0u; b1[s] = 0u;
    }
  }
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");

  // ---- 3. weight tile ready -> mma
  {
    u32 done = 0;
    while (!done) {
      asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }"
                   : "=r"(done) : "r"(bar_a), "r"(0) : "memory");
    }
  }
  float acc[PG_MT][4];
#pragma unroll
  for (int mt = 0; mt < PG_MT; ++mt) {
    acc[mt][0] = acc[mt][1] = acc[mt][2] = acc[mt][3] = 0.f;
    const u32 abase = smem_u32(tile + (mt * 16 + (lane & 15)) * PG_ROWB + (kbase + (lane >> 4) * 8) * 2);
#pragma unroll
    for (int s = 0; s < PG_KS; ++s) {
      u32 a0, a1, a2, a3;
      asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                   : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(abase + 32 * s));
      asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                   "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                   : "+f"(acc[mt][0]), "+f"(acc[mt][1]), "+f"(acc[mt][2]), "+f"(acc[mt][3])
                   : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0[s]), "r"(b1[s]));
    }
  }

  // ---- 4. cross-warp reduction (fixed order) through the (now free) tile smem
  __syncthreads();
  float* red = (float*)smem;   // [WARPS][R][8]
#pragma unroll
  for (int mt = 0; mt < PG_MT; ++mt) {
    const int r = mt * 16 + n;
    red[(warp * PG_R + r) * 8 + 2 * q]           = acc[mt][0];
    red[(warp * PG_R + r) * 8 + 2 * q + 1]       = acc[mt][1];
    red[(warp * PG_R + r + 8) * 8 + 2 * q]       = acc[mt][2];
    red[(warp * PG_R + r + 8) * 8 + 2 * q + 1]   = acc[mt][3];
  }
  __syncthreads();
  for (int i = tid; i < PG_R * 8; i += 256) {
    const int r = i >> 3, t = i & 7;
    if (t < M && r < rows) {
      float s = 0.f;
#pragma unroll
      for (int w = 0; w < PG_WARPS; ++w) s += red[(w * PG_R + r) * 8 + t];
      u16 h;
      asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(h) : "f"(s));
      Y[(u64)t * ldy + row0 + r] = h;
    }
  }
}

// ---------------------------------------------------------------------------------------------
// Streaming variant: persistent CTAs (grid G), 16-row tiles cut into K chunks of SG_KC columns,
// SG_S smem stages. The first SG_S chunks of each CTA load before griddepcontrol.wait; the rest
// stream (double/triple-buffered) after. Lets a GEMV whose weights exceed the free smem still
// hide SG_S chunks per CTA under the previous kernel and stream the rest at full bandwidth.
// ---------------------------------------------------------------------------------------------
#ifdef SG_KC
#define SG_NC (PG_K / SG_KC)
#define SG_ROWB (SG_KC * 2 + 16)
#define SG_KSC (SG_KC / PG_WARPS / 16)
extern "C" __global__ void __launch_bounds__(256, 1) stream_gemv(
    const u16* __restrict__ W, const u16* __restrict__ X, u16* __restrict__ Y,
    int N, int ldx, int ldy, int M)
{
  extern __shared__ __align__(128) unsigned char smem[];
  float* red = (float*)(smem + SG_S * 16 * SG_ROWB);            // [WARPS][16][8]
  u64* full = (u64*)(smem + SG_S * 16 * SG_ROWB + PG_WARPS * 16 * 8 * 4);
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int tiles = (N + 15) >> 4;
  const int G = gridDim.x, bid = blockIdx.x;
  const int my_tiles = bid < tiles ? (tiles - bid + G - 1) / G : 0;
  const int total = my_tiles * SG_NC;

  if (tid == 0) {
    for (int b = 0; b < SG_S; ++b)
      asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(smem_u32(full + b)) : "memory");
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  }
  __syncthreads();

  // issue chunk j into stage j % S (thread 0 only)
#define SG_ISSUE(j) do {                                                                        \
    const int _t = bid + ((j) / SG_NC) * G, _kc = (j) % SG_NC, _b = (j) % SG_S;                  \
    int _rows = N - _t * 16; if (_rows > 16) _rows = 16;                                          \
    const u32 _bar = smem_u32(full + _b);                                                         \
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"                         \
                 :: "r"(_bar), "r"((u32)_rows * (u32)(SG_KC * 2)) : "memory");                    \
    for (int _r = 0; _r < _rows; ++_r) {                                                          \
      const u32 _dst = smem_u32(smem + (_b * 16 + _r) * SG_ROWB);                                 \
      const u64 _src = (u64)(W + (u64)(_t * 16 + _r) * PG_K + _kc * SG_KC);                       \
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" \
                   :: "r"(_dst), "l"(_src), "r"((u32)(SG_KC * 2)), "r"(_bar) : "memory");         \
    }                                                                                             \
  } while (0)

  if (tid == 0) {
    for (int j = 0; j < SG_S && j < total; ++j) SG_ISSUE(j);
  }

  asm volatile("griddepcontrol.wait;" ::: "memory");
  const int n = lane >> 2, q = lane & 3;
  u32 b0[SG_NC][SG_KSC], b1[SG_NC][SG_KSC];
#pragma unroll
  for (int kc = 0; kc < SG_NC; ++kc) {
#pragma unroll
    for (int s = 0; s < SG_KSC; ++s) {
      if (n < M) {
        const u32* xr = (const u32*)(X + (u64)n * ldx + kc * SG_KC + warp * (SG_KC / PG_WARPS) + 16 * s);
        b0[kc][s] = xr[q];
        b1[kc][s] = xr[4 + q];
      } else {
        b0[kc][s] = 0u; b1[kc][s] = 0u;
      }
    }
  }
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");

  for (int ti = 0; ti < my_tiles; ++ti) {
    const int t = bid + ti * G;
    float c0 = 0.f, c1 = 0.f, c2 = 0.f, c3 = 0.f;
#pragma unroll
    for (int kc = 0; kc < SG_NC; ++kc) {
      const int j = ti * SG_NC + kc, b = j % SG_S;
      const u32 parity = (u32)((j / SG_S) & 1);
      const u32 bar = smem_u32(full + b);
      u32 done = 0;
      while (!done) {
        asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }"
                     : "=r"(done) : "r"(bar), "r"(parity) : "memory");
      }
      const u32 abase = smem_u32(smem + (b * 16 + (lane & 15)) * SG_ROWB
                                 + (warp * (SG_KC / PG_WARPS) + (lane >> 4) * 8) * 2);
#pragma unroll
      for (int s = 0; s < SG_KSC; ++s) {
        u32 a0, a1, a2, a3;
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                     : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(abase + 32 * s));
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                     "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                     : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
                     : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0[kc][s]), "r"(b1[kc][s]));
      }
      __syncthreads();   // every warp is done with stage b
      if (tid == 0 && j + SG_S < total) {
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        SG_ISSUE(j + SG_S);
      }
    }
    red[(warp * 16 + n) * 8 + 2 * q]         = c0;
    red[(warp * 16 + n) * 8 + 2 * q + 1]     = c1;
    red[(warp * 16 + n + 8) * 8 + 2 * q]     = c2;
    red[(warp * 16 + n + 8) * 8 + 2 * q + 1] = c3;
    __syncthreads();
    if (tid < 128) {
      const int r = tid >> 3, tk = tid & 7;
      if (tk < M && t * 16 + r < N) {
        float sum = 0.f;
#pragma unroll
        for (int w = 0; w < PG_WARPS; ++w) sum += red[(w * 16 + r) * 8 + tk];
        u16 h;
        asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(h) : "f"(sum));
        Y[(u64)tk * ldy + t * 16 + r] = h;
      }
    }
  }
}
#endif

// Stand-in for a latency-bound phase (e.g. the AR+mHC boundary): CTA 0 spins `ns`
// nanoseconds; it triggers its dependents on entry, as a PDL-friendly boundary kernel does.
extern "C" __global__ void __launch_bounds__(32, 1) spin_ns(u64 ns)
{
  asm volatile("griddepcontrol.wait;" ::: "memory");
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  u64 t0, t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
  do { asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); } while (t - t0 < ns);
}
"""


def smem_bytes(k: int, mt: int) -> int:
    return 16 * mt * (2 * k + 16) + 16


@functools.lru_cache(maxsize=None)
def _kernel(device_index: int, k: int, mt: int):
    from sgl_nvidia_mega.common import jit

    if k % (16 * WARPS) != 0:
        raise ValueError(f"preload_gemv needs K % {16 * WARPS} == 0, got {k}")
    smem = smem_bytes(k, mt)
    if smem > 227 * 1024:
        raise ValueError(f"preload_gemv tile {smem} B exceeds shared memory (K={k}, MT={mt})")
    device = torch.device("cuda", device_index)
    with torch.cuda.device(device):
        torch.zeros(1, device=device)
        major, minor = torch.cuda.get_device_capability(device)
        cubin = jit.compile_source(
            SOURCE, f"preload_gemv_k{k}_mt{mt}", f"sm_{major}{minor}a",
            ("-std=c++17", f"-DPG_K={k}", f"-DPG_MT={mt}"),
        )
        return jit.load(cubin, "preload_gemv", (THREADS, 1, 1), smem)


@functools.lru_cache(maxsize=None)
def _spin_kernel(device_index: int):
    from sgl_nvidia_mega.common import jit

    device = torch.device("cuda", device_index)
    with torch.cuda.device(device):
        torch.zeros(1, device=device)
        major, minor = torch.cuda.get_device_capability(device)
        cubin = jit.compile_source(SOURCE, "preload_gemv_spin", f"sm_{major}{minor}a",
                                   ("-std=c++17", "-DPG_K=128", "-DPG_MT=1"))
        return jit.load(cubin, "spin_ns", (32, 1, 1), 0)


def stream_smem_bytes(kc: int, stages: int) -> int:
    return stages * 16 * (2 * kc + 16) + WARPS * 16 * 8 * 4 + 8 * stages + 16


@functools.lru_cache(maxsize=None)
def _stream_kernel(device_index: int, k: int, kc: int, stages: int):
    from sgl_nvidia_mega.common import jit

    if k % kc or kc % (16 * WARPS):
        raise ValueError(f"stream_gemv: K={k} KC={kc}")
    smem = stream_smem_bytes(kc, stages)
    if smem > 227 * 1024:
        raise ValueError(f"stream_gemv: {smem} B of smem (KC={kc}, S={stages})")
    device = torch.device("cuda", device_index)
    with torch.cuda.device(device):
        torch.zeros(1, device=device)
        major, minor = torch.cuda.get_device_capability(device)
        cubin = jit.compile_source(
            SOURCE, f"stream_gemv_k{k}_kc{kc}_s{stages}", f"sm_{major}{minor}a",
            ("-std=c++17", f"-DPG_K={k}", "-DPG_MT=1", f"-DSG_KC={kc}", f"-DSG_S={stages}"),
        )
        return jit.load(cubin, "stream_gemv", (THREADS, 1, 1), smem)


def stream_gemv(x: torch.Tensor, w: torch.Tensor, out: Optional[torch.Tensor] = None, kc: int = 2048,
                stages: int = 2, grid: Optional[int] = None) -> torch.Tensor:
    """Persistent streaming variant: ``grid`` CTAs (default: min(tiles, SMs)), each preloads its
    first ``stages`` chunks of 16 x ``kc`` weights before the dependency wait."""
    from sgl_nvidia_mega.common import jit

    m, k = x.shape
    n = w.shape[0]
    if w.shape[1] != k or not 1 <= m <= 8 or x.dtype != torch.bfloat16 or w.dtype != torch.bfloat16:
        raise ValueError(f"stream_gemv: x{tuple(x.shape)} w{tuple(w.shape)}")
    if x.stride(-1) != 1 or w.stride(-1) != 1 or w.stride(0) != k or x.stride(0) % 8 or x.data_ptr() % 16 \
            or w.data_ptr() % 16:
        raise ValueError("stream_gemv: needs 16-B aligned, row-contiguous x and contiguous w")
    kc = min(kc, k)
    if out is None:
        out = torch.empty(m, n, device=x.device, dtype=torch.bfloat16)
    tiles = -(-n // 16)
    if grid is None:
        grid = min(tiles, torch.cuda.get_device_properties(x.device).multi_processor_count)
    kern = _stream_kernel(x.device.index, k, kc, stages)
    args = [jit.pointer(w), jit.pointer(x), jit.pointer(out), ctypes.c_int(n), ctypes.c_int(x.stride(0)),
            ctypes.c_int(out.stride(0)), ctypes.c_int(m)]
    jit.launch(kern, (min(grid, tiles), 1, 1), args, torch.cuda.current_stream().cuda_stream)
    return out


def default_mt(k: int) -> int:
    """Rows per CTA = 16*MT; keep the tile <= ~132 KB (one CTA per SM next to a small kernel)."""
    return max(1, min(4, (132 * 1024) // (16 * (2 * k + 16))))


def precompile(k: int, mt: Optional[int] = None, device_index: Optional[int] = None) -> None:
    di = torch.cuda.current_device() if device_index is None else device_index
    _kernel(di, k, mt or default_mt(k))


def preload_gemv(x: torch.Tensor, w: torch.Tensor, out: Optional[torch.Tensor] = None,
                 mt: Optional[int] = None) -> torch.Tensor:
    """y[M, N] = x[M, K] @ w[N, K]^T, BF16 in/out, FP32 accumulate, M <= 8. Graph-capturable
    (compile first, outside capture, with ``precompile``)."""
    from sgl_nvidia_mega.common import jit

    m, k = x.shape
    n, k2 = w.shape
    if k != k2 or m > 8 or m < 1:
        raise ValueError(f"preload_gemv: x{tuple(x.shape)} w{tuple(w.shape)}")
    if x.dtype != torch.bfloat16 or w.dtype != torch.bfloat16:
        raise ValueError("preload_gemv: BF16 only")
    if x.stride(-1) != 1 or w.stride(-1) != 1 or w.stride(0) != k or x.stride(0) % 8 or x.data_ptr() % 16 \
            or w.data_ptr() % 16:
        raise ValueError("preload_gemv: needs 16-B aligned, row-contiguous x and contiguous w")
    mt = mt or default_mt(k)
    if out is None:
        out = torch.empty(m, n, device=x.device, dtype=torch.bfloat16)
    kern = _kernel(x.device.index, k, mt)
    grid = (-(-n // (16 * mt)), 1, 1)
    args = [jit.pointer(w), jit.pointer(x), jit.pointer(out), ctypes.c_int(n), ctypes.c_int(x.stride(0)),
            ctypes.c_int(out.stride(0)), ctypes.c_int(m)]
    jit.launch(kern, grid, args, torch.cuda.current_stream().cuda_stream)
    return out


def spin(ns: int) -> None:
    """Latency-phase stand-in (bench only)."""
    from sgl_nvidia_mega.common import jit

    dev = torch.cuda.current_device()
    jit.launch(_spin_kernel(dev), (1, 1, 1), [ctypes.c_uint64(int(ns))], torch.cuda.current_stream().cuda_stream)
