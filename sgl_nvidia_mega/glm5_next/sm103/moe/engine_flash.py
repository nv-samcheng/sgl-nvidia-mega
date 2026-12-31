# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Persistent SM103 NVFP4 MoE engine for GLM-5.3-Flash:
  E = 288, H = 4096, top_k = 8, inter in {128 (TP16), 256 (TP8), 512 (TP4), 1024 (TP2)},
  M <= 32, exact swiglu_limit = 10.0 clamping in FP32 registers.

Key SM103 architectural properties for H = 4096 (K_CTA = 1024, 4-CTA cluster):
- FC1 = 2 ring chunks (36,864 B each, 16 tcgen05 NVFP4 MMAs 128x8x64 per CTA)
- FC2 = 1 ring chunk (36,864 B = 8 tiles of 128 rows, 8 tcgen05 NVFP4 MMAs per CTA)
  -> EVERY ring chunk is uniformly BIG = 36,864 B (zero partial tail chunks!)
- Exact swiglu_limit = 10.0 in FP32 registers inside routed_h:
    gate = min(gate, 10.0)          (upper clamp only)
    up   = clamp(up, -10.0, +10.0)  (symmetric clamp)
    out  = silu(gate) * up
- 288 threads (9 warps) = exact 1-thread-per-expert in-SMEM tile packing (~0.5 us)
- Deferred FP32 accumulation (out_fp32 [M, 4096]) compatible with fused 1-shot
  AR + mHC in-place zeroing, plus standalone PDL Fp32ZeroToBf16 finalizer.
"""

from __future__ import annotations

from sgl_nvidia_mega import agentx

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Int64, Uint8, Uint32, Uint64
from cutlass.experimental.cuda import (
    TensorMap,
    TensorMapL2Promotion,
    TensorMapSwizzle,
    create_tensor_map_tiled,
)
from cutlass.memory import SmemAllocator

from . import ptx_helpers as P
from .constants import HIDDEN, NUM_EXPERTS, SWIGLU_LIMIT, TOP_K
from .routing import PER_LANE, top8_rows_288

# ------------------------------------------------------------------ H=4096 cluster geometry
CLUSTER = 4
K_CTA = HIDDEN // CLUSTER  # 1024
FC1_BYTES = HIDDEN // 2  # 2048 B per FC1 row
FC1_SF = HIDDEN // 16  # 256 scales per FC1 row
FC1_CHUNKS = 2  # 4 col-blocks/CTA = 2 chunks of 2 slots
FC2_TILES = 8  # 1024 / 128 = 8 output tiles per CTA
SLOT = 18432  # 16 KiB weights + 2 KiB scales (4 tiles)
BIG = 2 * SLOT  # 36,864 B = 1 ring chunk (both FC1 and FC2!)
FC2_RECORD = BIG  # 36,864 B per (expert, quarter, CTA)
RING = 4
LOOKAHEAD = 2
H_BUFS = LOOKAHEAD + 1  # 3
REQ_ROWS = 4
H_BUF = 768  # 256 B h-image + 512 B scale atom

THREADS = 288  # 9 warps = exact match for NUM_EXPERTS = 288!
RECV_BUFS = 4
X_SLOTS = 2
X_BYTES = 4096  # 32 K-cores x 8 rows x 16 B
XSF_BYTES = 2048  # 16 scale-blocks x 128 B
X_SLOT_STRIDE = X_BYTES + XSF_BYTES  # 6144 B (1024-byte aligned)
MAX_TILES = 256  # max M*top_k = 32*8 = 256

# Shared memory layout (1024-byte aligned base, total ~204.5 KiB <= 227 KiB)
OFF_RING = 0  # 4 * 36864 = 147,456 B (also startup pack scratch)
OFF_X = OFF_RING + RING * BIG  # 2 * 6144 = 12,288 B
OFF_RECV = OFF_X + X_SLOTS * X_SLOT_STRIDE  # 4 * 3 * 128 * 16 = 24,576 B
OFF_H = OFF_RECV + RECV_BUFS * 3 * 128 * 16  # 3 * 768 = 2,304 B
OFF_TILE_E = OFF_H + H_BUFS * H_BUF  # 256 * 4 = 1,024 B
OFF_TILE_TOK = OFF_TILE_E + MAX_TILES * 4  # 256 * 32 = 8,192 B
OFF_TILE_W = OFF_TILE_TOK + MAX_TILES * 32  # 256 * 32 = 8,192 B
OFF_MISC = OFF_TILE_W + MAX_TILES * 32

# Startup pack & fused-route scratch overlaid inside OFF_RING (before any TMA starts!)
PACK_MASK = 0  # 288 * 4 = 1,152 B
PACK_W = 1152  # 288 * 32 * 4 = 36,864 B
PACK_WSUM = PACK_W + 36864  # 9 * 4 = 36 B (padded to 64 B)
PACK_WBASE = PACK_WSUM + 64  # 9 * 4 = 36 B (padded to 64 B)
ROUTE_IDS = PACK_WBASE + 64  # 32 * 8 * 4 = 1,024 B (disjoint from PACK_*)
ROUTE_WTS = ROUTE_IDS + 1024  # 32 * 8 * 4 = 1,024 B (total 40 KiB << 144 KiB OFF_RING)

# Barriers & metadata inside OFF_MISC
B_FULL = 0
B_EMPTY = B_FULL + RING * 8
B_SFA_FULL = B_EMPTY + RING * 8
B_XREADY = B_SFA_FULL + RING * 8
B_XFREE = B_XREADY + X_SLOTS * 8
B_SFX_FREE = B_XFREE + X_SLOTS * 8
B_SFX_READY = B_SFX_FREE + 8
B_ACC1_FULL = B_SFX_READY + X_SLOTS * 8
B_ACC1_EMPTY = B_ACC1_FULL + 2 * 8
B_HREADY = B_ACC1_EMPTY + 2 * 8
B_SFH_READY = B_HREADY + H_BUFS * 8
B_ACC2_FULL = B_SFH_READY + H_BUFS * 8
B_ACC2_EMPTY = B_ACC2_FULL + 2 * 8
B_PRECV = B_ACC2_EMPTY + 2 * 8
B_CONSUMED = B_PRECV + RECV_BUFS * 8
B_PFREE = B_CONSUMED + RECV_BUFS * 8
M_TMEM = B_PFREE + RECV_BUFS * 8
M_NTILES = M_TMEM + 4
M_NBLOCKS = M_NTILES + 4
M_NUNITS = M_NBLOCKS + 4
MISC_BYTES = ((M_NUNITS + 4 + 127) // 128) * 128
SMEM_BYTES = OFF_MISC + MISC_BYTES  # ~204.5 KiB <= 227 KiB

# opt/moe-engine: fused NVFP4 input quantization (fuse_quant=True, rows <= XST_ROWS).
# This CTA's K slice of every token row is quantized ONCE into a staging area; the X gather
# warp then copies rows from SMEM instead of re-reading global FP4/SF per tile.
XST_ROWS = 8
OFF_XST = SMEM_BYTES  # 8 rows x 512 B packed FP4 (this CTA's 1024 K elements)
OFF_XST_SF = OFF_XST + XST_ROWS * (K_CTA // 2)  # 8 rows x 64 E4M3 block scales
OFF_XST_BAR = OFF_XST_SF + XST_ROWS * (K_CTA // 16)  # 1 mbarrier (count 4 epilogue warps)
SMEM_BYTES_FQ = OFF_XST_BAR + 128
XST_BLOCKS_PER_THREAD = (XST_ROWS * (K_CTA // 16)) // 128  # 512 blocks / 128 threads = 4
TRACE_SLOTS = 32  # u64 per CTA (trace_addr != 0)

# opt/moe-pack fast pack (fast_pack=True, rows <= 8): warp 0 alone builds the tile tables with warp
# primitives (no fns loop, no __syncthreads), publishes them with a named barrier and goes straight
# on to issue its TMAs; the epilogue warps quantize x (FQ) concurrently instead of after pack.
FP_MAX_ROWS = 8
FP_MAX_TILES = FP_MAX_ROWS * TOP_K  # 64
FP_EM_B = 0  # 9 words: 288-bit selected-expert mask
FP_RM_B = 64  # 72 words: byte (e & 3) of word (e >> 2) = row mask of expert e
FP_BYTES = FP_RM_B + 4 * (NUM_EXPERTS // 4)  # 352 B
FP_BAR = 1  # named barrier id (epilogue uses 3..6)

# TMEM column layout (total 352 <= 512 cols, all 16-col aligned)
T_ACC1 = 0  # 2 * 8 = 16 (0..15)
T_ACC2_A = 16  # 8 * 8 = 64 (16..79)
T_ACC2_B = 80  # 8 * 8 = 64 (80..143)
T_SFB_X = 144  # 16 * 4 = 64 (144..207)
T_SFB_H = 208  # 3 * 4 = 12 (208..219, pad to 224)
T_SFA = 224  # 4 * 32 = 128 (224..351)

if agentx.C1:
    # Two X scale slots. TMEM columns 352..415 are free above the SFA ring.
    T_SFB_X_STRIDE = 352 - T_SFB_X

IDESC_NVF4 = P.idesc_nvf4(128, 8)

# tcgen05 burst tables
FC1_MMAS = tuple(
    (
        0,
        16384 * h2 + 32 * kk,
        256 * (4 * h2 + kk),
        16 * h2 + 4 * kk,
        4 * (4 * h2 + kk),
        "first" if h2 == kk == 0 else 1,
        0,
    )
    for h2 in range(2)
    for kk in range(4)
)
FC2_MMAS_ACC = tuple(
    (8 * (4 * h2 + t), SLOT * h2 + 4096 * t, 0, 16 * h2 + 4 * t, 0, "first", 0)
    for h2 in range(2)
    for t in range(4)
)
FC1_CPS = tuple(
    (16 * h2 + 4 * kk, 2048 * h2 + 512 * kk, 0) for h2 in range(2) for kk in range(4)
)
FC2_CPS = tuple(
    (16 * h2 + 4 * kk, SLOT * h2 + 512 * kk, 0) for h2 in range(2) for kk in range(4)
)
X_CPS = tuple((4 * q, 128 * q, 0) for q in range(4))
H_CPS = ((0, 0, 0),)


if not agentx.C1:
    @P.ptx_arith(Uint32)
    def _pair_fp4(a, b):
        return (
            "{ .reg .b8 byte; cvt.rn.satfinite.e2m1x2.f32 byte, $2, $1; "
            "mov.b32 $0, {byte, byte, byte, byte}; }",
            "=r,f,f", (Float32(a), Float32(b)),
        )


# Bind each CuTe method at class definition time. Conditions inside a
# @cute.jit or @cute.kernel body would also change the traced kernel.
class Nvfp4MoeSmallM_Flash:
    """Persistent SM103 NVFP4 MoE for GLM-5.3-Flash (E=288, H=4096, M <= 32).

    Parameters:
      inter: per-rank intermediate size (256=TP8, 512=TP4, 1024=TP2)
      q_acc: consecutive quarters accumulated per cluster block in TMEM before
             atomic FP32 flush (must divide inter // 64)
      swiglu_limit: exact SwiGLU clamp (10.0 for GLM-5.3-Flash; <=0 disables)
      pre: number of FC1 chunks pre-issued for unit 0 (1 or 2)
    """

    early_fc1 = False
    tp16_pipeline = False
    fc1_wait = BIG

    if not agentx.C1:
        def __init__(
            self,
            inter: int = 512,
            q_acc: int = 2,
            swiglu_limit: float = SWIGLU_LIMIT,
            pre: int = 2,
            fused_route: bool = False,
            logits_bf16: bool = True,
            bias_bf16: bool = False,
            fuse_quant: bool = False,
            early: bool = False,
            trace_addr: int = 0,
            xdump_addr: int = 0,
            fast_pack: bool = False,
            bal: int = 0,
            depth: int = 0,
            xpre: bool = False,
            h127: int = 0,
            batch_experts: bool = False,
        ):
            if inter % 64 != 0 or inter <= 0:
                raise ValueError(f"inter must be positive multiple of 64, got {inter}")
            quarters = inter // 64
            if q_acc not in (1, 2, 4, 8, 16) or (quarters % q_acc) != 0:
                raise ValueError(f"q_acc {q_acc} must divide quarters {quarters}")
            if pre not in (1, 2):
                raise ValueError(f"pre must be 1 or 2 for H=4096 (2 FC1 chunks), got {pre}")
            self.inter = int(inter)
            self.quarters = int(quarters)
            self.q_acc = int(q_acc)
            self.q_groups = self.quarters // self.q_acc
            self.swiglu_limit = float(swiglu_limit)
            self.pre = int(pre)
            self.fused_route = bool(fused_route)
            self.logits_bf16 = bool(logits_bf16)
            self.bias_bf16 = bool(bias_bf16)
            self.fc1_rows = 128 * self.quarters
            self.sf13_per_expert = self.fc1_rows * FC1_SF
            # fuse_quant: x_fp4 -> BF16 hidden_states [rows, 4096], x_sf -> FP32 global scale
            # (w13_input_scale_quant[0]); FlashInfer fp4_quantize(sf_vec 16, linear SF) math in-kernel.
            self.fuse_quant = bool(fuse_quant)
            # early: cluster barrier arrive before griddepcontrol.wait (wait deferred to the first
            # DSMEM use) + prefetch.tensormap of the FC1 descriptor before griddepcontrol.wait.
            self.early = bool(early or batch_experts)
            self.trace_addr = int(trace_addr)
            self.xdump_addr = int(xdump_addr)
            # Six rows can produce at most 48 distinct experts, one tile each.
            # Shrink both the token and weight tables, preserving 1 KiB alignment
            # of the following data so a shared-expert CTA can run on this SM.
            trim = (MAX_TILES - 6 * TOP_K) * 32 if self.early_fc1 else 0
            self.off_tile_w = OFF_TILE_W - trim
            self.off_misc = OFF_MISC - 2 * trim
            self.off_xst = OFF_XST - 2 * trim
            self.off_xst_sf = OFF_XST_SF - 2 * trim
            self.off_xst_bar = OFF_XST_BAR - 2 * trim
            self.smem_bytes = (SMEM_BYTES_FQ if self.fuse_quant else SMEM_BYTES) - 2 * trim
            # opt/moe-pack knobs (default off):
            #   fast_pack: warp-0 tile tables + named-barrier publish + early producer (rows <= 8).
            #   bal:       ring depth of "light" clusters (fewer units than the busiest cluster): 2 | 3,
            #              or 1 = auto (off if the busiest cluster has <= 2 blocks, 2 if <= 6, else 3).
            #              Heavy clusters then get a larger share of HBM bandwidth before the last round.
            #   depth:     ring depth (2 | 3) of EVERY cluster (0 = the full ring of 4): fewer weight bytes
            #              in flight per SM (kb9: 144 x 147 KB oversubscribes HBM; 3 is faster). A light
            #              cluster uses min(depth, bal depth).
            if fast_pack and fused_route:
                raise ValueError("fast_pack requires pre-routed ids (fused_route=False)")
            # H43 xpre: the FQ x loads + NVFP4 staging run BEFORE griddepcontrol.wait (they read only x and
            # the static global scale, not the routing). Legal only when x is complete at launch, i.e. the
            # predecessor (MoeRouteTop8_Flash with trigger_after_wait=True) triggers launch_dependents only
            # after its own griddepcontrol.wait (router GEMM, and hence the AR that wrote x, complete).
            if xpre and not (fuse_quant and fast_pack and not fused_route):
                raise ValueError("xpre requires fuse_quant and fast_pack on a pre-routed engine")
            self.xpre = bool(xpre)
            # H127 (default 0 = the served code, SASS-identical): bit 8 PREG = the epilogue reads each unit's g1 / gs2 / g2
            # from a per-CTA SMEM table filled once after pack (the same fp32 values; removes 2 dependent L2 round trips
            # from every unit's epilogue chain); bit 32 NOEND = no trailing cluster barrier (every DSMEM write / remote
            # arrive aimed at a CTA is awaited by that CTA's own PRECV / PFREE waits before its epilogue ends).
            if int(h127) & ~(8 | 32):
                raise ValueError(f"h127 bits must be a subset of 8|32, got {h127}")
            self.h127 = int(h127)
            if batch_experts and (
                self.inter != 512 or self.q_acc != 2 or self.h127 != 40
                or self.fused_route or self.fuse_quant or fast_pack or depth != 3
                or early or self.early_fc1 or bal or self.pre != 2
            ):
                raise ValueError("TP4 batch specialization requires prequantized q_acc=2 and depth 3")
            if bal not in (0, 1, 2, 3):
                raise ValueError(f"bal must be 0, 1 (auto), 2 or 3, got {bal}")
            self.fast_pack = bool(fast_pack)
            self.batch = bool(batch_experts)
            self.bal = int(bal)
            if depth not in (0, 2, 3):
                raise ValueError(f"depth must be 0, 2 or 3, got {depth}")
            self.depth = int(depth)
            if self.fast_pack:
                off = ((self.smem_bytes + 127) // 128) * 128
                self.fp_em = off + FP_EM_B
                self.fp_rm = off + FP_RM_B
                self.smem_bytes = off + FP_BYTES
            if self.h127 & 8:
                off = ((self.smem_bytes + 127) // 128) * 128
                self.preg_off = off
                self.smem_bytes = off + MAX_TILES * 12
    else:
        def __init__(
            self,
            inter: int = 512,
            q_acc: int = 2,
            swiglu_limit: float = SWIGLU_LIMIT,
            pre: int = 2,
            fused_route: bool = False,
            logits_bf16: bool = True,
            bias_bf16: bool = False,
            fuse_quant: bool = False,
            early: bool = False,
            trace_addr: int = 0,
            xdump_addr: int = 0,
            fast_pack: bool = False,
            bal: int = 0,
            depth: int = 0,
            xpre: bool = False,
            h127: int = 0,
        ):
            if inter % 64 != 0 or inter <= 0:
                raise ValueError(f"inter must be positive multiple of 64, got {inter}")
            quarters = inter // 64
            if q_acc not in (1, 2, 4, 8, 16) or (quarters % q_acc) != 0:
                raise ValueError(f"q_acc {q_acc} must divide quarters {quarters}")
            if pre not in (1, 2):
                raise ValueError(f"pre must be 1 or 2 for H=4096 (2 FC1 chunks), got {pre}")
            self.x_stride = T_SFB_X_STRIDE if self.early_fc1 else 0
            self.inter = int(inter)
            self.quarters = int(quarters)
            self.q_acc = int(q_acc)
            self.q_groups = self.quarters // self.q_acc
            self.swiglu_limit = float(swiglu_limit)
            self.pre = int(pre)
            self.fused_route = bool(fused_route)
            self.logits_bf16 = bool(logits_bf16)
            self.bias_bf16 = bool(bias_bf16)
            self.fc1_rows = 128 * self.quarters
            self.sf13_per_expert = self.fc1_rows * FC1_SF
            # fuse_quant: x_fp4 -> BF16 hidden_states [rows, 4096], x_sf -> FP32 global scale
            # (w13_input_scale_quant[0]); FlashInfer fp4_quantize(sf_vec 16, linear SF) math in-kernel.
            self.fuse_quant = bool(fuse_quant)
            # early: cluster barrier arrive before griddepcontrol.wait (wait deferred to the first
            # DSMEM use) + prefetch.tensormap of the FC1 descriptor before griddepcontrol.wait.
            self.early = bool(early)
            self.trace_addr = int(trace_addr)
            self.xdump_addr = int(xdump_addr)
            # Six rows can produce at most 48 distinct experts, one tile each.
            # Shrink both the token and weight tables, preserving 1 KiB alignment
            # of the following data so a shared-expert CTA can run on this SM.
            trim = (MAX_TILES - 6 * TOP_K) * 32 if self.early_fc1 else 0
            if agentx.TP16_C1:
                recv_trim = 12288 if self.early_fc1 and self.inter == 128 else 0
                self.off_h = OFF_H - recv_trim
                self.off_tile_e = OFF_TILE_E - recv_trim
                self.off_tile_tok = OFF_TILE_TOK - recv_trim
                self.off_tile_w = OFF_TILE_W - trim - recv_trim
                self.off_misc = OFF_MISC - 2 * trim - recv_trim
                self.off_xst = OFF_XST - 2 * trim - recv_trim
            else:
                self.off_tile_w = OFF_TILE_W - trim
                self.off_misc = OFF_MISC - 2 * trim
                self.off_xst = OFF_XST - 2 * trim
            self.off_xst_sf = OFF_XST_SF - 2 * trim
            self.off_xst_bar = OFF_XST_BAR - 2 * trim
            self.smem_bytes = (SMEM_BYTES_FQ if self.fuse_quant else SMEM_BYTES) - 2 * trim
            # opt/moe-pack knobs (default off):
            #   fast_pack: warp-0 tile tables + named-barrier publish + early producer (rows <= 8).
            #   bal:       ring depth of "light" clusters (fewer units than the busiest cluster): 2 | 3,
            #              or 1 = auto (off if the busiest cluster has <= 2 blocks, 2 if <= 6, else 3).
            #              Heavy clusters then get a larger share of HBM bandwidth before the last round.
            #   depth:     ring depth (2 | 3) of EVERY cluster (0 = the full ring of 4): fewer weight bytes
            #              in flight per SM (kb9: 144 x 147 KB oversubscribes HBM; 3 is faster). A light
            #              cluster uses min(depth, bal depth).
            if fast_pack and fused_route:
                raise ValueError("fast_pack requires pre-routed ids (fused_route=False)")
            # H43 xpre: the FQ x loads + NVFP4 staging run BEFORE griddepcontrol.wait (they read only x and
            # the static global scale, not the routing). Legal only when x is complete at launch, i.e. the
            # predecessor (MoeRouteTop8_Flash with trigger_after_wait=True) triggers launch_dependents only
            # after its own griddepcontrol.wait (router GEMM, and hence the AR that wrote x, complete).
            if xpre and not (fuse_quant and fast_pack and not fused_route):
                raise ValueError("xpre requires fuse_quant and fast_pack on a pre-routed engine")
            self.xpre = bool(xpre)
            # H127 (default 0 = the served code, SASS-identical): bit 8 PREG = the epilogue reads each unit's g1 / gs2 / g2
            # from a per-CTA SMEM table filled once after pack (the same fp32 values; removes 2 dependent L2 round trips
            # from every unit's epilogue chain); bit 32 NOEND = no trailing cluster barrier (every DSMEM write / remote
            # arrive aimed at a CTA is awaited by that CTA's own PRECV / PFREE waits before its epilogue ends).
            if int(h127) & ~(8 | 32):
                raise ValueError(f"h127 bits must be a subset of 8|32, got {h127}")
            self.h127 = int(h127)
            if bal not in (0, 1, 2, 3):
                raise ValueError(f"bal must be 0, 1 (auto), 2 or 3, got {bal}")
            self.fast_pack = bool(fast_pack)
            self.bal = int(bal)
            if depth not in (0, 2, 3):
                raise ValueError(f"depth must be 0, 2 or 3, got {depth}")
            self.depth = int(depth)
            if self.fast_pack:
                off = ((self.smem_bytes + 127) // 128) * 128
                self.fp_em = off + FP_EM_B
                self.fp_rm = off + FP_RM_B
                self.smem_bytes = off + FP_BYTES
            if self.h127 & 8:
                off = ((self.smem_bytes + 127) // 128) * 128
                self.preg_off = off
                self.smem_bytes = off + MAX_TILES * 12
            if agentx.TP16_C1:
                self.fixed_recv = self.early_fc1 and self.inter == 128
                self.zero_slots = X_SLOTS
                if self.fixed_recv:
                    # At 32+ clusters, 96 quarter units give at most three
                    # units per cluster. A second or third tile has ordinal >=16,
                    # appears first in row >=2, and thus needs at most four tokens.
                    # Unit 0 uses slots 0,1. Units 1,2 own slots 2,3 respectively.
                    # The four receives need 4+2+4+2 rows, starting in
                    # dormant X slot 1. Reclaim 12 KiB. Keep PREG and X_BARRIER
                    # in unused expert-table entries 64 and above (48 live).
                    self.new_recv = OFF_X + X_SLOT_STRIDE
                    self.preg_off = self.off_tile_e + 256
                    self.off_xst_bar = self.preg_off + 48
                    assert RECV_BUFS == 4
                    assert self.new_recv + 18432 == self.off_h
                    assert self.off_tile_e + 48 * 4 <= self.preg_off
                    assert self.off_xst_bar + 8 <= self.off_tile_tok
                    self.zero_slots = 1
                    self.smem_bytes = self.off_xst

    def knobs(self) -> dict:
        return {
            "inter": self.inter,
            "q_acc": self.q_acc,
            "swiglu_limit": self.swiglu_limit,
            "pre": self.pre,
            "fused_route": self.fused_route,
            "logits_bf16": self.logits_bf16,
            "early_fc1": self.early_fc1,
            "bias_bf16": self.bias_bf16,
            "fuse_quant": self.fuse_quant,
            "early": self.early,
            "fast_pack": self.fast_pack,
            "bal": self.bal,
            "depth": self.depth,
            "xpre": self.xpre,
            "h127": self.h127,
            "trace": self.trace_addr != 0,
        }

    @cute.jit
    def tr(self, slot: cutlass.Constexpr[int]):
        """Trace: globaltimer (ns) into trace[block, slot] (compiled out when trace_addr == 0)."""
        if cutlass.const_expr(self.trace_addr != 0):
            blk, _, _ = cute.arch.block_idx()
            P.st_global_u64(
                Int64(self.trace_addr) + Int64(blk * TRACE_SLOTS + slot) * 8,
                P.globaltimer(),
            )

    @cute.jit
    def tr_val(self, slot: cutlass.Constexpr[int], val):
        if cutlass.const_expr(self.trace_addr != 0):
            blk, _, _ = cute.arch.block_idx()
            P.st_global_u64(
                Int64(self.trace_addr) + Int64(blk * TRACE_SLOTS + slot) * 8,
                Uint64(val),
            )

    if not agentx.C1:
        @cute.jit
        def stage_quant(self, xq, gsv, base, crank, et, lane):
            """Epilogue warps (et 0..127): finish the FlashInfer-exact NVFP4 quantization of the
            BF16 words loaded before pack (xq) into the SMEM staging rows; arrive on OFF_XST_BAR."""
            for sidx in cutlass.range_constexpr(XST_BLOCKS_PER_THREAD):
                lo, hi, ok, b = xq[sidx]
                if ok != 0:
                    r = b >> 6
                    j = b & 63
                    f = []
                    for w in (lo[0], lo[1], lo[2], lo[3], hi[0], hi[1], hi[2], hi[3]):
                        a0, a1 = P.bf16x2_unpack(w)
                        f.append(a0)
                        f.append(a1)
                    am = P.abs_f32(f[0])
                    for v in f[1:]:
                        am = P.max_f32(am, P.abs_f32(v))
                    osc, sf = P.nvfp4_block_scale(am, gsv)
                    q = [P.mul_f32(f[i], osc) for i in range(16)]
                    w0 = P.e2m1x8(*q[0:8])
                    w1 = P.e2m1x8(*q[8:16])
                    P.st_shared_v2(base + self.off_xst + r * (K_CTA // 2) + j * 8, w0, w1)
                    P.st_shared_b8(base + self.off_xst_sf + r * (K_CTA // 16) + j, sf)
                    if cutlass.const_expr(self.xdump_addr != 0):
                        dst = Int64(self.xdump_addr) + Int64(r * FC1_BYTES + crank * (K_CTA // 2) + j * 8)
                        P.st_global_v2_u32(dst, w0, w1)
                        P.st_global_b8(
                            Int64(self.xdump_addr) + Int64(XST_ROWS * FC1_BYTES)
                            + Int64(r * FC1_SF + crank * (K_CTA // 16) + j),
                            sf,
                        )
            cute.arch.sync_warp()
            if lane == 0:
                P.mbarrier_arrive(base + self.off_xst_bar)
            if cutlass.const_expr(self.trace_addr != 0):
                if et == 0:
                    self.tr(17)
    else:
        @cute.jit
        def stage_quant(self, xq, gsv, base, crank, et, lane):
            """Epilogue warps (et 0..127): finish the FlashInfer-exact NVFP4 quantization of the
            BF16 words loaded before pack (xq) into the SMEM staging rows; arrive on OFF_XST_BAR."""
            count = 3 if cutlass.const_expr(self.early_fc1) else XST_BLOCKS_PER_THREAD
            for sidx in cutlass.range_constexpr(count):
                lo, hi, ok, b = xq[sidx]
                if ok != 0:
                    r = b >> 6
                    j = b & 63
                    f = []
                    for w in (lo[0], lo[1], lo[2], lo[3], hi[0], hi[1], hi[2], hi[3]):
                        a0, a1 = P.bf16x2_unpack(w)
                        f.append(a0)
                        f.append(a1)
                    am = P.abs_f32(f[0])
                    for v in f[1:]:
                        am = P.max_f32(am, P.abs_f32(v))
                    osc, sf = P.nvfp4_block_scale(am, gsv)
                    q = [P.mul_f32(f[i], osc) for i in range(16)]
                    w0 = P.e2m1x8(*q[0:8])
                    w1 = P.e2m1x8(*q[8:16])
                    if cutlass.const_expr(self.early_fc1):
                        # Write final MMA operands once, before the dependent launch wait.
                        x = base + OFF_X + r * 16
                        P.st_shared_v2(x + (j >> 1) * 128 + (j & 1) * 8, w0, w1)
                        P.st_shared_b8(x + X_BYTES + (j >> 2) * 128 + (j & 3), sf)
                    else:
                        P.st_shared_v2(base + self.off_xst + r * (K_CTA // 2) + j * 8, w0, w1)
                        P.st_shared_b8(base + self.off_xst_sf + r * (K_CTA // 16) + j, sf)
                    if cutlass.const_expr(self.xdump_addr != 0):
                        dst = Int64(self.xdump_addr) + Int64(r * FC1_BYTES + crank * (K_CTA // 2) + j * 8)
                        P.st_global_v2_u32(dst, w0, w1)
                        P.st_global_b8(
                            Int64(self.xdump_addr) + Int64(XST_ROWS * FC1_BYTES)
                            + Int64(r * FC1_SF + crank * (K_CTA // 16) + j),
                            sf,
                        )
            if cutlass.const_expr(self.early_fc1):
                P.fence_proxy_async_shared_cta()
            cute.arch.sync_warp()
            if lane == 0:
                P.mbarrier_arrive(base + self.off_xst_bar)
            if cutlass.const_expr(self.trace_addr != 0):
                if et == 0:
                    self.tr(17)

    @cute.jit
    def route_in_smem(self, logits, bias, rscale, rows, base, warp, lane):
        """In-kernel top-8 routing (warps 0..7 -> rows in parallel) writing directly to
        SMEM base[0..1024) (ids) and base[1024..2048) (weights), reusing OFF_RING before
        TMA starts (0 extra SMEM bytes, eliminates standalone routing kernel launch!).
        """
        if warp < 8:
            for r_iter in cutlass.range(4, unroll=1):
                r = warp + 8 * r_iter
                if r < rows:
                    scores = []
                    keys = []
                    for j in cutlass.range_constexpr(PER_LANE):
                        idx = 32 * j + lane
                        if cutlass.const_expr(self.logits_bf16):
                            lv = P.bf16_to_f32(
                                P.ld_cg_u16(logits + Int64(r * NUM_EXPERTS + idx) * 2)
                            )
                        else:
                            lv = P.ld_cg_f32(logits + Int64(r * NUM_EXPERTS + idx) * 4)
                        if cutlass.const_expr(self.bias_bf16):
                            bv = P.bf16_to_f32(P.ld_nc_u16(bias + Int64(idx) * 2))
                        else:
                            bv = P.ld_nc_f32(bias + Int64(idx) * 4)
                        s = P.routing_sigmoid(lv)
                        scores.append(s)
                        keys.append(P.routing_key(s, bv))
                    chosen, mine, total = top8_rows_288(scores, keys, lane)
                    if lane < TOP_K:
                        slot = (r * TOP_K + lane) * 4
                        P.st_shared_u32(base + ROUTE_IDS + slot, Uint32(chosen))
                        P.st_shared_f32(
                            base + ROUTE_WTS + slot,
                            P.routing_weight(rscale, mine, total),
                        )

    @cute.jit
    def unit_tile_q(self, cl, nclusters, k):
        blk = k // self.q_acc
        ql = k % self.q_acc
        bg = cl + blk * nclusters
        ti = bg // self.q_groups
        qi = (bg % self.q_groups) * self.q_acc + ql
        return ti, qi, blk, ql

    if agentx.TP16_C1:
        @cute.jit
        def pack_in_smem(self, ids, topw, rows, base, misc, cl, nclusters, tid, warp, lane):
            """Pack ids[rows, 8] + topw[rows, 8] into dense N=8 expert tiles in SMEM (~0.5 us).
            THREADS = 288 == NUM_EXPERTS, so 1 thread owns 1 expert across 9 warps!
            """
            P.st_shared_u32(base + PACK_MASK + tid * 4, Uint32(0))
            cute.arch.sync_threads()

            # Up to 32 * 8 = 256 pairs < 288 threads -> 1 thread per (row, slot)
            total_pairs = rows * TOP_K
            if tid < total_pairs:
                r = tid >> 3
                if cutlass.const_expr(self.fused_route):
                    e = P.ld_shared_s32(base + ROUTE_IDS + tid * 4)
                    w = P.ld_shared_f32(base + ROUTE_WTS + tid * 4)
                else:
                    e = P.ld_cg_s32(ids + Int64(tid) * 4)
                    w = P.ld_cg_f32(topw + Int64(tid) * 4)
                if Uint32(e) < Uint32(NUM_EXPERTS):
                    P.atom_or_shared(base + PACK_MASK + e * 4, Uint32(1) << Uint32(r))
                    P.st_shared_f32(base + PACK_W + (e * 32 + r) * 4, w)
            cute.arch.sync_threads()
            if cutlass.const_expr(self.trace_addr != 0):
                if tid == 0:
                    self.tr(19)

            m = P.ld_shared_u32(base + PACK_MASK + tid * 4)
            cnt = P.popc(m)
            nt = (cnt + 7) >> 3
            val = nt
            for off in cutlass.range_constexpr(5):
                d = 1 << off
                up = cute.arch.shuffle_sync_up(val, d)
                if lane >= d:
                    val = val + up
            if lane == 31:
                P.st_shared_u32(base + PACK_WSUM + warp * 4, Uint32(val))
            cute.arch.sync_threads()
            if cutlass.const_expr(self.trace_addr != 0):
                if tid == 0:
                    self.tr(20)

            # Prefix sum across all 9 warps (d = 1, 2, 4, 8 -> lane 8 has total ntiles)
            if warp == 0:
                ws = Int32(0)
                if lane < 9:
                    ws = Int32(P.ld_shared_u32(base + PACK_WSUM + lane * 4))
                winc = ws
                for off in cutlass.range_constexpr(4):
                    d = 1 << off
                    up = cute.arch.shuffle_sync_up(winc, d)
                    if lane >= d:
                        winc = winc + up
                if lane < 9:
                    P.st_shared_u32(base + PACK_WBASE + lane * 4, Uint32(winc - ws))
                if lane == 8:
                    ntiles = winc
                    total_b = ntiles * self.q_groups
                    nblocks = Int32(0)
                    if cl < total_b:
                        nblocks = (total_b - cl + nclusters - 1) // nclusters
                    P.st_shared_u32(misc + M_NTILES, Uint32(ntiles))
                    P.st_shared_u32(misc + M_NBLOCKS, Uint32(nblocks))
                    P.st_shared_u32(misc + M_NUNITS, Uint32(nblocks * self.q_acc))
            cute.arch.sync_threads()
            if cutlass.const_expr(self.trace_addr != 0):
                if tid == 0:
                    self.tr(21)

            wbase = Int32(P.ld_shared_u32(base + PACK_WBASE + warp * 4))
            t0 = wbase + val - nt
            for ti in cutlass.range(nt, unroll=1):
                t = t0 + ti
                if t < MAX_TILES:
                    P.st_shared_u32(base + self.off_tile_e + t * 4, Uint32(tid))
                    tok_base = base + self.off_tile_tok + t * 32
                    w_base = base + self.off_tile_w + t * 32
                    for k in cutlass.range_constexpr(8):
                        idx = ti * 8 + k
                        if idx < cnt:
                            rr = P.fns(m, Uint32(0), Int32(idx + 1))
                            wv = P.ld_shared_f32(base + PACK_W + (tid * 32 + rr) * 4)
                            P.st_shared_u32(tok_base + k * 4, Uint32(rr))
                            P.st_shared_f32(w_base + k * 4, wv)
                        else:
                            P.st_shared_u32(tok_base + k * 4, Uint32(0xFFFFFFFF))
                            P.st_shared_f32(w_base + k * 4, Float32(0.0))
            cute.arch.sync_threads()
    else:
        @cute.jit
        def pack_in_smem(self, ids, topw, rows, base, misc, cl, nclusters, tid, warp, lane):
            """Pack ids[rows, 8] + topw[rows, 8] into dense N=8 expert tiles in SMEM (~0.5 us).
            THREADS = 288 == NUM_EXPERTS, so 1 thread owns 1 expert across 9 warps!
            """
            P.st_shared_u32(base + PACK_MASK + tid * 4, Uint32(0))
            cute.arch.sync_threads()

            # Up to 32 * 8 = 256 pairs < 288 threads -> 1 thread per (row, slot)
            total_pairs = rows * TOP_K
            if tid < total_pairs:
                r = tid >> 3
                if cutlass.const_expr(self.fused_route):
                    e = P.ld_shared_s32(base + ROUTE_IDS + tid * 4)
                    w = P.ld_shared_f32(base + ROUTE_WTS + tid * 4)
                else:
                    e = P.ld_cg_s32(ids + Int64(tid) * 4)
                    w = P.ld_cg_f32(topw + Int64(tid) * 4)
                if Uint32(e) < Uint32(NUM_EXPERTS):
                    P.atom_or_shared(base + PACK_MASK + e * 4, Uint32(1) << Uint32(r))
                    P.st_shared_f32(base + PACK_W + (e * 32 + r) * 4, w)
            cute.arch.sync_threads()
            if cutlass.const_expr(self.trace_addr != 0):
                if tid == 0:
                    self.tr(19)

            m = P.ld_shared_u32(base + PACK_MASK + tid * 4)
            cnt = P.popc(m)
            nt = (cnt + 7) >> 3
            val = nt
            for off in cutlass.range_constexpr(5):
                d = 1 << off
                up = cute.arch.shuffle_sync_up(val, d)
                if lane >= d:
                    val = val + up
            if lane == 31:
                P.st_shared_u32(base + PACK_WSUM + warp * 4, Uint32(val))
            cute.arch.sync_threads()
            if cutlass.const_expr(self.trace_addr != 0):
                if tid == 0:
                    self.tr(20)

            # Prefix sum across all 9 warps (d = 1, 2, 4, 8 -> lane 8 has total ntiles)
            if warp == 0:
                ws = Int32(0)
                if lane < 9:
                    ws = Int32(P.ld_shared_u32(base + PACK_WSUM + lane * 4))
                winc = ws
                for off in cutlass.range_constexpr(4):
                    d = 1 << off
                    up = cute.arch.shuffle_sync_up(winc, d)
                    if lane >= d:
                        winc = winc + up
                if lane < 9:
                    P.st_shared_u32(base + PACK_WBASE + lane * 4, Uint32(winc - ws))
                if lane == 8:
                    ntiles = winc
                    total_b = ntiles * self.q_groups
                    nblocks = Int32(0)
                    if cl < total_b:
                        nblocks = (total_b - cl + nclusters - 1) // nclusters
                    P.st_shared_u32(misc + M_NTILES, Uint32(ntiles))
                    P.st_shared_u32(misc + M_NBLOCKS, Uint32(nblocks))
                    P.st_shared_u32(misc + M_NUNITS, Uint32(nblocks * self.q_acc))
            cute.arch.sync_threads()
            if cutlass.const_expr(self.trace_addr != 0):
                if tid == 0:
                    self.tr(21)

            wbase = Int32(P.ld_shared_u32(base + PACK_WBASE + warp * 4))
            t0 = wbase + val - nt
            for ti in cutlass.range(nt, unroll=1):
                t = t0 + ti
                if t < MAX_TILES:
                    P.st_shared_u32(base + OFF_TILE_E + t * 4, Uint32(tid))
                    tok_base = base + OFF_TILE_TOK + t * 32
                    w_base = base + self.off_tile_w + t * 32
                    for k in cutlass.range_constexpr(8):
                        idx = ti * 8 + k
                        if idx < cnt:
                            rr = P.fns(m, Uint32(0), Int32(idx + 1))
                            wv = P.ld_shared_f32(base + PACK_W + (tid * 32 + rr) * 4)
                            P.st_shared_u32(tok_base + k * 4, Uint32(rr))
                            P.st_shared_f32(w_base + k * 4, wv)
                        else:
                            P.st_shared_u32(tok_base + k * 4, Uint32(0xFFFFFFFF))
                            P.st_shared_f32(w_base + k * 4, Float32(0.0))
            cute.arch.sync_threads()

    if not agentx.C1:
        @cute.jit
        def pack_scatter(self, ids, topw, rows, base, misc, cl, nclusters, tid, warp, lane, tmap_ptr, sf13, crank):
            """One thread per pick and per expert. Preserve expert and row order.

            Each bit in a 32-bit expert mask represents a selected row. For each
            valid (row, expert) the popcount below its bit is its ordinal, even
            when the expert spans multiple 8-row tiles. Only emit live slots.
            """
            active = Int32(tid < rows * TOP_K)
            expert = P.ld_cg_s32_pred(ids + Int64(tid) * 4, active)
            weight = P.ld_cg_f32_pred(topw + Int64(tid) * 4, active)
            valid = Uint32(expert) < Uint32(NUM_EXPERTS)
            bit = Uint32(1) << Uint32((tid >> 3) & 31)
            P.st_shared_u32(base + 2 * BIG + PACK_MASK + tid * 4, Uint32(0))
            # 256 tiles x 8 slots. Unused weight entries are never read.
            if tid < MAX_TILES:
                neg = (Uint32(0xFFFFFFFF),) * 4
                P.st_shared_v4(base + OFF_TILE_TOK + tid * 32, neg)
                P.st_shared_v4(base + OFF_TILE_TOK + tid * 32 + 16, neg)
            cute.arch.sync_threads()
            if valid:
                P.atom_or_shared(base + 2 * BIG + PACK_MASK + expert * 4, bit)
            cute.arch.sync_threads()
            if cutlass.const_expr(self.trace_addr != 0):
                if tid == 0:
                    self.tr(19)

            # nt is in [0,4]. Encode its prefix as the sum of four ballots
            # so all lanes compute their exclusive prefix without a scan.
            mask = P.ld_shared_u32(base + 2 * BIG + PACK_MASK + tid * 4)
            cnt = P.popc(mask)
            lt = (Uint32(1) << Uint32(lane)) - Uint32(1)
            intra = Int32(0)
            total = Int32(0)
            for j in cutlass.range_constexpr(4):
                group = Uint32(cute.arch.vote_ballot_sync(cnt > 8 * j))
                intra = intra + P.popc(group & lt)
                total = total + P.popc(group)
            if lane == 0:
                P.st_shared_u32(base + 2 * BIG + PACK_WSUM + warp * 4, Uint32(total))
            cute.arch.sync_threads()
            if cutlass.const_expr(self.trace_addr != 0):
                if tid == 0:
                    self.tr(20)

            # First nine lanes read one warp sum each. A single integer
            # reduction supplies the base of this warp to all of its lanes.
            span = Int32(0)
            if lane < warp:
                span = P.ld_shared_s32(base + 2 * BIG + PACK_WSUM + lane * 4)
            start = cute.arch.warp_redux_sync(span, "add")
            tile_begin = start + intra
            P.st_shared_u32(base + 2 * BIG + PACK_W + tid * 4, Uint32(tile_begin))
            # Only the lane owning the first assigned tile issues both TMA
            # transactions. With no tile this cluster issues nothing and all
            # consumer loops skip the unit. Slots 0:2 are separate from scratch.
            first = cl // self.q_groups
            if (tile_begin <= first) & (first < tile_begin + ((cnt + 7) >> 3)):
                quarter = (cl % self.q_groups) * self.q_acc
                policy = P.l2_policy("evict_first")
                for c in cutlass.range_constexpr(FC1_CHUNKS):
                    bar = misc + B_FULL + c * 8
                    P.mbarrier_arrive_expect_tx(bar, BIG)
                    self.fc1_chunk(
                        tmap_ptr, sf13, base + OFF_RING + c * BIG,
                        tid, quarter, crank, c, bar, policy,
                    )
                if cutlass.const_expr(self.trace_addr != 0):
                    self.tr(5)
            if tid == NUM_EXPERTS - 32:
                ntiles = start + total
                nb = (ntiles * self.q_groups - cl + nclusters - 1) // nclusters
                P.st_shared_u32(misc + M_NTILES, Uint32(ntiles))
                P.st_shared_u32(misc + M_NBLOCKS, Uint32(nb))
                P.st_shared_u32(misc + M_NUNITS, Uint32(nb * self.q_acc))
            cute.arch.sync_threads()
            if cutlass.const_expr(self.trace_addr != 0):
                if tid == 0:
                    self.tr(21)
            if valid:
                m = P.ld_shared_u32(base + 2 * BIG + PACK_MASK + expert * 4)
                t = P.ld_shared_s32(base + 2 * BIG + PACK_W + expert * 4)
                slot = P.popc(m & (bit - Uint32(1)))
                pos = t * 8 + slot
                if (slot & 7) == 0:
                    P.st_shared_u32(base + OFF_TILE_E + (pos >> 3) * 4, Uint32(expert))
                P.st_shared_u32(base + OFF_TILE_TOK + pos * 4, Uint32(tid >> 3))
                P.st_shared_f32(base + self.off_tile_w + pos * 4, weight)
            cute.arch.sync_threads()

    if agentx.TP16_C1:
        @cute.jit
        def warp_pack(self, ids, topw, rows, base, misc, cl, nclusters, lane):
            """fast_pack (rows <= 8, warp 0 only): the same tile tables pack_in_smem builds, from warp
            primitives. rows <= 8 -> every selected expert is exactly one tile; tiles in ascending expert
            id, tokens of a tile in ascending row, unused entries tok = -1 / w = 0.0, as pack_in_smem."""
            npairs = rows * TOP_K
            pa = lane
            pb = lane + 32
            ea = P.ld_cg_s32_pred(ids + Int64(pa) * 4, Int32(pa < npairs))
            eb = P.ld_cg_s32_pred(ids + Int64(pb) * 4, Int32(pb < npairs))
            wa = P.ld_cg_f32_pred(topw + Int64(pa) * 4, Int32(pa < npairs))
            wb = P.ld_cg_f32_pred(topw + Int64(pb) * 4, Int32(pb < npairs))
            em = base + self.fp_em
            rm = base + self.fp_rm
            # While the loads fly: zero the masks, prefill the 64 possible tiles' token / weight slots.
            if lane < 9:
                P.st_shared_u32(em + lane * 4, Uint32(0))
            for i in cutlass.range_constexpr(3):
                idx = lane + 32 * i
                if idx < NUM_EXPERTS // 4:
                    P.st_shared_u32(rm + idx * 4, Uint32(0))
            neg4 = (Uint32(0xFFFFFFFF), Uint32(0xFFFFFFFF), Uint32(0xFFFFFFFF), Uint32(0xFFFFFFFF))
            zero4 = (Uint32(0), Uint32(0), Uint32(0), Uint32(0))
            for i in cutlass.range_constexpr((FP_MAX_TILES * 8 * 4) // (16 * 32)):
                off = (lane + 32 * i) * 16
                P.st_shared_v4(base + self.off_tile_tok + off, neg4)
                P.st_shared_v4(base + self.off_tile_w + off, zero4)
            cute.arch.sync_warp()
            if Uint32(ea) < Uint32(NUM_EXPERTS):
                P.atom_or_shared(em + (ea >> 5) * 4, Uint32(1) << Uint32(ea & 31))
                P.atom_or_shared(rm + (ea >> 2) * 4, Uint32(1) << Uint32((ea & 3) * 8 + (pa >> 3)))
            if Uint32(eb) < Uint32(NUM_EXPERTS):
                P.atom_or_shared(em + (eb >> 5) * 4, Uint32(1) << Uint32(eb & 31))
                P.atom_or_shared(rm + (eb >> 2) * 4, Uint32(1) << Uint32((eb & 3) * 8 + (pb >> 3)))
            cute.arch.sync_warp()
            wv = Uint32(0)
            if lane < 9:
                wv = P.ld_shared_u32(em + lane * 4)
            cnt = P.popc(wv)
            inc = cnt
            for off in cutlass.range_constexpr(4):
                d = 1 << off
                up = cute.arch.shuffle_sync_up(inc, d)
                if lane >= d:
                    inc = inc + up
            exc = inc - cnt
            ntiles = cute.arch.shuffle_sync(inc, 8)
            for e, p, w in ((ea, pa, wa), (eb, pb, wb)):
                wi = (e >> 5) & 31
                exw = cute.arch.shuffle_sync(exc, wi)
                wvw = cute.arch.shuffle_sync(wv, wi)
                if Uint32(e) < Uint32(NUM_EXPERTS):
                    below = (Uint32(1) << Uint32(e & 31)) - Uint32(1)
                    t = exw + P.popc(Uint32(wvw) & below)
                    r = p >> 3
                    rmask = (P.ld_shared_u32(rm + (e >> 2) * 4) >> Uint32((e & 3) * 8)) & Uint32(0xFF)
                    slot = P.popc(rmask & ((Uint32(1) << Uint32(r)) - Uint32(1)))
                    P.st_shared_u32(base + self.off_tile_e + t * 4, Uint32(e))
                    P.st_shared_u32(base + self.off_tile_tok + (t * 8 + slot) * 4, Uint32(r))
                    P.st_shared_f32(base + self.off_tile_w + (t * 8 + slot) * 4, w)
            if lane == 0:
                total_b = ntiles * self.q_groups
                nblocks = Int32(0)
                if cl < total_b:
                    nblocks = (total_b - cl + nclusters - 1) // nclusters
                P.st_shared_u32(misc + M_NTILES, Uint32(ntiles))
                P.st_shared_u32(misc + M_NBLOCKS, Uint32(nblocks))
                P.st_shared_u32(misc + M_NUNITS, Uint32(nblocks * self.q_acc))
            cute.arch.sync_warp()
    else:
        @cute.jit
        def warp_pack(self, ids, topw, rows, base, misc, cl, nclusters, lane):
            """fast_pack (rows <= 8, warp 0 only): the same tile tables pack_in_smem builds, from warp
            primitives. rows <= 8 -> every selected expert is exactly one tile; tiles in ascending expert
            id, tokens of a tile in ascending row, unused entries tok = -1 / w = 0.0, as pack_in_smem."""
            npairs = rows * TOP_K
            pa = lane
            pb = lane + 32
            ea = P.ld_cg_s32_pred(ids + Int64(pa) * 4, Int32(pa < npairs))
            eb = P.ld_cg_s32_pred(ids + Int64(pb) * 4, Int32(pb < npairs))
            wa = P.ld_cg_f32_pred(topw + Int64(pa) * 4, Int32(pa < npairs))
            wb = P.ld_cg_f32_pred(topw + Int64(pb) * 4, Int32(pb < npairs))
            em = base + self.fp_em
            rm = base + self.fp_rm
            # While the loads fly: zero the masks, prefill the 64 possible tiles' token / weight slots.
            if lane < 9:
                P.st_shared_u32(em + lane * 4, Uint32(0))
            for i in cutlass.range_constexpr(3):
                idx = lane + 32 * i
                if idx < NUM_EXPERTS // 4:
                    P.st_shared_u32(rm + idx * 4, Uint32(0))
            neg4 = (Uint32(0xFFFFFFFF), Uint32(0xFFFFFFFF), Uint32(0xFFFFFFFF), Uint32(0xFFFFFFFF))
            zero4 = (Uint32(0), Uint32(0), Uint32(0), Uint32(0))
            for i in cutlass.range_constexpr((FP_MAX_TILES * 8 * 4) // (16 * 32)):
                off = (lane + 32 * i) * 16
                P.st_shared_v4(base + OFF_TILE_TOK + off, neg4)
                P.st_shared_v4(base + self.off_tile_w + off, zero4)
            cute.arch.sync_warp()
            if Uint32(ea) < Uint32(NUM_EXPERTS):
                P.atom_or_shared(em + (ea >> 5) * 4, Uint32(1) << Uint32(ea & 31))
                P.atom_or_shared(rm + (ea >> 2) * 4, Uint32(1) << Uint32((ea & 3) * 8 + (pa >> 3)))
            if Uint32(eb) < Uint32(NUM_EXPERTS):
                P.atom_or_shared(em + (eb >> 5) * 4, Uint32(1) << Uint32(eb & 31))
                P.atom_or_shared(rm + (eb >> 2) * 4, Uint32(1) << Uint32((eb & 3) * 8 + (pb >> 3)))
            cute.arch.sync_warp()
            wv = Uint32(0)
            if lane < 9:
                wv = P.ld_shared_u32(em + lane * 4)
            cnt = P.popc(wv)
            inc = cnt
            for off in cutlass.range_constexpr(4):
                d = 1 << off
                up = cute.arch.shuffle_sync_up(inc, d)
                if lane >= d:
                    inc = inc + up
            exc = inc - cnt
            ntiles = cute.arch.shuffle_sync(inc, 8)
            for e, p, w in ((ea, pa, wa), (eb, pb, wb)):
                wi = (e >> 5) & 31
                exw = cute.arch.shuffle_sync(exc, wi)
                wvw = cute.arch.shuffle_sync(wv, wi)
                if Uint32(e) < Uint32(NUM_EXPERTS):
                    below = (Uint32(1) << Uint32(e & 31)) - Uint32(1)
                    t = exw + P.popc(Uint32(wvw) & below)
                    r = p >> 3
                    rmask = (P.ld_shared_u32(rm + (e >> 2) * 4) >> Uint32((e & 3) * 8)) & Uint32(0xFF)
                    slot = P.popc(rmask & ((Uint32(1) << Uint32(r)) - Uint32(1)))
                    P.st_shared_u32(base + OFF_TILE_E + t * 4, Uint32(e))
                    P.st_shared_u32(base + OFF_TILE_TOK + (t * 8 + slot) * 4, Uint32(r))
                    P.st_shared_f32(base + self.off_tile_w + (t * 8 + slot) * 4, w)
            if lane == 0:
                total_b = ntiles * self.q_groups
                nblocks = Int32(0)
                if cl < total_b:
                    nblocks = (total_b - cl + nclusters - 1) // nclusters
                P.st_shared_u32(misc + M_NTILES, Uint32(ntiles))
                P.st_shared_u32(misc + M_NBLOCKS, Uint32(nblocks))
                P.st_shared_u32(misc + M_NUNITS, Uint32(nblocks * self.q_acc))
            cute.arch.sync_warp()

    if agentx.TP16_C1:
        @cute.jit
        def pack_h54_m6(self, ids, topw, base, misc, cl, nclusters, lane):
            """Pack 48 valid H54 picks in order of first occurrence. Each row has 8 distinct ids.

            A = picks 0..31, B = picks 32..47. Three full-warp matches cover all pairs using
            (A_lo, A_hi), (A_lo, B), (B, A_hi). A pick's slot is its number of earlier matches.
            Its tile is the number of leaders (slot == 0) before its first matching pick.
            """
            ea = P.ld_cg_s32(ids + Int64(lane) * 4)
            eb = P.ld_cg_s32_pred(ids + Int64(lane + 32) * 4, Int32(lane < 16))
            wa = P.ld_cg_f32(topw + Int64(lane) * 4)
            wb = P.ld_cg_f32_pred(topw + Int64(lane + 32) * 4, Int32(lane < 16))

            # The fast pack scratch and tile arrays are disjoint from the in-flight ring loads.
            neg4 = (Uint32(0xFFFFFFFF),) * 4
            zero4 = (Uint32(0),) * 4
            for i in cutlass.range_constexpr(3):  # 48 tiles x 8 slots x 4 bytes
                off = (lane + 32 * i) * 16
                P.st_shared_v4(base + self.off_tile_tok + off, neg4)
                P.st_shared_v4(base + self.off_tile_w + off, zero4)

            lo = ea
            hi = eb
            b_hi = cute.arch.shuffle_sync_bfly(eb, 16)
            if lane >= 16:
                lo = b_hi
                hi = ea
            ma = P.match_any_sync(ea)
            mix_lo = P.match_any_sync(lo)
            mix_hi = P.match_any_sync(hi)
            # Only lanes 0..15 use these two masks, but the shuffle needs all lanes.
            ba = (Uint32(cute.arch.shuffle_sync_bfly(mix_lo, 16)) & Uint32(0xFFFF)) | (
                mix_hi & Uint32(0xFFFF0000)
            )
            mb = mix_hi & Uint32(0xFFFF)
            lt = (Uint32(1) << Uint32(lane)) - Uint32(1)
            sa = P.popc(ma & lt)
            sb = P.popc(ba) + P.popc(mb & lt)
            la = Uint32(cute.arch.vote_ballot_sync(sa == 0))
            lb = Uint32(cute.arch.vote_ballot_sync((sb == 0) & (lane < 16)))
            na = P.popc(la)
            # Isolate the lowest matching bit and count leaders below it.
            ta = P.popc(la & ((ma & (Uint32(0) - ma)) - Uint32(1)))
            tb = na + P.popc(lb & ((mb & (Uint32(0) - mb)) - Uint32(1)))
            if ba != 0:
                tb = P.popc(la & ((ba & (Uint32(0) - ba)) - Uint32(1)))

            cute.arch.sync_warp()
            if sa == 0:
                P.st_shared_u32(base + self.off_tile_e + ta * 4, Uint32(ea))
            P.st_shared_u32(base + self.off_tile_tok + (ta * 8 + sa) * 4, Uint32(lane >> 3))
            P.st_shared_f32(base + self.off_tile_w + (ta * 8 + sa) * 4, wa)
            if lane < 16:
                if sb == 0:
                    P.st_shared_u32(base + self.off_tile_e + tb * 4, Uint32(eb))
                P.st_shared_u32(base + self.off_tile_tok + (tb * 8 + sb) * 4, Uint32((lane + 32) >> 3))
                P.st_shared_f32(base + self.off_tile_w + (tb * 8 + sb) * 4, wb)
            if lane == 0:
                ntiles = na + P.popc(lb)
                nblocks = (ntiles * self.q_groups - cl + nclusters - 1) // nclusters
                P.st_shared_u32(misc + M_NTILES, Uint32(ntiles))
                P.st_shared_u32(misc + M_NBLOCKS, Uint32(nblocks))
                P.st_shared_u32(misc + M_NUNITS, Uint32(nblocks))
            cute.arch.sync_warp()
    else:
        @cute.jit
        def pack_h54_m6(self, ids, topw, base, misc, cl, nclusters, lane):
            """Pack 48 valid H54 picks in order of first occurrence. Each row has 8 distinct ids.

            A = picks 0..31, B = picks 32..47. Three full-warp matches cover all pairs using
            (A_lo, A_hi), (A_lo, B), (B, A_hi). A pick's slot is its number of earlier matches.
            Its tile is the number of leaders (slot == 0) before its first matching pick.
            """
            ea = P.ld_cg_s32(ids + Int64(lane) * 4)
            eb = P.ld_cg_s32_pred(ids + Int64(lane + 32) * 4, Int32(lane < 16))
            wa = P.ld_cg_f32(topw + Int64(lane) * 4)
            wb = P.ld_cg_f32_pred(topw + Int64(lane + 32) * 4, Int32(lane < 16))

            # The fast pack scratch and tile arrays are disjoint from the in-flight ring loads.
            neg4 = (Uint32(0xFFFFFFFF),) * 4
            zero4 = (Uint32(0),) * 4
            for i in cutlass.range_constexpr(3):  # 48 tiles x 8 slots x 4 bytes
                off = (lane + 32 * i) * 16
                P.st_shared_v4(base + OFF_TILE_TOK + off, neg4)
                P.st_shared_v4(base + self.off_tile_w + off, zero4)

            lo = ea
            hi = eb
            b_hi = cute.arch.shuffle_sync_bfly(eb, 16)
            if lane >= 16:
                lo = b_hi
                hi = ea
            ma = P.match_any_sync(ea)
            mix_lo = P.match_any_sync(lo)
            mix_hi = P.match_any_sync(hi)
            # Only lanes 0..15 use these two masks, but the shuffle needs all lanes.
            ba = (Uint32(cute.arch.shuffle_sync_bfly(mix_lo, 16)) & Uint32(0xFFFF)) | (
                mix_hi & Uint32(0xFFFF0000)
            )
            mb = mix_hi & Uint32(0xFFFF)
            lt = (Uint32(1) << Uint32(lane)) - Uint32(1)
            sa = P.popc(ma & lt)
            sb = P.popc(ba) + P.popc(mb & lt)
            la = Uint32(cute.arch.vote_ballot_sync(sa == 0))
            lb = Uint32(cute.arch.vote_ballot_sync((sb == 0) & (lane < 16)))
            na = P.popc(la)
            # Isolate the lowest matching bit and count leaders below it.
            ta = P.popc(la & ((ma & (Uint32(0) - ma)) - Uint32(1)))
            tb = na + P.popc(lb & ((mb & (Uint32(0) - mb)) - Uint32(1)))
            if ba != 0:
                tb = P.popc(la & ((ba & (Uint32(0) - ba)) - Uint32(1)))

            cute.arch.sync_warp()
            if sa == 0:
                P.st_shared_u32(base + OFF_TILE_E + ta * 4, Uint32(ea))
            P.st_shared_u32(base + OFF_TILE_TOK + (ta * 8 + sa) * 4, Uint32(lane >> 3))
            P.st_shared_f32(base + self.off_tile_w + (ta * 8 + sa) * 4, wa)
            if lane < 16:
                if sb == 0:
                    P.st_shared_u32(base + OFF_TILE_E + tb * 4, Uint32(eb))
                P.st_shared_u32(base + OFF_TILE_TOK + (tb * 8 + sb) * 4, Uint32((lane + 32) >> 3))
                P.st_shared_f32(base + self.off_tile_w + (tb * 8 + sb) * 4, wb)
            if lane == 0:
                ntiles = na + P.popc(lb)
                nblocks = (ntiles * self.q_groups - cl + nclusters - 1) // nclusters
                P.st_shared_u32(misc + M_NTILES, Uint32(ntiles))
                P.st_shared_u32(misc + M_NBLOCKS, Uint32(nblocks))
                P.st_shared_u32(misc + M_NUNITS, Uint32(nblocks))
            cute.arch.sync_warp()

    @cute.jit
    def throttle(self, misc, it, depth):
        """bal / depth: issue chunk `it` only once chunk it - depth has been consumed (0 = off)."""
        if cutlass.const_expr(self.bal != 0 or self.depth != 0):
            if (depth > 0) & (it >= depth):
                j = it - depth
                P.mbarrier_wait_parity(misc + B_EMPTY + 8 * (j % RING), (j // RING) & 1)

    @cute.jit
    def fc1_chunk(self, tmap_ptr, sf13, dst, expert, quarter, crank, c, bar, policy):
        """Load 1 of 2 FC1 chunks (32 KiB weights + 4 KiB scales) for H=4096."""
        if cutlass.const_expr(self.tp16_pipeline):
            src = (
                sf13
                + Int64(expert) * self.sf13_per_expert
                + Int64(64 * quarter + 16 * crank + 8 * c) * 512
            )
            sf_bar = bar + B_XREADY - B_FULL
            P.mbarrier_arrive_expect_tx(sf_bar, 4096)
            P.bulk_copy_g2s(dst + 32768, src, 4096, sf_bar, policy)
        P.tma_load_3d(
            dst,
            tmap_ptr,
            0,
            expert * self.fc1_rows + 128 * quarter,
            crank * 4 + 2 * c,
            bar,
            policy,
        )
        if cutlass.const_expr(not self.tp16_pipeline):
            src = (
                sf13
                + Int64(expert) * self.sf13_per_expert
                + Int64(64 * quarter + 16 * crank + 8 * c) * 512
            )
            P.bulk_copy_g2s(dst + 32768, src, 4096, bar, policy)

    @cute.jit
    def ring_tail(self, misc, it):
        first = it - RING
        if first < 0:
            first = Int32(0)
        for c in cutlass.range(first, it, unroll=1):
            P.mbarrier_wait_parity(misc + B_EMPTY + 8 * (c % RING), (c // RING) & 1)

    if not agentx.C1:
        @cute.jit
        def routed_h(self, acc, g1, gs2, r0, hbuf, qd, lane, width: cutlass.Constexpr[int]):
            """Exact SwiGLU (with optional swiglu_limit=10.0) + NVFP4 block-16 quant in registers."""
            gate = (lane & 8) != 0
            hv = []
            am = []
            for n in cutlass.range_constexpr(width):
                mine = P.mul_f32(g1, acc[n])
                up = cute.arch.shuffle_sync_bfly(mine, 8)
                if cutlass.const_expr(self.swiglu_limit > 0.0):
                    lim = Float32(self.swiglu_limit)
                    nlim = Float32(-self.swiglu_limit)
                    g_val = P.min_f32(mine, lim)
                    u_val = P.max_f32(P.min_f32(up, lim), nlim)
                    h = P.mul_f32(P.silu_fast(g_val), u_val)
                else:
                    h = P.mul_f32(P.silu_fast(mine), up)
                hv.append(h)
                a = Float32(0.0)
                if gate:
                    a = P.abs_f32(h)
                am.append(a)
            for n in cutlass.range_constexpr(width):
                if cutlass.const_expr(self.batch):
                    # The complementary 16 lanes were explicitly zeroed above.
                    am[n] = cute.arch.warp_redux_sync(am[n], "fmax")
                else:
                    for off in (16, 4, 2, 1):
                        am[n] = P.max_f32(am[n], cute.arch.shuffle_sync_bfly(am[n], off))
            hq = []
            sfb = []
            for n in cutlass.range_constexpr(width):
                osc, sf = P.nvfp4_block_scale(am[n], gs2)
                hq.append(P.mul_f32(hv[n], osc))
                sfb.append(sf)
            if cutlass.const_expr(self.batch):
                # Lanes 8..15 and 24..31 hold the low and high nibbles.
                # Convert a pair per thread instead of gathering eight values.
                for n in cutlass.range_constexpr(width):
                    r = r0 + n
                    packed = _pair_fp4(hq[n], cute.arch.shuffle_sync_bfly(hq[n], 16))
                    if (lane >= 8) & (lane < 16):
                        off = (qd >> 1) * 128 + r * 16 + (qd & 1) * 8
                        P.st_shared_b8(hbuf + off + (lane & 7), packed)
                    if lane == 8:
                        P.st_shared_b8(hbuf + 256 + r * 16 + qd, sfb[n])
            else:
                wbase = (lane >> 2) & 1
                words = []
                for n in cutlass.range_constexpr(width):
                    q = [
                        cute.arch.shuffle_sync(hq[n], 8 + 4 * wbase + (kk >> 1) + 16 * (kk & 1))
                        for kk in range(8)
                    ]
                    words.append(P.e2m1x8(*q))
                for n in cutlass.range_constexpr(width):
                    r = r0 + n
                    if (lane == 8) | (lane == 12):
                        off = Int32(0)
                        if lane == 12:
                            off = Int32(4)
                        P.st_shared_u32(
                            hbuf + (qd >> 1) * 128 + r * 16 + (qd & 1) * 8 + off, words[n]
                        )
                    if lane == 8:
                        P.st_shared_b8(hbuf + 256 + r * 16 + qd, sfb[n])
    else:
        @cute.jit
        def routed_h(self, acc, g1, gs2, r0, hbuf, qd, lane, width: cutlass.Constexpr[int]):
            """Exact SwiGLU (with optional swiglu_limit=10.0) + NVFP4 block-16 quant in registers."""
            gate = (lane & 8) != 0
            hv = []
            am = []
            for n in cutlass.range_constexpr(width):
                mine = P.mul_f32(g1, acc[n])
                up = cute.arch.shuffle_sync_bfly(mine, 8)
                if cutlass.const_expr(self.swiglu_limit > 0.0):
                    lim = Float32(self.swiglu_limit)
                    nlim = Float32(-self.swiglu_limit)
                    g_val = P.min_f32(mine, lim)
                    u_val = P.max_f32(P.min_f32(up, lim), nlim)
                    h = P.mul_f32(P.silu_fast(g_val), u_val)
                else:
                    h = P.mul_f32(P.silu_fast(mine), up)
                hv.append(h)
                a = Float32(0.0)
                if gate:
                    a = P.abs_f32(h)
                am.append(a)
            for n in cutlass.range_constexpr(width):
                if cutlass.const_expr(self.early_fc1):
                    # Non-gate lanes contribute zero. All 16 gate lanes in
                    # one warp belong to the same block of quantization scales.
                    am[n] = P.warp_max_f32(am[n])
                else:
                    for off in (16, 4, 2, 1):
                        am[n] = P.max_f32(am[n], cute.arch.shuffle_sync_bfly(am[n], off))
            hq = []
            sfb = []
            for n in cutlass.range_constexpr(width):
                osc, sf = P.nvfp4_block_scale(am[n], gs2)
                hq.append(P.mul_f32(hv[n], osc))
                sfb.append(sf)
            if cutlass.const_expr(self.early_fc1):
                # Lane i+8 writes byte i. The other half warp supplies its high nibble.
                for n in cutlass.range_constexpr(width):
                    r = r0 + n
                    byte = P.e2m1x2(hq[n], cute.arch.shuffle_sync_bfly(hq[n], 16))
                    if (lane >= 8) & (lane < 16):
                        dst = hbuf + (qd >> 1) * 128 + r * 16 + (qd & 1) * 8
                        P.st_shared_b8(dst + (lane & 7), byte)
                    if lane == 8:
                        P.st_shared_b8(hbuf + 256 + r * 16 + qd, sfb[n])
            else:
                wbase = (lane >> 2) & 1
                words = []
                for n in cutlass.range_constexpr(width):
                    q = [
                        cute.arch.shuffle_sync(hq[n], 8 + 4 * wbase + (kk >> 1) + 16 * (kk & 1))
                        for kk in range(8)
                    ]
                    words.append(P.e2m1x8(*q))
                for n in cutlass.range_constexpr(width):
                    r = r0 + n
                    if (lane == 8) | (lane == 12):
                        off = Int32(0)
                        if lane == 12:
                            off = Int32(4)
                        P.st_shared_u32(
                            hbuf + (qd >> 1) * 128 + r * 16 + (qd & 1) * 8 + off, words[n]
                        )
                    if lane == 8:
                        P.st_shared_b8(hbuf + 256 + r * 16 + qd, sfb[n])

    if agentx.TP4_C1:
        # ------------------------------------------------------------ warp 0: TMA producer
        @cute.jit
        def producer_warp(
            self,
            tmap_ptr,
            sf13,
            fc2pack,
            base,
            misc,
            crank,
            cl,
            nclusters,
            nunits,
            lane,
        ):
            policy = P.l2_policy("evict_first")
            depth = Int32(self.depth)
            if cutlass.const_expr(self.bal != 0):
                total_b = Int32(P.ld_shared_u32(misc + M_NTILES)) * self.q_groups
                maxb = (total_b + nclusters - 1) // nclusters
                light = (nunits // self.q_acc) < maxb
                dl = Int32(self.bal)
                if cutlass.const_expr(self.bal == 1):
                    dl = Int32(0)
                    if maxb > 6:
                        dl = Int32(3)
                    elif maxb > 2:
                        dl = Int32(2)
                if light & (dl > 0):
                    if (depth == 0) | (dl < depth):
                        depth = dl
            if (lane == 0) & (nunits > 0):
                t0, q0, _, _ = self.unit_tile_q(cl, nclusters, Int32(0))
                e0 = P.ld_shared_s32(base + OFF_TILE_E + t0 * 4)
                npre = 2 if cutlass.const_expr(self.pre == 2) else 1
                for c in cutlass.range_constexpr(npre):
                    if cutlass.const_expr(not self.early_fc1):
                        P.mbarrier_arrive_expect_tx(misc + B_FULL + 8 * c, BIG)
                        self.fc1_chunk(
                            tmap_ptr,
                            sf13,
                            base + OFF_RING + c * BIG,
                            e0,
                            q0,
                            crank,
                            c,
                            misc + B_FULL + 8 * c,
                            policy,
                        )
                pre0 = Int32(npre)
                it = Int32(npre)
                if cutlass.const_expr(self.early_fc1):
                    sibling = cl + nclusters < TOP_K * self.q_groups
                    if sibling:
                        it = it + 2
                if cutlass.const_expr(self.trace_addr != 0 and not self.early_fc1):
                    self.tr(5)

                for k in cutlass.range(nunits + LOOKAHEAD, unroll=1):
                    for part in cutlass.range_constexpr(2):
                        i = k if part == 0 else k - LOOKAHEAD
                        if (i >= 0) & (i < nunits):
                            ti, qi, _, _ = self.unit_tile_q(cl, nclusters, i)
                            ei = P.ld_shared_s32(base + OFF_TILE_E + ti * 4)
                            if cutlass.const_expr(part == 0):
                                c0 = Int32(0)
                                if i == 0:
                                    c0 = pre0
                                if cutlass.const_expr(self.early_fc1):
                                    if (i == 1) & sibling:
                                        c0 = Int32(2)
                                for c in cutlass.range(c0, FC1_CHUNKS, unroll=1):
                                    s = it % RING
                                    self.throttle(misc, it, depth)
                                    if it >= RING:
                                        P.mbarrier_wait_parity(
                                            misc + B_EMPTY + 8 * s, ((it // RING) - 1) & 1
                                        )
                                    P.mbarrier_arrive_expect_tx(misc + B_FULL + 8 * s, BIG)
                                    self.fc1_chunk(
                                        tmap_ptr,
                                        sf13,
                                        base + OFF_RING + s * BIG,
                                        ei,
                                        qi,
                                        crank,
                                        c,
                                        misc + B_FULL + 8 * s,
                                        policy,
                                    )
                                    it = it + 1
                            else:
                                # FC2 = 1 single BIG chunk (8 tiles = 36,864 B)
                                src2 = (
                                    fc2pack
                                    + (
                                        (Int64(ei) * self.quarters + Int64(qi)) * 4
                                        + Int64(crank)
                                    )
                                    * FC2_RECORD
                                )
                                s = it % RING
                                self.throttle(misc, it, depth)
                                if it >= RING:
                                    P.mbarrier_wait_parity(
                                        misc + B_EMPTY + 8 * s, ((it // RING) - 1) & 1
                                    )
                                P.mbarrier_arrive_expect_tx(misc + B_FULL + 8 * s, BIG)
                                P.bulk_copy_g2s(
                                    base + OFF_RING + s * BIG,
                                    src2,
                                    BIG,
                                    misc + B_FULL + 8 * s,
                                    policy,
                                )
                                it = it + 1
                if cutlass.const_expr(self.trace_addr != 0):
                    self.tr(16)
                self.ring_tail(misc, it)
            cute.arch.sync_warp()
    elif agentx.TP8_C1:
        # ------------------------------------------------------------ warp 0: TMA producer
        @cute.jit
        def producer_warp(
            self,
            tmap_ptr,
            sf13,
            fc2pack,
            base,
            misc,
            crank,
            cl,
            nclusters,
            nunits,
            lane,
        ):
            policy = P.l2_policy("evict_first")
            depth = Int32(self.depth)
            if cutlass.const_expr(self.bal != 0):
                total_b = Int32(P.ld_shared_u32(misc + M_NTILES)) * self.q_groups
                maxb = (total_b + nclusters - 1) // nclusters
                light = (nunits // self.q_acc) < maxb
                dl = Int32(self.bal)
                if cutlass.const_expr(self.bal == 1):
                    dl = Int32(0)
                    if maxb > 6:
                        dl = Int32(3)
                    elif maxb > 2:
                        dl = Int32(2)
                if light & (dl > 0):
                    if (depth == 0) | (dl < depth):
                        depth = dl
            if (lane == 0) & (nunits > 0):
                t0, q0, _, _ = self.unit_tile_q(cl, nclusters, Int32(0))
                e0 = P.ld_shared_s32(base + OFF_TILE_E + t0 * 4)
                npre = 2 if cutlass.const_expr(self.pre == 2) else 1
                for c in cutlass.range_constexpr(npre):
                    if cutlass.const_expr(not self.early_fc1):
                        P.mbarrier_arrive_expect_tx(misc + B_FULL + 8 * c, BIG)
                        self.fc1_chunk(
                            tmap_ptr,
                            sf13,
                            base + OFF_RING + c * BIG,
                            e0,
                            q0,
                            crank,
                            c,
                            misc + B_FULL + 8 * c,
                            policy,
                        )
                pre0 = Int32(npre)
                it = Int32(npre)
                if cutlass.const_expr(self.early_fc1):
                    if cutlass.const_expr(self.inter == 256):
                        # Only the first 32 units are known before warp 0 finishes packing.
                        if cl >= TOP_K * self.q_groups:
                            pre0 = Int32(0)
                            it = Int32(0)
                    sibling = cl + nclusters < TOP_K * self.q_groups
                    if sibling:
                        it = it + 2
                if cutlass.const_expr(self.trace_addr != 0 and not self.early_fc1):
                    self.tr(5)

                for k in cutlass.range(nunits + LOOKAHEAD, unroll=1):
                    for part in cutlass.range_constexpr(2):
                        i = k if part == 0 else k - LOOKAHEAD
                        if (i >= 0) & (i < nunits):
                            ti, qi, _, _ = self.unit_tile_q(cl, nclusters, i)
                            ei = P.ld_shared_s32(base + OFF_TILE_E + ti * 4)
                            if cutlass.const_expr(part == 0):
                                c0 = Int32(0)
                                if i == 0:
                                    c0 = pre0
                                if cutlass.const_expr(self.early_fc1):
                                    if (i == 1) & sibling:
                                        c0 = Int32(2)
                                for c in cutlass.range(c0, FC1_CHUNKS, unroll=1):
                                    s = it % RING
                                    self.throttle(misc, it, depth)
                                    if it >= RING:
                                        P.mbarrier_wait_parity(
                                            misc + B_EMPTY + 8 * s, ((it // RING) - 1) & 1
                                        )
                                    P.mbarrier_arrive_expect_tx(misc + B_FULL + 8 * s, BIG)
                                    self.fc1_chunk(
                                        tmap_ptr,
                                        sf13,
                                        base + OFF_RING + s * BIG,
                                        ei,
                                        qi,
                                        crank,
                                        c,
                                        misc + B_FULL + 8 * s,
                                        policy,
                                    )
                                    it = it + 1
                            else:
                                # FC2 = 1 single BIG chunk (8 tiles = 36,864 B)
                                src2 = (
                                    fc2pack
                                    + (
                                        (Int64(ei) * self.quarters + Int64(qi)) * 4
                                        + Int64(crank)
                                    )
                                    * FC2_RECORD
                                )
                                s = it % RING
                                self.throttle(misc, it, depth)
                                if it >= RING:
                                    P.mbarrier_wait_parity(
                                        misc + B_EMPTY + 8 * s, ((it // RING) - 1) & 1
                                    )
                                P.mbarrier_arrive_expect_tx(misc + B_FULL + 8 * s, BIG)
                                P.bulk_copy_g2s(
                                    base + OFF_RING + s * BIG,
                                    src2,
                                    BIG,
                                    misc + B_FULL + 8 * s,
                                    policy,
                                )
                                it = it + 1
                if cutlass.const_expr(self.trace_addr != 0):
                    self.tr(16)
                self.ring_tail(misc, it)
            cute.arch.sync_warp()
    elif agentx.TP16_C1:
        # ------------------------------------------------------------ warp 0: TMA producer
        @cute.jit
        def producer_warp(
            self,
            tmap_ptr,
            sf13,
            fc2pack,
            base,
            misc,
            crank,
            cl,
            nclusters,
            nunits,
            lane,
        ):
            policy = P.l2_policy("evict_first")
            depth = Int32(self.depth)
            if cutlass.const_expr(self.tp16_pipeline):
                # Keep depth three on complete waves. Let only the long
                # clusters issue all four slots of an uneven third wave.
                total = Int32(P.ld_shared_u32(misc + M_NTILES)) * self.q_groups
                if (nunits >= 3) & (nunits * nclusters > total) & ((nunits - 1) * nclusters < total):
                    depth = Int32(0)
            if cutlass.const_expr(self.bal != 0):
                total_b = Int32(P.ld_shared_u32(misc + M_NTILES)) * self.q_groups
                maxb = (total_b + nclusters - 1) // nclusters
                light = (nunits // self.q_acc) < maxb
                dl = Int32(self.bal)
                if cutlass.const_expr(self.bal == 1):
                    dl = Int32(0)
                    if maxb > 6:
                        dl = Int32(3)
                    elif maxb > 2:
                        dl = Int32(2)
                if light & (dl > 0):
                    if (depth == 0) | (dl < depth):
                        depth = dl
            if (lane == 0) & (nunits > 0):
                t0, q0, _, _ = self.unit_tile_q(cl, nclusters, Int32(0))
                e0 = P.ld_shared_s32(base + self.off_tile_e + t0 * 4)
                npre = 2 if cutlass.const_expr(self.pre == 2) else 1
                for c in cutlass.range_constexpr(npre):
                    if cutlass.const_expr(not self.early_fc1):
                        P.mbarrier_arrive_expect_tx(misc + B_FULL + 8 * c, self.fc1_wait)
                        self.fc1_chunk(
                            tmap_ptr,
                            sf13,
                            base + OFF_RING + c * BIG,
                            e0,
                            q0,
                            crank,
                            c,
                            misc + B_FULL + 8 * c,
                            policy,
                        )
                pre0 = Int32(npre)
                it = Int32(npre)
                if cutlass.const_expr(self.early_fc1):
                    if cutlass.const_expr(self.inter == 128):
                        # Only the first four rows were inspected by warp 7. Tile order
                        # is the order of the first pick of each expert in the batch.
                        if P.ld_shared_s32(base + self.off_tile_tok + t0 * 32) >= 4:
                            pre0 = Int32(0)
                            it = Int32(0)
                        sibling = cl + nclusters < TOP_K * self.q_groups
                        if nunits > 1:
                            t1 = (cl + nclusters) // self.q_groups
                            sibling = P.ld_shared_s32(base + self.off_tile_tok + t1 * 32) < 4
                    else:
                        sibling = cl + nclusters < TOP_K * self.q_groups
                    if sibling:
                        it = it + 2
                if cutlass.const_expr(self.trace_addr != 0 and not self.early_fc1):
                    self.tr(5)

                for k in cutlass.range(nunits + LOOKAHEAD, unroll=1):
                    for part in cutlass.range_constexpr(2):
                        i = k if part == 0 else k - LOOKAHEAD
                        if (i >= 0) & (i < nunits):
                            ti, qi, _, _ = self.unit_tile_q(cl, nclusters, i)
                            ei = P.ld_shared_s32(base + self.off_tile_e + ti * 4)
                            if cutlass.const_expr(part == 0):
                                c0 = Int32(0)
                                if i == 0:
                                    c0 = pre0
                                if cutlass.const_expr(self.early_fc1):
                                    if (i == 1) & sibling:
                                        c0 = Int32(2)
                                for c in cutlass.range(c0, FC1_CHUNKS, unroll=1):
                                    s = it % RING
                                    self.throttle(misc, it, depth)
                                    if it >= RING:
                                        P.mbarrier_wait_parity(
                                            misc + B_EMPTY + 8 * s, ((it // RING) - 1) & 1
                                        )
                                    P.mbarrier_arrive_expect_tx(misc + B_FULL + 8 * s, self.fc1_wait)
                                    self.fc1_chunk(
                                        tmap_ptr,
                                        sf13,
                                        base + OFF_RING + s * BIG,
                                        ei,
                                        qi,
                                        crank,
                                        c,
                                        misc + B_FULL + 8 * s,
                                        policy,
                                    )
                                    it = it + 1
                            else:
                                # FC2 = 1 single BIG chunk (8 tiles = 36,864 B)
                                src2 = (
                                    fc2pack
                                    + (
                                        (Int64(ei) * self.quarters + Int64(qi)) * 4
                                        + Int64(crank)
                                    )
                                    * FC2_RECORD
                                )
                                s = it % RING
                                self.throttle(misc, it, depth)
                                if it >= RING:
                                    P.mbarrier_wait_parity(
                                        misc + B_EMPTY + 8 * s, ((it // RING) - 1) & 1
                                    )
                                P.mbarrier_arrive_expect_tx(misc + B_FULL + 8 * s, BIG)
                                P.bulk_copy_g2s(
                                    base + OFF_RING + s * BIG,
                                    src2,
                                    BIG,
                                    misc + B_FULL + 8 * s,
                                    policy,
                                )
                                # Keep the scale phase in step on FC2 slots
                                # even though FC2 transfers scales and data together.
                                if cutlass.const_expr(self.tp16_pipeline):
                                    P.mbarrier_arrive(misc + B_XREADY + 8 * s)
                                it = it + 1
                if cutlass.const_expr(self.trace_addr != 0):
                    self.tr(16)
                self.ring_tail(misc, it)
            cute.arch.sync_warp()
    else:
        # ------------------------------------------------------------ warp 0: TMA producer
        @cute.jit
        def producer_warp(
            self,
            tmap_ptr,
            sf13,
            fc2pack,
            base,
            misc,
            crank,
            cl,
            nclusters,
            nunits,
            lane,
        ):
            policy = P.l2_policy("evict_first")
            depth = Int32(self.depth)
            if cutlass.const_expr(self.bal != 0):
                total_b = Int32(P.ld_shared_u32(misc + M_NTILES)) * self.q_groups
                maxb = (total_b + nclusters - 1) // nclusters
                light = (nunits // self.q_acc) < maxb
                dl = Int32(self.bal)
                if cutlass.const_expr(self.bal == 1):
                    dl = Int32(0)
                    if maxb > 6:
                        dl = Int32(3)
                    elif maxb > 2:
                        dl = Int32(2)
                if light & (dl > 0):
                    if (depth == 0) | (dl < depth):
                        depth = dl
            if (lane == 0) & (nunits > 0):
                t0, q0, _, _ = self.unit_tile_q(cl, nclusters, Int32(0))
                e0 = P.ld_shared_s32(base + OFF_TILE_E + t0 * 4)
                npre = 2 if cutlass.const_expr(self.pre == 2) else 1
                for c in cutlass.range_constexpr(npre):
                    if cutlass.const_expr(not (self.early_fc1 or self.batch)):
                        P.mbarrier_arrive_expect_tx(misc + B_FULL + 8 * c, BIG)
                        self.fc1_chunk(
                            tmap_ptr,
                            sf13,
                            base + OFF_RING + c * BIG,
                            e0,
                            q0,
                            crank,
                            c,
                            misc + B_FULL + 8 * c,
                            policy,
                        )
                pre0 = Int32(npre)
                it = Int32(npre)
                if cutlass.const_expr(self.trace_addr != 0 and not (self.early_fc1 or self.batch)):
                    self.tr(5)

                for k in cutlass.range(nunits + LOOKAHEAD, unroll=1):
                    for part in cutlass.range_constexpr(2):
                        i = k if part == 0 else k - LOOKAHEAD
                        if (i >= 0) & (i < nunits):
                            ti, qi, _, _ = self.unit_tile_q(cl, nclusters, i)
                            ei = P.ld_shared_s32(base + OFF_TILE_E + ti * 4)
                            if cutlass.const_expr(part == 0):
                                c0 = Int32(0)
                                if i == 0:
                                    c0 = pre0
                                for c in cutlass.range(c0, FC1_CHUNKS, unroll=1):
                                    s = it % RING
                                    self.throttle(misc, it, depth)
                                    if it >= RING:
                                        P.mbarrier_wait_parity(
                                            misc + B_EMPTY + 8 * s, ((it // RING) - 1) & 1
                                        )
                                    P.mbarrier_arrive_expect_tx(misc + B_FULL + 8 * s, BIG)
                                    self.fc1_chunk(
                                        tmap_ptr,
                                        sf13,
                                        base + OFF_RING + s * BIG,
                                        ei,
                                        qi,
                                        crank,
                                        c,
                                        misc + B_FULL + 8 * s,
                                        policy,
                                    )
                                    it = it + 1
                            else:
                                # FC2 = 1 single BIG chunk (8 tiles = 36,864 B)
                                src2 = (
                                    fc2pack
                                    + (
                                        (Int64(ei) * self.quarters + Int64(qi)) * 4
                                        + Int64(crank)
                                    )
                                    * FC2_RECORD
                                )
                                s = it % RING
                                self.throttle(misc, it, depth)
                                if it >= RING:
                                    P.mbarrier_wait_parity(
                                        misc + B_EMPTY + 8 * s, ((it // RING) - 1) & 1
                                    )
                                P.mbarrier_arrive_expect_tx(misc + B_FULL + 8 * s, BIG)
                                P.bulk_copy_g2s(
                                    base + OFF_RING + s * BIG,
                                    src2,
                                    BIG,
                                    misc + B_FULL + 8 * s,
                                    policy,
                                )
                                it = it + 1
                if cutlass.const_expr(self.trace_addr != 0):
                    self.tr(16)
                self.ring_tail(misc, it)
            cute.arch.sync_warp()

    if agentx.TP16_C1:
        # ------------------------------------------------------------ warp 1: MMA issue
        @cute.jit
        def mma_warp(self, base, misc, tm, nunits):
            lead = P.elect_leader()
            s_ring = base + OFF_RING
            it = Int32(0)

            for k in cutlass.range(nunits + LOOKAHEAD, unroll=1):
                if k < nunits:
                    b = k & 1
                    blk = k // self.q_acc
                    ql = k % self.q_acc
                    xb = Int32(0) if cutlass.const_expr(self.early_fc1) else blk & 1
                    if k >= 2:
                        P.mbarrier_wait_parity(
                            misc + B_ACC1_EMPTY + 8 * b, ((k >> 1) - 1) & 1
                        )
                        P.tc_fence_after()
                    if (k == 0) | ((ql == 0) & (not self.early_fc1)):
                        P.mbarrier_wait_parity(misc + B_SFX_READY + 8 * xb, (blk >> 1) & 1)
                        P.tc_fence_after()
                    x_base = base + OFF_X + xb * X_SLOT_STRIDE
                    for c in cutlass.range_constexpr(FC1_CHUNKS):
                        s = it % RING
                        P.mbarrier_wait_parity(misc + B_FULL + 8 * s, (it // RING) & 1)
                        if cutlass.const_expr(self.trace_addr != 0 and c == 0):
                            if k == 0:
                                self.tr(6)
                        P.mbarrier_wait_parity(misc + B_SFA_FULL + 8 * s, (it // RING) & 1)
                        P.tc_fence_after()
                        a0 = P.smem_desc(s_ring + s * BIG, 16, 1024, 2)
                        b0 = P.smem_desc(x_base + 2048 * c, 128, 1024, 0)
                        P.tc_burst(
                            lead,
                            tm + T_ACC1 + 8 * b,
                            a0,
                            b0,
                            tm + T_SFA + 32 * s,
                            tm + T_SFB_X + xb * self.x_stride + 32 * c,
                            Int32(c != 0),
                            0,
                            misc + B_EMPTY + 8 * s,
                            0,
                            0,
                            mmas=FC1_MMAS,
                            block_scaled=True,
                            idesc=IDESC_NVF4,
                        )
                        cute.arch.sync_warp()
                        it = it + 1
                    P.tc_commit(lead, misc + B_ACC1_FULL + 8 * b)
                    if ql == self.q_acc - 1:
                        if cutlass.const_expr(not self.early_fc1):
                            P.tc_commit(lead, misc + B_SFX_FREE)
                            P.tc_commit(lead, misc + B_XFREE + 8 * xb)
                    cute.arch.sync_warp()

                if (k >= LOOKAHEAD) & (k - LOOKAHEAD < nunits):
                    i = k - LOOKAHEAD
                    iblk = i // self.q_acc
                    iql = i % self.q_acc
                    ab = iblk & 1
                    if (iql == 0) & (iblk >= 2):
                        P.mbarrier_wait_parity(
                            misc + B_ACC2_EMPTY + 8 * ab, ((iblk >> 1) - 1) & 1
                        )
                        P.tc_fence_after()
                    hb = i % H_BUFS
                    P.mbarrier_wait_parity(misc + B_SFH_READY + 8 * hb, (i // H_BUFS) & 1)
                    P.tc_fence_after()
                    acc2_tm = tm + T_ACC2_A
                    if ab != 0:
                        acc2_tm = tm + T_ACC2_B
                    hb_desc = P.smem_desc(base + self.off_h + H_BUF * hb, 128, 256, 0)
                    acc_flag = Int32(iql != 0)
                    s = it % RING
                    P.mbarrier_wait_parity(misc + B_FULL + 8 * s, (it // RING) & 1)
                    if cutlass.const_expr(self.trace_addr != 0):
                        if i == nunits - 1:
                            self.tr(15)
                    P.mbarrier_wait_parity(misc + B_SFA_FULL + 8 * s, (it // RING) & 1)
                    P.tc_fence_after()
                    a0 = P.smem_desc(s_ring + s * BIG, 128, 256, 0)
                    P.tc_burst(
                        lead,
                        acc2_tm,
                        a0,
                        hb_desc,
                        tm + T_SFA + 32 * s,
                        tm + T_SFB_H + 4 * hb,
                        acc_flag,
                        0,
                        misc + B_EMPTY + 8 * s,
                        0,
                        0,
                        mmas=FC2_MMAS_ACC,
                        block_scaled=True,
                        idesc=IDESC_NVF4,
                    )
                    cute.arch.sync_warp()
                    it = it + 1
                    if iql == self.q_acc - 1:
                        P.tc_commit(lead, misc + B_ACC2_FULL + 8 * ab)
                        cute.arch.sync_warp()
    elif not agentx.C1:
        # ------------------------------------------------------------ warp 1: MMA issue
        @cute.jit
        def mma_warp(self, base, misc, tm, nunits):
            lead = P.elect_leader()
            s_ring = base + OFF_RING
            it = Int32(0)

            for k in cutlass.range(nunits + LOOKAHEAD, unroll=1):
                if k < nunits:
                    b = k & 1
                    blk = k // self.q_acc
                    ql = k % self.q_acc
                    xb = blk & 1
                    if k >= 2:
                        P.mbarrier_wait_parity(
                            misc + B_ACC1_EMPTY + 8 * b, ((k >> 1) - 1) & 1
                        )
                        P.tc_fence_after()
                    if ql == 0:
                        P.mbarrier_wait_parity(misc + B_SFX_READY + 8 * xb, (blk >> 1) & 1)
                        P.tc_fence_after()
                    x_base = base + OFF_X + xb * X_SLOT_STRIDE
                    for c in cutlass.range_constexpr(FC1_CHUNKS):
                        s = it % RING
                        P.mbarrier_wait_parity(misc + B_FULL + 8 * s, (it // RING) & 1)
                        if cutlass.const_expr(self.trace_addr != 0 and c == 0):
                            if k == 0:
                                self.tr(6)
                        P.mbarrier_wait_parity(misc + B_SFA_FULL + 8 * s, (it // RING) & 1)
                        P.tc_fence_after()
                        a0 = P.smem_desc(s_ring + s * BIG, 16, 1024, 2)
                        b0 = P.smem_desc(x_base + 2048 * c, 128, 1024, 0)
                        P.tc_burst(
                            lead,
                            tm + T_ACC1 + 8 * b,
                            a0,
                            b0,
                            tm + T_SFA + 32 * s,
                            tm + T_SFB_X + 32 * c,
                            Int32(c != 0),
                            0,
                            misc + B_EMPTY + 8 * s,
                            0,
                            0,
                            mmas=FC1_MMAS,
                            block_scaled=True,
                            idesc=IDESC_NVF4,
                        )
                        cute.arch.sync_warp()
                        it = it + 1
                    P.tc_commit(lead, misc + B_ACC1_FULL + 8 * b)
                    if ql == self.q_acc - 1:
                        P.tc_commit(lead, misc + B_SFX_FREE)
                        P.tc_commit(lead, misc + B_XFREE + 8 * xb)
                    cute.arch.sync_warp()

                if (k >= LOOKAHEAD) & (k - LOOKAHEAD < nunits):
                    i = k - LOOKAHEAD
                    iblk = i // self.q_acc
                    iql = i % self.q_acc
                    ab = iblk & 1
                    if (iql == 0) & (iblk >= 2):
                        P.mbarrier_wait_parity(
                            misc + B_ACC2_EMPTY + 8 * ab, ((iblk >> 1) - 1) & 1
                        )
                        P.tc_fence_after()
                    hb = i % H_BUFS
                    P.mbarrier_wait_parity(misc + B_SFH_READY + 8 * hb, (i // H_BUFS) & 1)
                    P.tc_fence_after()
                    acc2_tm = tm + T_ACC2_A
                    if ab != 0:
                        acc2_tm = tm + T_ACC2_B
                    hb_desc = P.smem_desc(base + OFF_H + H_BUF * hb, 128, 256, 0)
                    acc_flag = Int32(iql != 0)
                    s = it % RING
                    P.mbarrier_wait_parity(misc + B_FULL + 8 * s, (it // RING) & 1)
                    if cutlass.const_expr(self.trace_addr != 0):
                        if i == nunits - 1:
                            self.tr(15)
                    P.mbarrier_wait_parity(misc + B_SFA_FULL + 8 * s, (it // RING) & 1)
                    P.tc_fence_after()
                    a0 = P.smem_desc(s_ring + s * BIG, 128, 256, 0)
                    P.tc_burst(
                        lead,
                        acc2_tm,
                        a0,
                        hb_desc,
                        tm + T_SFA + 32 * s,
                        tm + T_SFB_H + 4 * hb,
                        acc_flag,
                        0,
                        misc + B_EMPTY + 8 * s,
                        0,
                        0,
                        mmas=FC2_MMAS_ACC,
                        block_scaled=True,
                        idesc=IDESC_NVF4,
                    )
                    cute.arch.sync_warp()
                    it = it + 1
                    if iql == self.q_acc - 1:
                        P.tc_commit(lead, misc + B_ACC2_FULL + 8 * ab)
                        cute.arch.sync_warp()
    else:
        # ------------------------------------------------------------ warp 1: MMA issue
        @cute.jit
        def mma_warp(self, base, misc, tm, nunits):
            lead = P.elect_leader()
            s_ring = base + OFF_RING
            it = Int32(0)

            for k in cutlass.range(nunits + LOOKAHEAD, unroll=1):
                if k < nunits:
                    b = k & 1
                    blk = k // self.q_acc
                    ql = k % self.q_acc
                    xb = Int32(0) if cutlass.const_expr(self.early_fc1) else blk & 1
                    if k >= 2:
                        P.mbarrier_wait_parity(
                            misc + B_ACC1_EMPTY + 8 * b, ((k >> 1) - 1) & 1
                        )
                        P.tc_fence_after()
                    if (k == 0) | ((ql == 0) & (not self.early_fc1)):
                        P.mbarrier_wait_parity(misc + B_SFX_READY + 8 * xb, (blk >> 1) & 1)
                        P.tc_fence_after()
                    x_base = base + OFF_X + xb * X_SLOT_STRIDE
                    for c in cutlass.range_constexpr(FC1_CHUNKS):
                        s = it % RING
                        P.mbarrier_wait_parity(misc + B_FULL + 8 * s, (it // RING) & 1)
                        if cutlass.const_expr(self.trace_addr != 0 and c == 0):
                            if k == 0:
                                self.tr(6)
                        P.mbarrier_wait_parity(misc + B_SFA_FULL + 8 * s, (it // RING) & 1)
                        P.tc_fence_after()
                        a0 = P.smem_desc(s_ring + s * BIG, 16, 1024, 2)
                        b0 = P.smem_desc(x_base + 2048 * c, 128, 1024, 0)
                        P.tc_burst(
                            lead,
                            tm + T_ACC1 + 8 * b,
                            a0,
                            b0,
                            tm + T_SFA + 32 * s,
                            tm + T_SFB_X + xb * self.x_stride + 32 * c,
                            Int32(c != 0),
                            0,
                            misc + B_EMPTY + 8 * s,
                            0,
                            0,
                            mmas=FC1_MMAS,
                            block_scaled=True,
                            idesc=IDESC_NVF4,
                        )
                        cute.arch.sync_warp()
                        it = it + 1
                    P.tc_commit(lead, misc + B_ACC1_FULL + 8 * b)
                    if ql == self.q_acc - 1:
                        if cutlass.const_expr(not self.early_fc1):
                            P.tc_commit(lead, misc + B_SFX_FREE)
                            P.tc_commit(lead, misc + B_XFREE + 8 * xb)
                    cute.arch.sync_warp()

                if (k >= LOOKAHEAD) & (k - LOOKAHEAD < nunits):
                    i = k - LOOKAHEAD
                    iblk = i // self.q_acc
                    iql = i % self.q_acc
                    ab = iblk & 1
                    if (iql == 0) & (iblk >= 2):
                        P.mbarrier_wait_parity(
                            misc + B_ACC2_EMPTY + 8 * ab, ((iblk >> 1) - 1) & 1
                        )
                        P.tc_fence_after()
                    hb = i % H_BUFS
                    P.mbarrier_wait_parity(misc + B_SFH_READY + 8 * hb, (i // H_BUFS) & 1)
                    P.tc_fence_after()
                    acc2_tm = tm + T_ACC2_A
                    if ab != 0:
                        acc2_tm = tm + T_ACC2_B
                    hb_desc = P.smem_desc(base + OFF_H + H_BUF * hb, 128, 256, 0)
                    acc_flag = Int32(iql != 0)
                    s = it % RING
                    P.mbarrier_wait_parity(misc + B_FULL + 8 * s, (it // RING) & 1)
                    if cutlass.const_expr(self.trace_addr != 0):
                        if i == nunits - 1:
                            self.tr(15)
                    P.mbarrier_wait_parity(misc + B_SFA_FULL + 8 * s, (it // RING) & 1)
                    P.tc_fence_after()
                    a0 = P.smem_desc(s_ring + s * BIG, 128, 256, 0)
                    P.tc_burst(
                        lead,
                        acc2_tm,
                        a0,
                        hb_desc,
                        tm + T_SFA + 32 * s,
                        tm + T_SFB_H + 4 * hb,
                        acc_flag,
                        0,
                        misc + B_EMPTY + 8 * s,
                        0,
                        0,
                        mmas=FC2_MMAS_ACC,
                        block_scaled=True,
                        idesc=IDESC_NVF4,
                    )
                    cute.arch.sync_warp()
                    it = it + 1
                    if iql == self.q_acc - 1:
                        P.tc_commit(lead, misc + B_ACC2_FULL + 8 * ab)
                        cute.arch.sync_warp()

    if agentx.C1:
        # ------------------------------------------------------------ warp 6: scale factors
        @cute.jit
        def weight_sf_warp(self, base, misc, tm, nunits):
            lead = P.elect_leader()
            s_ring = base + OFF_RING
            it = Int32(0)
            first_bar = B_XREADY if cutlass.const_expr(self.tp16_pipeline) else B_FULL

            for k in cutlass.range(nunits + LOOKAHEAD, unroll=1):
                if k < nunits:
                    for c in cutlass.range_constexpr(FC1_CHUNKS):
                        s = it % RING
                        P.mbarrier_wait_parity(misc + first_bar + 8 * s, (it // RING) & 1)
                        P.tc_fence_after()
                        sd = P.smem_desc(s_ring + s * BIG + 32768, 0, 128, 0)
                        P.tc_burst(
                            lead,
                            0,
                            0,
                            0,
                            0,
                            0,
                            0,
                            0,
                            misc + B_SFA_FULL + 8 * s,
                            tm + T_SFA + 32 * s,
                            sd,
                            cps=FC1_CPS,
                            commit=True,
                        )
                        cute.arch.sync_warp()
                        it = it + 1

                if (k >= LOOKAHEAD) & (k - LOOKAHEAD < nunits):
                    i = k - LOOKAHEAD
                    s = it % RING
                    if cutlass.const_expr(self.tp16_pipeline):
                        P.mbarrier_wait_parity(misc + B_XREADY + 8 * s, (it // RING) & 1)
                    P.mbarrier_wait_parity(misc + B_FULL + 8 * s, (it // RING) & 1)
                    P.tc_fence_after()
                    sd = P.smem_desc(s_ring + s * BIG + 16384, 0, 128, 0)
                    P.tc_burst(
                        lead,
                        0,
                        0,
                        0,
                        0,
                        0,
                        0,
                        0,
                        misc + B_SFA_FULL + 8 * s,
                        tm + T_SFA + 32 * s,
                        sd,
                        cps=FC2_CPS,
                        commit=True,
                    )
                    cute.arch.sync_warp()
                    it = it + 1

        if agentx.TP16_C1:
            @cute.jit
            def activation_sf_warp(self, base, misc, tm, nunits):
                lead = P.elect_leader()
                for k in cutlass.range(nunits + LOOKAHEAD, unroll=1):
                    if k == 0:
                        blk = k // self.q_acc
                        ql = k % self.q_acc
                        xb = Int32(0) if cutlass.const_expr(self.early_fc1) else blk & 1
                        if (k == 0) | ((ql == 0) & (not self.early_fc1)):
                            # With two TMEM slots, XFREE -> XREADY already
                            # orders the next scale copy after the last MMA read.
                            if cutlass.const_expr(not self.early_fc1):
                                if blk >= 1:
                                    P.mbarrier_wait_parity(misc + B_SFX_FREE, (blk - 1) & 1)
                                    P.tc_fence_after()
                            if cutlass.const_expr(self.early_fc1):
                                P.mbarrier_wait_parity(base + self.off_xst_bar, 0)
                            else:
                                P.mbarrier_wait_parity(misc + B_XREADY + 8 * xb, (blk >> 1) & 1)
                            P.tc_fence_after()
                            xsf_base = base + OFF_X + xb * X_SLOT_STRIDE + X_BYTES
                            d0 = P.smem_desc(xsf_base, 0, 128, 0)
                            # 16 scale-blocks = 4 groups of 4 (64 TMEM cols)
                            for q in cutlass.range_constexpr(4):
                                P.tc_burst(
                                    lead,
                                    0,
                                    0,
                                    0,
                                    0,
                                    0,
                                    0,
                                    0,
                                    0,
                                    tm + T_SFB_X + xb * self.x_stride + 16 * q,
                                    d0 + Uint64(32 * q),
                                    cps=X_CPS,
                                    commit=False,
                                )
                            P.tc_commit(lead, misc + B_SFX_READY + 8 * xb)
                            cute.arch.sync_warp()


                    if k >= LOOKAHEAD:
                        i = k - LOOKAHEAD
                        hb = i % H_BUFS
                        P.mbarrier_wait_parity(misc + B_HREADY + 8 * hb, (i // H_BUFS) & 1)
                        P.tc_fence_after()
                        hd = P.smem_desc(base + self.off_h + H_BUF * hb + 256, 0, 128, 0)
                        P.tc_burst(
                            lead,
                            0,
                            0,
                            0,
                            0,
                            0,
                            0,
                            0,
                            misc + B_SFH_READY + 8 * hb,
                            tm + T_SFB_H + 4 * hb,
                            hd,
                            cps=H_CPS,
                            commit=True,
                        )
                        cute.arch.sync_warp()
        else:
            @cute.jit
            def activation_sf_warp(self, base, misc, tm, nunits):
                lead = P.elect_leader()
                for k in cutlass.range(nunits + LOOKAHEAD, unroll=1):
                    if k == 0:
                        blk = k // self.q_acc
                        ql = k % self.q_acc
                        xb = Int32(0) if cutlass.const_expr(self.early_fc1) else blk & 1
                        if (k == 0) | ((ql == 0) & (not self.early_fc1)):
                            # With two TMEM slots, XFREE -> XREADY already
                            # orders the next scale copy after the last MMA read.
                            if cutlass.const_expr(not self.early_fc1):
                                if blk >= 1:
                                    P.mbarrier_wait_parity(misc + B_SFX_FREE, (blk - 1) & 1)
                                    P.tc_fence_after()
                            if cutlass.const_expr(self.early_fc1):
                                P.mbarrier_wait_parity(base + self.off_xst_bar, 0)
                            else:
                                P.mbarrier_wait_parity(misc + B_XREADY + 8 * xb, (blk >> 1) & 1)
                            P.tc_fence_after()
                            xsf_base = base + OFF_X + xb * X_SLOT_STRIDE + X_BYTES
                            d0 = P.smem_desc(xsf_base, 0, 128, 0)
                            # 16 scale-blocks = 4 groups of 4 (64 TMEM cols)
                            for q in cutlass.range_constexpr(4):
                                P.tc_burst(
                                    lead,
                                    0,
                                    0,
                                    0,
                                    0,
                                    0,
                                    0,
                                    0,
                                    0,
                                    tm + T_SFB_X + xb * self.x_stride + 16 * q,
                                    d0 + Uint64(32 * q),
                                    cps=X_CPS,
                                    commit=False,
                                )
                            P.tc_commit(lead, misc + B_SFX_READY + 8 * xb)
                            cute.arch.sync_warp()


                    if k >= LOOKAHEAD:
                        i = k - LOOKAHEAD
                        hb = i % H_BUFS
                        P.mbarrier_wait_parity(misc + B_HREADY + 8 * hb, (i // H_BUFS) & 1)
                        P.tc_fence_after()
                        hd = P.smem_desc(base + OFF_H + H_BUF * hb + 256, 0, 128, 0)
                        P.tc_burst(
                            lead,
                            0,
                            0,
                            0,
                            0,
                            0,
                            0,
                            0,
                            misc + B_SFH_READY + 8 * hb,
                            tm + T_SFB_H + 4 * hb,
                            hd,
                            cps=H_CPS,
                            commit=True,
                        )
                        cute.arch.sync_warp()

    if agentx.TP16_C1:
        @cute.jit
        def sf_warp(self, base, misc, tm, nunits):
            lead = P.elect_leader()
            s_ring = base + OFF_RING
            it = Int32(0)

            for k in cutlass.range(nunits + LOOKAHEAD, unroll=1):
                if k < nunits:
                    blk = k // self.q_acc
                    ql = k % self.q_acc
                    xb = Int32(0) if cutlass.const_expr(self.early_fc1) else blk & 1
                    if (k == 0) | ((ql == 0) & (not self.early_fc1)):
                        # With two TMEM slots, XFREE -> XREADY already
                        # orders the next scale copy after the last MMA read.
                        if cutlass.const_expr(not self.early_fc1):
                            if blk >= 1:
                                P.mbarrier_wait_parity(misc + B_SFX_FREE, (blk - 1) & 1)
                                P.tc_fence_after()
                        if cutlass.const_expr(self.early_fc1):
                            P.mbarrier_wait_parity(base + self.off_xst_bar, 0)
                        else:
                            P.mbarrier_wait_parity(misc + B_XREADY + 8 * xb, (blk >> 1) & 1)
                        P.tc_fence_after()
                        xsf_base = base + OFF_X + xb * X_SLOT_STRIDE + X_BYTES
                        d0 = P.smem_desc(xsf_base, 0, 128, 0)
                        # 16 scale-blocks = 4 groups of 4 (64 TMEM cols)
                        for q in cutlass.range_constexpr(4):
                            P.tc_burst(
                                lead,
                                0,
                                0,
                                0,
                                0,
                                0,
                                0,
                                0,
                                0,
                                tm + T_SFB_X + xb * self.x_stride + 16 * q,
                                d0 + Uint64(32 * q),
                                cps=X_CPS,
                                commit=False,
                            )
                        P.tc_commit(lead, misc + B_SFX_READY + 8 * xb)
                        cute.arch.sync_warp()

                    for c in cutlass.range_constexpr(FC1_CHUNKS):
                        s = it % RING
                        P.mbarrier_wait_parity(misc + B_FULL + 8 * s, (it // RING) & 1)
                        P.tc_fence_after()
                        sd = P.smem_desc(s_ring + s * BIG + 32768, 0, 128, 0)
                        P.tc_burst(
                            lead,
                            0,
                            0,
                            0,
                            0,
                            0,
                            0,
                            0,
                            misc + B_SFA_FULL + 8 * s,
                            tm + T_SFA + 32 * s,
                            sd,
                            cps=FC1_CPS,
                            commit=True,
                        )
                        cute.arch.sync_warp()
                        it = it + 1

                if (k >= LOOKAHEAD) & (k - LOOKAHEAD < nunits):
                    i = k - LOOKAHEAD
                    hb = i % H_BUFS
                    P.mbarrier_wait_parity(misc + B_HREADY + 8 * hb, (i // H_BUFS) & 1)
                    P.tc_fence_after()
                    hd = P.smem_desc(base + self.off_h + H_BUF * hb + 256, 0, 128, 0)
                    P.tc_burst(
                        lead,
                        0,
                        0,
                        0,
                        0,
                        0,
                        0,
                        0,
                        misc + B_SFH_READY + 8 * hb,
                        tm + T_SFB_H + 4 * hb,
                        hd,
                        cps=H_CPS,
                        commit=True,
                    )
                    cute.arch.sync_warp()

                    s = it % RING
                    P.mbarrier_wait_parity(misc + B_FULL + 8 * s, (it // RING) & 1)
                    P.tc_fence_after()
                    sd = P.smem_desc(s_ring + s * BIG + 16384, 0, 128, 0)
                    P.tc_burst(
                        lead,
                        0,
                        0,
                        0,
                        0,
                        0,
                        0,
                        0,
                        misc + B_SFA_FULL + 8 * s,
                        tm + T_SFA + 32 * s,
                        sd,
                        cps=FC2_CPS,
                        commit=True,
                    )
                    cute.arch.sync_warp()
                    it = it + 1
    elif not agentx.C1:
        # ------------------------------------------------------------ warp 6: scale factors
        @cute.jit
        def sf_warp(self, base, misc, tm, nunits):
            lead = P.elect_leader()
            s_ring = base + OFF_RING
            it = Int32(0)

            for k in cutlass.range(nunits + LOOKAHEAD, unroll=1):
                if k < nunits:
                    blk = k // self.q_acc
                    ql = k % self.q_acc
                    xb = blk & 1
                    if ql == 0:
                        if blk >= 1:
                            P.mbarrier_wait_parity(misc + B_SFX_FREE, (blk - 1) & 1)
                            P.tc_fence_after()
                        P.mbarrier_wait_parity(misc + B_XREADY + 8 * xb, (blk >> 1) & 1)
                        P.tc_fence_after()
                        xsf_base = base + OFF_X + xb * X_SLOT_STRIDE + X_BYTES
                        d0 = P.smem_desc(xsf_base, 0, 128, 0)
                        # 16 scale-blocks = 4 groups of 4 (64 TMEM cols)
                        for q in cutlass.range_constexpr(4):
                            P.tc_burst(
                                lead,
                                0,
                                0,
                                0,
                                0,
                                0,
                                0,
                                0,
                                0,
                                tm + T_SFB_X + 16 * q,
                                d0 + Uint64(32 * q),
                                cps=X_CPS,
                                commit=False,
                            )
                        P.tc_commit(lead, misc + B_SFX_READY + 8 * xb)
                        cute.arch.sync_warp()

                    for c in cutlass.range_constexpr(FC1_CHUNKS):
                        s = it % RING
                        P.mbarrier_wait_parity(misc + B_FULL + 8 * s, (it // RING) & 1)
                        P.tc_fence_after()
                        sd = P.smem_desc(s_ring + s * BIG + 32768, 0, 128, 0)
                        P.tc_burst(
                            lead,
                            0,
                            0,
                            0,
                            0,
                            0,
                            0,
                            0,
                            misc + B_SFA_FULL + 8 * s,
                            tm + T_SFA + 32 * s,
                            sd,
                            cps=FC1_CPS,
                            commit=True,
                        )
                        cute.arch.sync_warp()
                        it = it + 1

                if (k >= LOOKAHEAD) & (k - LOOKAHEAD < nunits):
                    i = k - LOOKAHEAD
                    hb = i % H_BUFS
                    P.mbarrier_wait_parity(misc + B_HREADY + 8 * hb, (i // H_BUFS) & 1)
                    P.tc_fence_after()
                    hd = P.smem_desc(base + OFF_H + H_BUF * hb + 256, 0, 128, 0)
                    P.tc_burst(
                        lead,
                        0,
                        0,
                        0,
                        0,
                        0,
                        0,
                        0,
                        misc + B_SFH_READY + 8 * hb,
                        tm + T_SFB_H + 4 * hb,
                        hd,
                        cps=H_CPS,
                        commit=True,
                    )
                    cute.arch.sync_warp()

                    s = it % RING
                    P.mbarrier_wait_parity(misc + B_FULL + 8 * s, (it // RING) & 1)
                    P.tc_fence_after()
                    sd = P.smem_desc(s_ring + s * BIG + 16384, 0, 128, 0)
                    P.tc_burst(
                        lead,
                        0,
                        0,
                        0,
                        0,
                        0,
                        0,
                        0,
                        misc + B_SFA_FULL + 8 * s,
                        tm + T_SFA + 32 * s,
                        sd,
                        cps=FC2_CPS,
                        commit=True,
                    )
                    cute.arch.sync_warp()
                    it = it + 1
    else:
        @cute.jit
        def sf_warp(self, base, misc, tm, nunits):
            lead = P.elect_leader()
            s_ring = base + OFF_RING
            it = Int32(0)

            for k in cutlass.range(nunits + LOOKAHEAD, unroll=1):
                if k < nunits:
                    blk = k // self.q_acc
                    ql = k % self.q_acc
                    xb = Int32(0) if cutlass.const_expr(self.early_fc1) else blk & 1
                    if (k == 0) | ((ql == 0) & (not self.early_fc1)):
                        # With two TMEM slots, XFREE -> XREADY already
                        # orders the next scale copy after the last MMA read.
                        if cutlass.const_expr(not self.early_fc1):
                            if blk >= 1:
                                P.mbarrier_wait_parity(misc + B_SFX_FREE, (blk - 1) & 1)
                                P.tc_fence_after()
                        if cutlass.const_expr(self.early_fc1):
                            P.mbarrier_wait_parity(base + self.off_xst_bar, 0)
                        else:
                            P.mbarrier_wait_parity(misc + B_XREADY + 8 * xb, (blk >> 1) & 1)
                        P.tc_fence_after()
                        xsf_base = base + OFF_X + xb * X_SLOT_STRIDE + X_BYTES
                        d0 = P.smem_desc(xsf_base, 0, 128, 0)
                        # 16 scale-blocks = 4 groups of 4 (64 TMEM cols)
                        for q in cutlass.range_constexpr(4):
                            P.tc_burst(
                                lead,
                                0,
                                0,
                                0,
                                0,
                                0,
                                0,
                                0,
                                0,
                                tm + T_SFB_X + xb * self.x_stride + 16 * q,
                                d0 + Uint64(32 * q),
                                cps=X_CPS,
                                commit=False,
                            )
                        P.tc_commit(lead, misc + B_SFX_READY + 8 * xb)
                        cute.arch.sync_warp()

                    for c in cutlass.range_constexpr(FC1_CHUNKS):
                        s = it % RING
                        P.mbarrier_wait_parity(misc + B_FULL + 8 * s, (it // RING) & 1)
                        P.tc_fence_after()
                        sd = P.smem_desc(s_ring + s * BIG + 32768, 0, 128, 0)
                        P.tc_burst(
                            lead,
                            0,
                            0,
                            0,
                            0,
                            0,
                            0,
                            0,
                            misc + B_SFA_FULL + 8 * s,
                            tm + T_SFA + 32 * s,
                            sd,
                            cps=FC1_CPS,
                            commit=True,
                        )
                        cute.arch.sync_warp()
                        it = it + 1

                if (k >= LOOKAHEAD) & (k - LOOKAHEAD < nunits):
                    i = k - LOOKAHEAD
                    hb = i % H_BUFS
                    P.mbarrier_wait_parity(misc + B_HREADY + 8 * hb, (i // H_BUFS) & 1)
                    P.tc_fence_after()
                    hd = P.smem_desc(base + OFF_H + H_BUF * hb + 256, 0, 128, 0)
                    P.tc_burst(
                        lead,
                        0,
                        0,
                        0,
                        0,
                        0,
                        0,
                        0,
                        misc + B_SFH_READY + 8 * hb,
                        tm + T_SFB_H + 4 * hb,
                        hd,
                        cps=H_CPS,
                        commit=True,
                    )
                    cute.arch.sync_warp()

                    s = it % RING
                    P.mbarrier_wait_parity(misc + B_FULL + 8 * s, (it // RING) & 1)
                    P.tc_fence_after()
                    sd = P.smem_desc(s_ring + s * BIG + 16384, 0, 128, 0)
                    P.tc_burst(
                        lead,
                        0,
                        0,
                        0,
                        0,
                        0,
                        0,
                        0,
                        misc + B_SFA_FULL + 8 * s,
                        tm + T_SFA + 32 * s,
                        sd,
                        cps=FC2_CPS,
                        commit=True,
                    )
                    cute.arch.sync_warp()
                    it = it + 1

    if agentx.TP16_C1:
        # ------------------------------------------------------------ warp 7: DSMEM release
        @cute.jit
        def release_warp(self, base, misc, crank, cl, nclusters, nblocks, lane):
            nex = Int32(0)
            for blk in cutlass.range(nblocks, unroll=1):
                ti = (cl + blk * nclusters) // self.q_groups
                t4 = P.ld_shared_s32(base + self.off_tile_tok + (ti * 8 + 4) * 4)
                per_q = Int32(1)
                if t4 >= 0:
                    per_q = Int32(2)
                nex = nex + per_q * self.q_acc
            if nex > RECV_BUFS:
                for e in cutlass.range(nex - RECV_BUFS, unroll=1):
                    p = e % RECV_BUFS
                    P.mbarrier_wait_parity(misc + B_CONSUMED + 8 * p, (e // RECV_BUFS) & 1)
                    if (lane < CLUSTER) & (lane != crank):
                        P.mbarrier_arrive_remote(
                            P.mapa_shared_cluster(misc + B_PFREE + 8 * p, lane)
                        )
            cute.arch.sync_warp()
    else:
        # ------------------------------------------------------------ warp 7: DSMEM release
        @cute.jit
        def release_warp(self, base, misc, crank, cl, nclusters, nblocks, lane):
            nex = Int32(0)
            for blk in cutlass.range(nblocks, unroll=1):
                ti = (cl + blk * nclusters) // self.q_groups
                t4 = P.ld_shared_s32(base + OFF_TILE_TOK + (ti * 8 + 4) * 4)
                per_q = Int32(1)
                if t4 >= 0:
                    per_q = Int32(2)
                nex = nex + per_q * self.q_acc
            if nex > RECV_BUFS:
                for e in cutlass.range(nex - RECV_BUFS, unroll=1):
                    p = e % RECV_BUFS
                    P.mbarrier_wait_parity(misc + B_CONSUMED + 8 * p, (e // RECV_BUFS) & 1)
                    if (lane < CLUSTER) & (lane != crank):
                        P.mbarrier_arrive_remote(
                            P.mapa_shared_cluster(misc + B_PFREE + 8 * p, lane)
                        )
            cute.arch.sync_warp()

    if agentx.TP16_C1:
        # ------------------------------------------------------------ warp 8: L2 X gather
        @cute.jit
        def x_gather_warp(
            self, x_fp4, x_sf, base, misc, crank, cl, nclusters, nblocks, lane
        ):
            n = lane & 7
            g4 = lane >> 3
            zero4 = (Uint32(0), Uint32(0), Uint32(0), Uint32(0))
            if cutlass.const_expr(self.fuse_quant):
                if nblocks > 0:
                    P.mbarrier_wait_parity(base + self.off_xst_bar, 0)

            for blk in cutlass.range(nblocks, unroll=1):
                xb = blk & 1
                if blk >= 2:
                    P.mbarrier_wait_parity(misc + B_XFREE + 8 * xb, ((blk >> 1) - 1) & 1)
                ti = (cl + blk * nclusters) // self.q_groups
                tok = P.ld_shared_s32(base + self.off_tile_tok + (ti * 8 + n) * 4)
                x_dst = base + OFF_X + xb * X_SLOT_STRIDE
                xsf_dst = x_dst + X_BYTES

                if cutlass.const_expr(self.fuse_quant):
                    if cutlass.const_expr(self.early_fc1):
                        # Empty rows never participate downstream. Give them token
                        # zero's X and scales to avoid a warp-divergent zero-fill.
                        if tok < 0:
                            tok = Int32(0)
                        srow = base + self.off_xst + tok * (K_CTA // 2)
                        ssf = base + self.off_xst_sf + tok * (K_CTA // 16)
                        for j in cutlass.range_constexpr(8):
                            k2 = g4 + 4 * j
                            P.st_shared_v4(x_dst + k2 * 128 + n * 16, P.ld_shared_v4_u32(srow + (k2 ^ tok) * 16))
                        for j in cutlass.range_constexpr(4):
                            k4 = g4 + 4 * j
                            P.st_shared_u32(xsf_dst + k4 * 128 + n * 16, P.ld_shared_u32(ssf + k4 * 4))
                    else:
                        if tok >= 0:
                            srow = base + self.off_xst + tok * (K_CTA // 2)
                            ssf = base + self.off_xst_sf + tok * (K_CTA // 16)
                            for j in cutlass.range_constexpr(8):
                                k2 = g4 + 4 * j
                                P.st_shared_v4(x_dst + k2 * 128 + n * 16, P.ld_shared_v4_u32(srow + k2 * 16))
                            for j in cutlass.range_constexpr(4):
                                k4 = g4 + 4 * j
                                P.st_shared_u32(xsf_dst + k4 * 128 + n * 16, P.ld_shared_u32(ssf + k4 * 4))
                        else:
                            for j in cutlass.range_constexpr(8):
                                k2 = g4 + 4 * j
                                P.st_shared_v4(x_dst + k2 * 128 + n * 16, zero4)
                            for j in cutlass.range_constexpr(4):
                                k4 = g4 + 4 * j
                                P.st_shared_u32(xsf_dst + k4 * 128 + n * 16, Uint32(0))
                else:
                    if tok >= 0:
                        fp4_row = x_fp4 + Int64(tok) * FC1_BYTES + Int64(crank) * (K_CTA // 2)
                        sf_row = x_sf + Int64(tok) * FC1_SF + Int64(crank) * (K_CTA // 16)
                        # 32 K-cores = 8 iterations x 4 lanes
                        for j in cutlass.range_constexpr(8):
                            k2 = g4 + 4 * j
                            v4 = P.ld_cg_v4_u32(fp4_row + Int64(k2) * 16)
                            P.st_shared_v4(x_dst + k2 * 128 + n * 16, v4)
                        # 16 scale-blocks = 4 iterations x 4 lanes
                        for j in cutlass.range_constexpr(4):
                            k4 = g4 + 4 * j
                            w = Uint32(P.ld_cg_s32(sf_row + Int64(k4) * 4))
                            P.st_shared_u32(xsf_dst + k4 * 128 + n * 16, w)
                    else:
                        for j in cutlass.range_constexpr(8):
                            k2 = g4 + 4 * j
                            P.st_shared_v4(x_dst + k2 * 128 + n * 16, zero4)
                        for j in cutlass.range_constexpr(4):
                            k4 = g4 + 4 * j
                            P.st_shared_u32(xsf_dst + k4 * 128 + n * 16, Uint32(0))

                P.fence_proxy_async_shared_cta()
                cute.arch.sync_warp()
                if lane == 0:
                    P.mbarrier_arrive(misc + B_XREADY + 8 * xb)
                if cutlass.const_expr(self.trace_addr != 0):
                    if (blk == 0) & (lane == 0):
                        self.tr(14)
    elif not agentx.C1:
        # ------------------------------------------------------------ warp 8: L2 X gather
        @cute.jit
        def x_gather_warp(
            self, x_fp4, x_sf, base, misc, crank, cl, nclusters, nblocks, lane
        ):
            n = lane & 7
            g4 = lane >> 3
            zero4 = (Uint32(0), Uint32(0), Uint32(0), Uint32(0))
            if cutlass.const_expr(self.fuse_quant):
                if nblocks > 0:
                    P.mbarrier_wait_parity(base + self.off_xst_bar, 0)

            for blk in cutlass.range(nblocks, unroll=1):
                xb = blk & 1
                if blk >= 2:
                    P.mbarrier_wait_parity(misc + B_XFREE + 8 * xb, ((blk >> 1) - 1) & 1)
                ti = (cl + blk * nclusters) // self.q_groups
                tok = P.ld_shared_s32(base + OFF_TILE_TOK + (ti * 8 + n) * 4)
                x_dst = base + OFF_X + xb * X_SLOT_STRIDE
                xsf_dst = x_dst + X_BYTES

                if cutlass.const_expr(self.fuse_quant):
                    if tok >= 0:
                        srow = base + self.off_xst + tok * (K_CTA // 2)
                        ssf = base + self.off_xst_sf + tok * (K_CTA // 16)
                        for j in cutlass.range_constexpr(8):
                            k2 = g4 + 4 * j
                            P.st_shared_v4(x_dst + k2 * 128 + n * 16, P.ld_shared_v4_u32(srow + k2 * 16))
                        for j in cutlass.range_constexpr(4):
                            k4 = g4 + 4 * j
                            P.st_shared_u32(xsf_dst + k4 * 128 + n * 16, P.ld_shared_u32(ssf + k4 * 4))
                    else:
                        for j in cutlass.range_constexpr(8):
                            k2 = g4 + 4 * j
                            P.st_shared_v4(x_dst + k2 * 128 + n * 16, zero4)
                        for j in cutlass.range_constexpr(4):
                            k4 = g4 + 4 * j
                            P.st_shared_u32(xsf_dst + k4 * 128 + n * 16, Uint32(0))
                else:
                    # Empty slots never contribute to an output. Reuse token
                    # zero's input and scales in those independent MMA columns
                    # so the gather warp can issue one uniform vector load path.
                    if cutlass.const_expr(self.batch):
                        if tok < 0:
                            tok = Int32(0)
                    if tok >= 0:
                        fp4_row = x_fp4 + Int64(tok) * FC1_BYTES + Int64(crank) * (K_CTA // 2)
                        sf_row = x_sf + Int64(tok) * FC1_SF + Int64(crank) * (K_CTA // 16)
                        # 32 K-cores = 8 iterations x 4 lanes
                        for j in cutlass.range_constexpr(8):
                            k2 = g4 + 4 * j
                            v4 = P.ld_cg_v4_u32(fp4_row + Int64(k2) * 16)
                            P.st_shared_v4(x_dst + k2 * 128 + n * 16, v4)
                        # 16 scale-blocks = 4 iterations x 4 lanes
                        for j in cutlass.range_constexpr(4):
                            k4 = g4 + 4 * j
                            w = Uint32(P.ld_cg_s32(sf_row + Int64(k4) * 4))
                            P.st_shared_u32(xsf_dst + k4 * 128 + n * 16, w)
                    else:
                        for j in cutlass.range_constexpr(8):
                            k2 = g4 + 4 * j
                            P.st_shared_v4(x_dst + k2 * 128 + n * 16, zero4)
                        for j in cutlass.range_constexpr(4):
                            k4 = g4 + 4 * j
                            P.st_shared_u32(xsf_dst + k4 * 128 + n * 16, Uint32(0))

                P.fence_proxy_async_shared_cta()
                cute.arch.sync_warp()
                if lane == 0:
                    P.mbarrier_arrive(misc + B_XREADY + 8 * xb)
                if cutlass.const_expr(self.trace_addr != 0):
                    if (blk == 0) & (lane == 0):
                        self.tr(14)
    else:
        # ------------------------------------------------------------ warp 8: L2 X gather
        @cute.jit
        def x_gather_warp(
            self, x_fp4, x_sf, base, misc, crank, cl, nclusters, nblocks, lane
        ):
            n = lane & 7
            g4 = lane >> 3
            zero4 = (Uint32(0), Uint32(0), Uint32(0), Uint32(0))
            if cutlass.const_expr(self.fuse_quant):
                if nblocks > 0:
                    P.mbarrier_wait_parity(base + self.off_xst_bar, 0)

            for blk in cutlass.range(nblocks, unroll=1):
                xb = blk & 1
                if blk >= 2:
                    P.mbarrier_wait_parity(misc + B_XFREE + 8 * xb, ((blk >> 1) - 1) & 1)
                ti = (cl + blk * nclusters) // self.q_groups
                tok = P.ld_shared_s32(base + OFF_TILE_TOK + (ti * 8 + n) * 4)
                x_dst = base + OFF_X + xb * X_SLOT_STRIDE
                xsf_dst = x_dst + X_BYTES

                if cutlass.const_expr(self.fuse_quant):
                    if cutlass.const_expr(self.early_fc1):
                        # Empty rows never participate downstream. Give them token
                        # zero's X and scales to avoid a warp-divergent zero-fill.
                        if tok < 0:
                            tok = Int32(0)
                        srow = base + self.off_xst + tok * (K_CTA // 2)
                        ssf = base + self.off_xst_sf + tok * (K_CTA // 16)
                        for j in cutlass.range_constexpr(8):
                            k2 = g4 + 4 * j
                            P.st_shared_v4(x_dst + k2 * 128 + n * 16, P.ld_shared_v4_u32(srow + (k2 ^ tok) * 16))
                        for j in cutlass.range_constexpr(4):
                            k4 = g4 + 4 * j
                            P.st_shared_u32(xsf_dst + k4 * 128 + n * 16, P.ld_shared_u32(ssf + k4 * 4))
                    else:
                        if tok >= 0:
                            srow = base + self.off_xst + tok * (K_CTA // 2)
                            ssf = base + self.off_xst_sf + tok * (K_CTA // 16)
                            for j in cutlass.range_constexpr(8):
                                k2 = g4 + 4 * j
                                P.st_shared_v4(x_dst + k2 * 128 + n * 16, P.ld_shared_v4_u32(srow + k2 * 16))
                            for j in cutlass.range_constexpr(4):
                                k4 = g4 + 4 * j
                                P.st_shared_u32(xsf_dst + k4 * 128 + n * 16, P.ld_shared_u32(ssf + k4 * 4))
                        else:
                            for j in cutlass.range_constexpr(8):
                                k2 = g4 + 4 * j
                                P.st_shared_v4(x_dst + k2 * 128 + n * 16, zero4)
                            for j in cutlass.range_constexpr(4):
                                k4 = g4 + 4 * j
                                P.st_shared_u32(xsf_dst + k4 * 128 + n * 16, Uint32(0))
                else:
                    if tok >= 0:
                        fp4_row = x_fp4 + Int64(tok) * FC1_BYTES + Int64(crank) * (K_CTA // 2)
                        sf_row = x_sf + Int64(tok) * FC1_SF + Int64(crank) * (K_CTA // 16)
                        # 32 K-cores = 8 iterations x 4 lanes
                        for j in cutlass.range_constexpr(8):
                            k2 = g4 + 4 * j
                            v4 = P.ld_cg_v4_u32(fp4_row + Int64(k2) * 16)
                            P.st_shared_v4(x_dst + k2 * 128 + n * 16, v4)
                        # 16 scale-blocks = 4 iterations x 4 lanes
                        for j in cutlass.range_constexpr(4):
                            k4 = g4 + 4 * j
                            w = Uint32(P.ld_cg_s32(sf_row + Int64(k4) * 4))
                            P.st_shared_u32(xsf_dst + k4 * 128 + n * 16, w)
                    else:
                        for j in cutlass.range_constexpr(8):
                            k2 = g4 + 4 * j
                            P.st_shared_v4(x_dst + k2 * 128 + n * 16, zero4)
                        for j in cutlass.range_constexpr(4):
                            k4 = g4 + 4 * j
                            P.st_shared_u32(xsf_dst + k4 * 128 + n * 16, Uint32(0))

                P.fence_proxy_async_shared_cta()
                cute.arch.sync_warp()
                if lane == 0:
                    P.mbarrier_arrive(misc + B_XREADY + 8 * xb)
                if cutlass.const_expr(self.trace_addr != 0):
                    if (blk == 0) & (lane == 0):
                        self.tr(14)

    if agentx.TP16_C1:
        @cute.jit
        def exchange_h(
            self,
            values,
            recv,
            misc,
            crank,
            row,
            e,
            nex,
            g1,
            gs2,
            r0,
            hbuf,
            qd,
            lane,
            width: cutlass.Constexpr[int],
        ):
            # Keep ring stride and lifetime fixed. Within each slot, pack one or
            # two or four floats per thread contiguously, in ascending source-CTA order.
            if cutlass.const_expr(self.fixed_recv):
                # Every unit owns its barriers until kernel exit.
                lbar = misc + B_PRECV + 8 * e
                use = Int32(0)
                slot = recv + (e >> 1) * 9216 + (e & 1) * 6144
            else:
                p = e % RECV_BUFS
                use = e // RECV_BUFS
                if use >= 1:
                    P.mbarrier_wait_parity(
                        misc + B_PFREE + 8 * p, (use - 1) & 1, ".acquire.cluster"
                    )
                lbar = misc + B_PRECV + 8 * p
                slot = recv + p * 3 * 128 * 16
            if cutlass.const_expr(self.early_fc1):
                # Send unconditionally to all three other CTAs in the cluster. Each
                # recipient's slots are in increasing order of the source rank,
                # skipping its own rank. Local values remain in registers.
                for mask in cutlass.range_constexpr(1, CLUSTER):
                    pr = crank ^ mask
                    slot_id = crank - Int32(crank > pr)
                    addr = slot + (slot_id * 128 + row) * (4 * width)
                    remote = P.mapa_shared_cluster(addr, pr)
                    bar = P.mapa_shared_cluster(lbar, pr)
                    if cutlass.const_expr(width == 1):
                        P.st_async_f32(remote, bar, values[0])
                    elif cutlass.const_expr(width == 2):
                        P.st_async_v2_f32(remote, bar, values[0], values[1])
                    else:
                        P.st_async_v4_f32(remote, bar, values[0], values[1], values[2], values[3])
                P.mbarrier_wait_parity(lbar, use & 1, ".acquire.cluster")
                remote_values = []
                for r in cutlass.range_constexpr(CLUSTER - 1):
                    addr = slot + (r * 128 + row) * (4 * width)
                    if cutlass.const_expr(width == 1):
                        v = (P.ld_shared_f32(addr),)
                    elif cutlass.const_expr(width == 2):
                        v = P.ld_shared_v2_f32(addr)
                    else:
                        v = P.ld_shared_v4_f32(addr)
                    remote_values.append(v)
                # Insert our partial in its original place. The FP32
                # accumulation order remains rank 0, 1, 2, 3 on all four CTAs.
                acc = [Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)]
                for n in cutlass.range_constexpr(width):
                    v = values[n]
                    for src in cutlass.range_constexpr(CLUSTER - 1):
                        peer = remote_values[src][n]
                        cur = peer
                        if crank <= src:
                            cur = v
                            v = peer
                        acc[n] = P.add_f32(acc[n], cur)
                    acc[n] = P.add_f32(acc[n], v)
            else:
                for pr in cutlass.range_constexpr(CLUSTER):
                    if crank != pr:
                        sslot = crank
                        if crank > pr:
                            sslot = crank - 1
                        if cutlass.const_expr(self.early_fc1):
                            laddr = slot + (sslot * 128 + row) * (width * 4)
                        else:
                            laddr = recv + ((p * 3 + sslot) * 128 + row) * 16
                        remote = P.mapa_shared_cluster(laddr, pr)
                        remote_bar = P.mapa_shared_cluster(lbar, pr)
                        if cutlass.const_expr(width == 1):
                            P.st_async_f32(remote, remote_bar, values[0])
                        elif cutlass.const_expr(width == 2):
                            P.st_async_v2_f32(remote, remote_bar, values[0], values[1])
                        else:
                            P.st_async_v4_f32(
                                remote, remote_bar, values[0], values[1], values[2], values[3]
                            )
                P.mbarrier_wait_parity(lbar, use & 1, ".acquire.cluster")
                acc = [Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)]
                for src in cutlass.range_constexpr(CLUSTER):
                    p0, p1, p2, p3 = values
                    if crank != src:
                        rslot = Int32(src)
                        if src > crank:
                            rslot = Int32(src - 1)
                        if cutlass.const_expr(self.early_fc1):
                            addr = slot + (rslot * 128 + row) * (width * 4)
                        else:
                            addr = recv + ((p * 3 + rslot) * 128 + row) * 16
                        if cutlass.const_expr(width == 1):
                            p0 = P.ld_shared_f32(addr)
                        elif cutlass.const_expr(width == 2):
                            p0, p1 = P.ld_shared_v2_f32(addr)
                        else:
                            p0, p1, p2, p3 = P.ld_shared_v4_f32(addr)
                    acc[0] = P.add_f32(acc[0], p0)
                    if cutlass.const_expr(width >= 2):
                        acc[1] = P.add_f32(acc[1], p1)
                    if cutlass.const_expr(width == REQ_ROWS):
                        acc[2] = P.add_f32(acc[2], p2)
                        acc[3] = P.add_f32(acc[3], p3)
            cute.arch.sync_warp()
            if cutlass.const_expr(not self.early_fc1):
                cute.arch.barrier(barrier_id=3 + qd, number_of_threads=32)
            if cutlass.const_expr(not self.fixed_recv):
                if (lane == 0) & (e + RECV_BUFS < nex):
                    P.mbarrier_arrive(misc + B_CONSUMED + 8 * p)
            self.routed_h(acc, g1, gs2, r0, hbuf, qd, lane, width)
    elif not agentx.C1:
        @cute.jit
        def exchange_h(
            self,
            values,
            recv,
            misc,
            crank,
            row,
            e,
            nex,
            g1,
            gs2,
            r0,
            hbuf,
            qd,
            lane,
            width: cutlass.Constexpr[int],
        ):
            # Keep ring stride and lifetime fixed. Within each slot, pack one or
            # four floats per thread contiguously, in ascending source-CTA order.
            p = e % RECV_BUFS
            use = e // RECV_BUFS
            if use >= 1:
                P.mbarrier_wait_parity(
                    misc + B_PFREE + 8 * p, (use - 1) & 1, ".acquire.cluster"
                )
            lbar = misc + B_PRECV + 8 * p
            slot = recv + p * 3 * 128 * 16
            for pr in cutlass.range_constexpr(CLUSTER):
                if crank != pr:
                    sslot = crank
                    if crank > pr:
                        sslot = crank - 1
                    if cutlass.const_expr(self.early_fc1):
                        laddr = slot + (sslot * 128 + row) * (width * 4)
                    else:
                        laddr = recv + ((p * 3 + sslot) * 128 + row) * 16
                    remote = P.mapa_shared_cluster(laddr, pr)
                    remote_bar = P.mapa_shared_cluster(lbar, pr)
                    if cutlass.const_expr(width == 1):
                        P.st_async_f32(remote, remote_bar, values[0])
                    else:
                        P.st_async_v4_f32(
                            remote, remote_bar, values[0], values[1], values[2], values[3]
                        )
            P.mbarrier_wait_parity(lbar, use & 1, ".acquire.cluster")
            acc = [Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)]
            for src in cutlass.range_constexpr(CLUSTER):
                p0, p1, p2, p3 = values
                if crank != src:
                    rslot = Int32(src)
                    if src > crank:
                        rslot = Int32(src - 1)
                    if cutlass.const_expr(self.early_fc1):
                        addr = slot + (rslot * 128 + row) * (width * 4)
                    else:
                        addr = recv + ((p * 3 + rslot) * 128 + row) * 16
                    if cutlass.const_expr(width == 1):
                        p0 = P.ld_shared_f32(addr)
                    else:
                        p0, p1, p2, p3 = P.ld_shared_v4_f32(addr)
                acc[0] = P.add_f32(acc[0], p0)
                if cutlass.const_expr(width == REQ_ROWS):
                    acc[1] = P.add_f32(acc[1], p1)
                    acc[2] = P.add_f32(acc[2], p2)
                    acc[3] = P.add_f32(acc[3], p3)
            cute.arch.sync_warp()
            if cutlass.const_expr(not self.early_fc1):
                cute.arch.barrier(barrier_id=3 + qd, number_of_threads=32)
            if (lane == 0) & (e + RECV_BUFS < nex):
                P.mbarrier_arrive(misc + B_CONSUMED + 8 * p)
            self.routed_h(acc, g1, gs2, r0, hbuf, qd, lane, width)
    else:
        @cute.jit
        def exchange_h(
            self,
            values,
            recv,
            misc,
            crank,
            row,
            e,
            nex,
            g1,
            gs2,
            r0,
            hbuf,
            qd,
            lane,
            width: cutlass.Constexpr[int],
        ):
            # Keep ring stride and lifetime fixed. Within each slot, pack one or
            # two or four floats per thread contiguously, in ascending source-CTA order.
            p = e % RECV_BUFS
            use = e // RECV_BUFS
            if use >= 1:
                P.mbarrier_wait_parity(
                    misc + B_PFREE + 8 * p, (use - 1) & 1, ".acquire.cluster"
                )
            lbar = misc + B_PRECV + 8 * p
            slot = recv + p * 3 * 128 * 16
            if cutlass.const_expr(self.early_fc1):
                # Send unconditionally to all three other CTAs in the cluster. Each
                # recipient's slots are in increasing order of the source rank,
                # skipping its own rank. Local values remain in registers.
                for mask in cutlass.range_constexpr(1, CLUSTER):
                    pr = crank ^ mask
                    slot_id = crank - Int32(crank > pr)
                    addr = slot + (slot_id * 128 + row) * (4 * width)
                    remote = P.mapa_shared_cluster(addr, pr)
                    bar = P.mapa_shared_cluster(lbar, pr)
                    if cutlass.const_expr(width == 1):
                        P.st_async_f32(remote, bar, values[0])
                    elif cutlass.const_expr(width == 2):
                        P.st_async_v2_f32(remote, bar, values[0], values[1])
                    else:
                        P.st_async_v4_f32(remote, bar, values[0], values[1], values[2], values[3])
                P.mbarrier_wait_parity(lbar, use & 1, ".acquire.cluster")
                remote_values = []
                for r in cutlass.range_constexpr(CLUSTER - 1):
                    addr = slot + (r * 128 + row) * (4 * width)
                    if cutlass.const_expr(width == 1):
                        v = (P.ld_shared_f32(addr),)
                    elif cutlass.const_expr(width == 2):
                        v = P.ld_shared_v2_f32(addr)
                    else:
                        v = P.ld_shared_v4_f32(addr)
                    remote_values.append(v)
                # Insert our partial in its original place. The FP32
                # accumulation order remains rank 0, 1, 2, 3 on all four CTAs.
                acc = [Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)]
                for n in cutlass.range_constexpr(width):
                    v = values[n]
                    for src in cutlass.range_constexpr(CLUSTER - 1):
                        peer = remote_values[src][n]
                        cur = peer
                        if crank <= src:
                            cur = v
                            v = peer
                        acc[n] = P.add_f32(acc[n], cur)
                    acc[n] = P.add_f32(acc[n], v)
            else:
                for pr in cutlass.range_constexpr(CLUSTER):
                    if crank != pr:
                        sslot = crank
                        if crank > pr:
                            sslot = crank - 1
                        if cutlass.const_expr(self.early_fc1):
                            laddr = slot + (sslot * 128 + row) * (width * 4)
                        else:
                            laddr = recv + ((p * 3 + sslot) * 128 + row) * 16
                        remote = P.mapa_shared_cluster(laddr, pr)
                        remote_bar = P.mapa_shared_cluster(lbar, pr)
                        if cutlass.const_expr(width == 1):
                            P.st_async_f32(remote, remote_bar, values[0])
                        elif cutlass.const_expr(width == 2):
                            P.st_async_v2_f32(remote, remote_bar, values[0], values[1])
                        else:
                            P.st_async_v4_f32(
                                remote, remote_bar, values[0], values[1], values[2], values[3]
                            )
                P.mbarrier_wait_parity(lbar, use & 1, ".acquire.cluster")
                acc = [Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)]
                for src in cutlass.range_constexpr(CLUSTER):
                    p0, p1, p2, p3 = values
                    if crank != src:
                        rslot = Int32(src)
                        if src > crank:
                            rslot = Int32(src - 1)
                        if cutlass.const_expr(self.early_fc1):
                            addr = slot + (rslot * 128 + row) * (width * 4)
                        else:
                            addr = recv + ((p * 3 + rslot) * 128 + row) * 16
                        if cutlass.const_expr(width == 1):
                            p0 = P.ld_shared_f32(addr)
                        elif cutlass.const_expr(width == 2):
                            p0, p1 = P.ld_shared_v2_f32(addr)
                        else:
                            p0, p1, p2, p3 = P.ld_shared_v4_f32(addr)
                    acc[0] = P.add_f32(acc[0], p0)
                    if cutlass.const_expr(width >= 2):
                        acc[1] = P.add_f32(acc[1], p1)
                    if cutlass.const_expr(width == REQ_ROWS):
                        acc[2] = P.add_f32(acc[2], p2)
                        acc[3] = P.add_f32(acc[3], p3)
            cute.arch.sync_warp()
            if cutlass.const_expr(not self.early_fc1):
                cute.arch.barrier(barrier_id=3 + qd, number_of_threads=32)
            if (lane == 0) & (e + RECV_BUFS < nex):
                P.mbarrier_arrive(misc + B_CONSUMED + 8 * p)
            self.routed_h(acc, g1, gs2, r0, hbuf, qd, lane, width)

    if agentx.TP16_C1:
        # ------------------------------------------------------------ warps 2..5: epilogue
        @cute.jit
        def epilogue_warps(
            self,
            g1a,
            g2a,
            gs2,
            out_fp32,
            base,
            misc,
            tm,
            crank,
            cl,
            nclusters,
            nblocks,
            nunits,
            et,
            lane,
        ):
            qd = (et >> 5) ^ 2
            row = qd * 32 + lane
            lane_base = tm + Int32(32 * qd) * 65536
            if cutlass.const_expr(self.fixed_recv):
                recv = base + self.new_recv
                nex = Int32(0)
                P.trap_if(Int32(nunits > 3))
            else:
                recv = base + OFF_RECV

                nex = Int32(0)
                for blk in cutlass.range(nblocks, unroll=1):
                    ti = (cl + blk * nclusters) // self.q_groups
                    t4 = P.ld_shared_s32(base + self.off_tile_tok + (ti * 8 + 4) * 4)
                    per_q = Int32(1)
                    if t4 >= 0:
                        per_q = Int32(2)
                    nex = nex + per_q * self.q_acc

            if cutlass.const_expr(self.h127 & 8):
                # PREG: per-unit (g1, gs2, g2) of this CTA's units, one L2 round trip for all of them
                P.trap_if(Int32(nunits > MAX_TILES))
                for kq in cutlass.range(et, nunits, 128, unroll=1):
                    tq, _, _, _ = self.unit_tile_q(cl, nclusters, kq)
                    eq = P.ld_shared_s32(base + self.off_tile_e + tq * 4)
                    tb = base + self.preg_off + kq * 12
                    P.st_shared_f32(tb, P.ld_cg_f32(g1a + Int64(eq) * 4))
                    P.st_shared_f32(tb + 4, P.ld_cg_f32(gs2 + Int64(eq) * 4))
                    P.st_shared_f32(tb + 8, P.ld_cg_f32(g2a + Int64(eq) * 4))
                cute.arch.barrier(barrier_id=7, number_of_threads=128)
            ex = Int32(0)
            for k in cutlass.range(nunits + LOOKAHEAD, unroll=1):
                if k < nunits:
                    b = k & 1
                    tk, _, _, _ = self.unit_tile_q(cl, nclusters, k)
                    ek = P.ld_shared_s32(base + self.off_tile_e + tk * 4)
                    t4 = P.ld_shared_s32(base + self.off_tile_tok + (tk * 8 + 4) * 4)
                    ng = Int32(1)
                    if t4 >= 0:
                        ng = Int32(2)
                    # Packed rows have no gaps. A missing second token means
                    # exactly one valid row and ng == 1 on every CTA in the cluster.
                    tx = Int32(3 * 128 * 16)
                    if cutlass.const_expr(self.early_fc1):
                        t1 = P.ld_shared_s32(base + self.off_tile_tok + (tk * 8 + 1) * 4)
                        if t1 < 0:
                            tx = Int32(3 * 128 * 4)
                        elif P.ld_shared_s32(base + self.off_tile_tok + (tk * 8 + 2) * 4) < 0:
                            tx = Int32(3 * 128 * 8)
                    # In a six-row H54 tile group 1 has at most two valid rows.
                    tail_tx = Int32(3 * 128 * 16)
                    if cutlass.const_expr(self.early_fc1):
                        t5 = P.ld_shared_s32(base + self.off_tile_tok + (tk * 8 + 5) * 4)
                        tail_tx = Int32(3 * 128 * 8)
                        if t5 < 0:
                            tail_tx = Int32(3 * 128 * 4)
                    if cutlass.const_expr(self.fixed_recv):
                        ex = k + ((k + 1) >> 1)
                    if et == 0:
                        head = ex if cutlass.const_expr(self.fixed_recv) else ex % RECV_BUFS
                        P.mbarrier_arrive_expect_tx(
                            misc + B_PRECV + 8 * head,
                            tx,
                            ".relaxed.cluster",
                        )
                        if ng == 2:
                            tail = ex + 1 if cutlass.const_expr(self.fixed_recv) else (ex + 1) % RECV_BUFS
                            P.mbarrier_arrive_expect_tx(
                                misc + B_PRECV + 8 * tail,
                                tail_tx,
                                ".relaxed.cluster",
                            )
                    if cutlass.const_expr(self.early_fc1):
                        active_tokens = tuple(
                            P.ld_shared_s32(base + self.off_tile_tok + (tk * 8 + n) * 4)
                            for n in range(6)
                        )
                    P.mbarrier_wait_parity(misc + B_ACC1_FULL + 8 * b, (k >> 1) & 1)
                    if cutlass.const_expr(self.trace_addr != 0):
                        if (et == 0) & (k == 0):
                            self.tr(7)
                        if (et == 0) & (k == nunits - 1):
                            self.tr(9)
                    P.tc_fence_after()
                    if cutlass.const_expr(self.early_fc1):
                        v = P.tmem_gather6(lane_base + T_ACC1 + 8 * b, active_tokens)
                        va = v[:4]
                        vb = (v[4], v[5], Float32(0), Float32(0))
                    else:
                        va, vb = P.tmem_load4_pair(
                            lane_base + T_ACC1 + 8 * b,
                            lane_base + T_ACC1 + 8 * b + 4,
                            Int32(ng == 2),
                        )
                    P.tc_fence_before()
                    cute.arch.sync_warp()
                    if lane == 0:
                        P.mbarrier_arrive(misc + B_ACC1_EMPTY + 8 * b)

                    if cutlass.const_expr(self.h127 & 8):
                        g1 = P.ld_shared_f32(base + self.preg_off + k * 12)
                        gs2_e = P.ld_shared_f32(base + self.preg_off + k * 12 + 4)
                    else:
                        g1 = P.ld_cg_f32(g1a + Int64(ek) * 4)
                        gs2_e = P.ld_cg_f32(gs2 + Int64(ek) * 4)
                    for gi in cutlass.range(ng, unroll=1):
                        v0, v1, v2, v3 = va
                        if gi != 0:
                            v0, v1, v2, v3 = vb
                        hbuf = base + self.off_h + H_BUF * (k % H_BUFS)
                        live_tx = tx
                        if gi != 0:
                            live_tx = tail_tx
                        args = (
                            (v0, v1, v2, v3), recv, misc, crank, row, ex + gi, nex,
                            g1, gs2_e, REQ_ROWS * gi, hbuf, qd, lane,
                        )
                        if live_tx == 3 * 128 * 4:
                            self.exchange_h(*args, 1)
                        elif live_tx == 3 * 128 * 8:
                            self.exchange_h(*args, 2)
                        else:
                            self.exchange_h(*args, REQ_ROWS)
                    if cutlass.const_expr(not self.fixed_recv):
                        ex = ex + ng
                    P.fence_proxy_async_shared_cta()
                    cute.arch.sync_warp()
                    if cutlass.const_expr(not self.early_fc1):
                        cute.arch.barrier(barrier_id=3 + qd, number_of_threads=32)
                    if lane == 0:
                        P.mbarrier_arrive(misc + B_HREADY + 8 * (k % H_BUFS))
                    if cutlass.const_expr(self.trace_addr != 0):
                        if (et == 0) & (k == 0):
                            self.tr(8)

                if (k >= LOOKAHEAD) & (k - LOOKAHEAD < nunits):
                    i = k - LOOKAHEAD
                    iblk = i // self.q_acc
                    iql = i % self.q_acc
                    if iql == self.q_acc - 1:
                        ab = iblk & 1
                        P.mbarrier_wait_parity(misc + B_ACC2_FULL + 8 * ab, (iblk >> 1) & 1)
                        if cutlass.const_expr(self.trace_addr != 0):
                            if (et == 0) & (i == nunits - 1):
                                self.tr(10)
                        P.tc_fence_after()
                        P.fence_proxy_async_shared_cta()
                        acc2 = lane_base + T_ACC2_A
                        if ab != 0:
                            acc2 = lane_base + T_ACC2_B
                        ti, _, _, _ = self.unit_tile_q(cl, nclusters, i)
                        ei = P.ld_shared_s32(base + self.off_tile_e + ti * 4)
                        if cutlass.const_expr(self.h127 & 8):
                            g2 = P.ld_shared_f32(base + self.preg_off + i * 12 + 8)
                        else:
                            g2 = P.ld_cg_f32(g2a + Int64(ei) * 4)
                        t4 = P.ld_shared_s32(base + self.off_tile_tok + (ti * 8 + 4) * 4)
                        ng = Int32(1)
                        if t4 >= 0:
                            ng = Int32(2)
                        for gi in cutlass.range(ng, unroll=1):
                            d = P.tmem_load4x8(acc2 + 4 * gi)
                            if gi == ng - 1:
                                P.tc_fence_before()
                                cute.arch.sync_warp()
                                if lane == 0:
                                    P.mbarrier_arrive(misc + B_ACC2_EMPTY + 8 * ab)
                            for n in cutlass.range_constexpr(REQ_ROWS):
                                idx = ti * 8 + 4 * gi + n
                                tok = P.ld_shared_s32(base + self.off_tile_tok + idx * 4)
                                if tok >= 0:
                                    w = P.ld_shared_f32(base + self.off_tile_w + idx * 4)
                                    s = P.mul_f32(w, g2)
                                    q = (
                                        out_fp32
                                        + (Int64(tok) * HIDDEN + K_CTA * crank + row) * 4
                                    )
                                    for t in cutlass.range_constexpr(FC2_TILES):
                                        P.red_global_add_f32(
                                            q + 512 * t,
                                            P.mul_f32(s, d[4 * t + n]),
                                        )
            if cutlass.const_expr(self.trace_addr != 0):
                if et == 0:
                    self.tr(11)
    elif not agentx.C1:
        # ------------------------------------------------------------ warps 2..5: epilogue
        @cute.jit
        def epilogue_warps(
            self,
            g1a,
            g2a,
            gs2,
            out_fp32,
            base,
            misc,
            tm,
            crank,
            cl,
            nclusters,
            nblocks,
            nunits,
            et,
            lane,
        ):
            qd = (et >> 5) ^ 2
            row = qd * 32 + lane
            lane_base = tm + Int32(32 * qd) * 65536
            recv = base + OFF_RECV

            nex = Int32(0)
            for blk in cutlass.range(nblocks, unroll=1):
                ti = (cl + blk * nclusters) // self.q_groups
                t4 = P.ld_shared_s32(base + OFF_TILE_TOK + (ti * 8 + 4) * 4)
                per_q = Int32(1)
                if t4 >= 0:
                    per_q = Int32(2)
                nex = nex + per_q * self.q_acc

            if cutlass.const_expr(self.h127 & 8):
                # PREG: per-unit (g1, gs2, g2) of this CTA's units, one L2 round trip for all of them
                P.trap_if(Int32(nunits > MAX_TILES))
                for kq in cutlass.range(et, nunits, 128, unroll=1):
                    tq, _, _, _ = self.unit_tile_q(cl, nclusters, kq)
                    eq = P.ld_shared_s32(base + OFF_TILE_E + tq * 4)
                    tb = base + self.preg_off + kq * 12
                    P.st_shared_f32(tb, P.ld_cg_f32(g1a + Int64(eq) * 4))
                    P.st_shared_f32(tb + 4, P.ld_cg_f32(gs2 + Int64(eq) * 4))
                    P.st_shared_f32(tb + 8, P.ld_cg_f32(g2a + Int64(eq) * 4))
                cute.arch.barrier(barrier_id=7, number_of_threads=128)
            ex = Int32(0)
            for k in cutlass.range(nunits + LOOKAHEAD, unroll=1):
                if k < nunits:
                    b = k & 1
                    tk, _, _, _ = self.unit_tile_q(cl, nclusters, k)
                    ek = P.ld_shared_s32(base + OFF_TILE_E + tk * 4)
                    t4 = P.ld_shared_s32(base + OFF_TILE_TOK + (tk * 8 + 4) * 4)
                    ng = Int32(1)
                    if t4 >= 0:
                        ng = Int32(2)
                    # Packed rows have no gaps. A missing second token means
                    # exactly one valid row and ng == 1 on every CTA in the cluster.
                    tx = Int32(3 * 128 * 16)
                    if cutlass.const_expr(self.early_fc1):
                        t1 = P.ld_shared_s32(base + OFF_TILE_TOK + (tk * 8 + 1) * 4)
                        if t1 < 0:
                            tx = Int32(3 * 128 * 4)
                    if et == 0:
                        P.mbarrier_arrive_expect_tx(
                            misc + B_PRECV + 8 * (ex % RECV_BUFS),
                            tx,
                            ".relaxed.cluster",
                        )
                        if ng == 2:
                            P.mbarrier_arrive_expect_tx(
                                misc + B_PRECV + 8 * ((ex + 1) % RECV_BUFS),
                                3 * 128 * 16,
                                ".relaxed.cluster",
                            )
                    P.mbarrier_wait_parity(misc + B_ACC1_FULL + 8 * b, (k >> 1) & 1)
                    if cutlass.const_expr(self.trace_addr != 0):
                        if (et == 0) & (k == 0):
                            self.tr(7)
                        if (et == 0) & (k == nunits - 1):
                            self.tr(9)
                    P.tc_fence_after()
                    va, vb = P.tmem_load4_pair(
                        lane_base + T_ACC1 + 8 * b,
                        lane_base + T_ACC1 + 8 * b + 4,
                        Int32(ng == 2),
                    )
                    P.tc_fence_before()
                    cute.arch.sync_warp()
                    if lane == 0:
                        P.mbarrier_arrive(misc + B_ACC1_EMPTY + 8 * b)

                    if cutlass.const_expr(self.h127 & 8):
                        g1 = P.ld_shared_f32(base + self.preg_off + k * 12)
                        gs2_e = P.ld_shared_f32(base + self.preg_off + k * 12 + 4)
                    else:
                        g1 = P.ld_cg_f32(g1a + Int64(ek) * 4)
                        gs2_e = P.ld_cg_f32(gs2 + Int64(ek) * 4)
                    for gi in cutlass.range(ng, unroll=1):
                        v0, v1, v2, v3 = va
                        if gi != 0:
                            v0, v1, v2, v3 = vb
                        hbuf = base + OFF_H + H_BUF * (k % H_BUFS)
                        if tx == 3 * 128 * 4:
                            # No other FC2 column contributes to a valid token.
                            # Leave those columns untouched, as for the missing
                            # second four-row group in the original epilogue.
                            self.exchange_h(
                                (v0, v1, v2, v3),
                                recv,
                                misc,
                                crank,
                                row,
                                ex + gi,
                                nex,
                                g1,
                                gs2_e,
                                REQ_ROWS * gi,
                                hbuf,
                                qd,
                                lane,
                                1,
                            )
                        else:
                            self.exchange_h(
                                (v0, v1, v2, v3),
                                recv,
                                misc,
                                crank,
                                row,
                                ex + gi,
                                nex,
                                g1,
                                gs2_e,
                                REQ_ROWS * gi,
                                hbuf,
                                qd,
                                lane,
                                REQ_ROWS,
                            )
                    ex = ex + ng
                    P.fence_proxy_async_shared_cta()
                    cute.arch.sync_warp()
                    if cutlass.const_expr(not self.early_fc1):
                        cute.arch.barrier(barrier_id=3 + qd, number_of_threads=32)
                    if lane == 0:
                        P.mbarrier_arrive(misc + B_HREADY + 8 * (k % H_BUFS))
                    if cutlass.const_expr(self.trace_addr != 0):
                        if (et == 0) & (k == 0):
                            self.tr(8)

                if (k >= LOOKAHEAD) & (k - LOOKAHEAD < nunits):
                    i = k - LOOKAHEAD
                    iblk = i // self.q_acc
                    iql = i % self.q_acc
                    if iql == self.q_acc - 1:
                        ab = iblk & 1
                        P.mbarrier_wait_parity(misc + B_ACC2_FULL + 8 * ab, (iblk >> 1) & 1)
                        if cutlass.const_expr(self.trace_addr != 0):
                            if (et == 0) & (i == nunits - 1):
                                self.tr(10)
                        P.tc_fence_after()
                        P.fence_proxy_async_shared_cta()
                        acc2 = lane_base + T_ACC2_A
                        if ab != 0:
                            acc2 = lane_base + T_ACC2_B
                        ti, _, _, _ = self.unit_tile_q(cl, nclusters, i)
                        ei = P.ld_shared_s32(base + OFF_TILE_E + ti * 4)
                        if cutlass.const_expr(self.h127 & 8):
                            g2 = P.ld_shared_f32(base + self.preg_off + i * 12 + 8)
                        else:
                            g2 = P.ld_cg_f32(g2a + Int64(ei) * 4)
                        t4 = P.ld_shared_s32(base + OFF_TILE_TOK + (ti * 8 + 4) * 4)
                        ng = Int32(1)
                        if t4 >= 0:
                            ng = Int32(2)
                        for gi in cutlass.range(ng, unroll=1):
                            d = P.tmem_load4x8(acc2 + 4 * gi)
                            if gi == ng - 1:
                                P.tc_fence_before()
                                cute.arch.sync_warp()
                                if lane == 0:
                                    P.mbarrier_arrive(misc + B_ACC2_EMPTY + 8 * ab)
                            for n in cutlass.range_constexpr(REQ_ROWS):
                                idx = ti * 8 + 4 * gi + n
                                tok = P.ld_shared_s32(base + OFF_TILE_TOK + idx * 4)
                                if tok >= 0:
                                    w = P.ld_shared_f32(base + self.off_tile_w + idx * 4)
                                    s = P.mul_f32(w, g2)
                                    q = (
                                        out_fp32
                                        + (Int64(tok) * HIDDEN + K_CTA * crank + row) * 4
                                    )
                                    for t in cutlass.range_constexpr(FC2_TILES):
                                        P.red_global_add_f32(
                                            q + 512 * t,
                                            P.mul_f32(s, d[4 * t + n]),
                                        )
            if cutlass.const_expr(self.trace_addr != 0):
                if et == 0:
                    self.tr(11)
    else:
        # ------------------------------------------------------------ warps 2..5: epilogue
        @cute.jit
        def epilogue_warps(
            self,
            g1a,
            g2a,
            gs2,
            out_fp32,
            base,
            misc,
            tm,
            crank,
            cl,
            nclusters,
            nblocks,
            nunits,
            et,
            lane,
        ):
            qd = (et >> 5) ^ 2
            row = qd * 32 + lane
            lane_base = tm + Int32(32 * qd) * 65536
            recv = base + OFF_RECV

            nex = Int32(0)
            for blk in cutlass.range(nblocks, unroll=1):
                ti = (cl + blk * nclusters) // self.q_groups
                t4 = P.ld_shared_s32(base + OFF_TILE_TOK + (ti * 8 + 4) * 4)
                per_q = Int32(1)
                if t4 >= 0:
                    per_q = Int32(2)
                nex = nex + per_q * self.q_acc

            if cutlass.const_expr(self.h127 & 8):
                # PREG: per-unit (g1, gs2, g2) of this CTA's units, one L2 round trip for all of them
                P.trap_if(Int32(nunits > MAX_TILES))
                for kq in cutlass.range(et, nunits, 128, unroll=1):
                    tq, _, _, _ = self.unit_tile_q(cl, nclusters, kq)
                    eq = P.ld_shared_s32(base + OFF_TILE_E + tq * 4)
                    tb = base + self.preg_off + kq * 12
                    P.st_shared_f32(tb, P.ld_cg_f32(g1a + Int64(eq) * 4))
                    P.st_shared_f32(tb + 4, P.ld_cg_f32(gs2 + Int64(eq) * 4))
                    P.st_shared_f32(tb + 8, P.ld_cg_f32(g2a + Int64(eq) * 4))
                cute.arch.barrier(barrier_id=7, number_of_threads=128)
            ex = Int32(0)
            for k in cutlass.range(nunits + LOOKAHEAD, unroll=1):
                if k < nunits:
                    b = k & 1
                    tk, _, _, _ = self.unit_tile_q(cl, nclusters, k)
                    ek = P.ld_shared_s32(base + OFF_TILE_E + tk * 4)
                    t4 = P.ld_shared_s32(base + OFF_TILE_TOK + (tk * 8 + 4) * 4)
                    ng = Int32(1)
                    if t4 >= 0:
                        ng = Int32(2)
                    # Packed rows have no gaps. A missing second token means
                    # exactly one valid row and ng == 1 on every CTA in the cluster.
                    tx = Int32(3 * 128 * 16)
                    if cutlass.const_expr(self.early_fc1):
                        t1 = P.ld_shared_s32(base + OFF_TILE_TOK + (tk * 8 + 1) * 4)
                        if t1 < 0:
                            tx = Int32(3 * 128 * 4)
                        elif P.ld_shared_s32(base + OFF_TILE_TOK + (tk * 8 + 2) * 4) < 0:
                            tx = Int32(3 * 128 * 8)
                    # In a six-row H54 tile group 1 has at most two valid rows.
                    tail_tx = Int32(3 * 128 * 16)
                    if cutlass.const_expr(self.early_fc1):
                        t5 = P.ld_shared_s32(base + OFF_TILE_TOK + (tk * 8 + 5) * 4)
                        tail_tx = Int32(3 * 128 * 8)
                        if t5 < 0:
                            tail_tx = Int32(3 * 128 * 4)
                    if et == 0:
                        P.mbarrier_arrive_expect_tx(
                            misc + B_PRECV + 8 * (ex % RECV_BUFS),
                            tx,
                            ".relaxed.cluster",
                        )
                        if ng == 2:
                            P.mbarrier_arrive_expect_tx(
                                misc + B_PRECV + 8 * ((ex + 1) % RECV_BUFS),
                                tail_tx,
                                ".relaxed.cluster",
                            )
                    if cutlass.const_expr(self.early_fc1):
                        active_tokens = tuple(
                            P.ld_shared_s32(base + OFF_TILE_TOK + (tk * 8 + n) * 4)
                            for n in range(6)
                        )
                    P.mbarrier_wait_parity(misc + B_ACC1_FULL + 8 * b, (k >> 1) & 1)
                    if cutlass.const_expr(self.trace_addr != 0):
                        if (et == 0) & (k == 0):
                            self.tr(7)
                        if (et == 0) & (k == nunits - 1):
                            self.tr(9)
                    P.tc_fence_after()
                    if cutlass.const_expr(self.early_fc1):
                        v = P.tmem_gather6(lane_base + T_ACC1 + 8 * b, active_tokens)
                        va = v[:4]
                        vb = (v[4], v[5], Float32(0), Float32(0))
                    else:
                        va, vb = P.tmem_load4_pair(
                            lane_base + T_ACC1 + 8 * b,
                            lane_base + T_ACC1 + 8 * b + 4,
                            Int32(ng == 2),
                        )
                    P.tc_fence_before()
                    cute.arch.sync_warp()
                    if lane == 0:
                        P.mbarrier_arrive(misc + B_ACC1_EMPTY + 8 * b)

                    if cutlass.const_expr(self.h127 & 8):
                        g1 = P.ld_shared_f32(base + self.preg_off + k * 12)
                        gs2_e = P.ld_shared_f32(base + self.preg_off + k * 12 + 4)
                    else:
                        g1 = P.ld_cg_f32(g1a + Int64(ek) * 4)
                        gs2_e = P.ld_cg_f32(gs2 + Int64(ek) * 4)
                    for gi in cutlass.range(ng, unroll=1):
                        v0, v1, v2, v3 = va
                        if gi != 0:
                            v0, v1, v2, v3 = vb
                        hbuf = base + OFF_H + H_BUF * (k % H_BUFS)
                        live_tx = tx
                        if gi != 0:
                            live_tx = tail_tx
                        args = (
                            (v0, v1, v2, v3), recv, misc, crank, row, ex + gi, nex,
                            g1, gs2_e, REQ_ROWS * gi, hbuf, qd, lane,
                        )
                        if live_tx == 3 * 128 * 4:
                            self.exchange_h(*args, 1)
                        elif live_tx == 3 * 128 * 8:
                            self.exchange_h(*args, 2)
                        else:
                            self.exchange_h(*args, REQ_ROWS)
                    ex = ex + ng
                    P.fence_proxy_async_shared_cta()
                    cute.arch.sync_warp()
                    if cutlass.const_expr(not self.early_fc1):
                        cute.arch.barrier(barrier_id=3 + qd, number_of_threads=32)
                    if lane == 0:
                        P.mbarrier_arrive(misc + B_HREADY + 8 * (k % H_BUFS))
                    if cutlass.const_expr(self.trace_addr != 0):
                        if (et == 0) & (k == 0):
                            self.tr(8)

                if (k >= LOOKAHEAD) & (k - LOOKAHEAD < nunits):
                    i = k - LOOKAHEAD
                    iblk = i // self.q_acc
                    iql = i % self.q_acc
                    if iql == self.q_acc - 1:
                        ab = iblk & 1
                        P.mbarrier_wait_parity(misc + B_ACC2_FULL + 8 * ab, (iblk >> 1) & 1)
                        if cutlass.const_expr(self.trace_addr != 0):
                            if (et == 0) & (i == nunits - 1):
                                self.tr(10)
                        P.tc_fence_after()
                        P.fence_proxy_async_shared_cta()
                        acc2 = lane_base + T_ACC2_A
                        if ab != 0:
                            acc2 = lane_base + T_ACC2_B
                        ti, _, _, _ = self.unit_tile_q(cl, nclusters, i)
                        ei = P.ld_shared_s32(base + OFF_TILE_E + ti * 4)
                        if cutlass.const_expr(self.h127 & 8):
                            g2 = P.ld_shared_f32(base + self.preg_off + i * 12 + 8)
                        else:
                            g2 = P.ld_cg_f32(g2a + Int64(ei) * 4)
                        t4 = P.ld_shared_s32(base + OFF_TILE_TOK + (ti * 8 + 4) * 4)
                        ng = Int32(1)
                        if t4 >= 0:
                            ng = Int32(2)
                        for gi in cutlass.range(ng, unroll=1):
                            d = P.tmem_load4x8(acc2 + 4 * gi)
                            if gi == ng - 1:
                                P.tc_fence_before()
                                cute.arch.sync_warp()
                                if lane == 0:
                                    P.mbarrier_arrive(misc + B_ACC2_EMPTY + 8 * ab)
                            for n in cutlass.range_constexpr(REQ_ROWS):
                                idx = ti * 8 + 4 * gi + n
                                tok = P.ld_shared_s32(base + OFF_TILE_TOK + idx * 4)
                                if tok >= 0:
                                    w = P.ld_shared_f32(base + self.off_tile_w + idx * 4)
                                    s = P.mul_f32(w, g2)
                                    q = (
                                        out_fp32
                                        + (Int64(tok) * HIDDEN + K_CTA * crank + row) * 4
                                    )
                                    for t in cutlass.range_constexpr(FC2_TILES):
                                        P.red_global_add_f32(
                                            q + 512 * t,
                                            P.mul_f32(s, d[4 * t + n]),
                                        )
            if cutlass.const_expr(self.trace_addr != 0):
                if et == 0:
                    self.tr(11)

    # ---------------------------------------------------------------------- entry points
    @cute.jit
    def __call__(
        self,
        w13: Int64,
        x_fp4: Int64,
        x_sf: Int64,
        ids: Int64,
        topw: Int64,
        g1a: Int64,
        g2a: Int64,
        gs2: Int64,
        rscale: Float32,
        rows: Int32,
        out_fp32: Int64,
        sf13: Int64,
        fc2pack: Int64,
        nclusters: Int32,
        stream: cuda.CUstream,
    ):
        tmap = create_tensor_map_tiled(
            w13,
            Uint8,
            [128, NUM_EXPERTS * self.fc1_rows, 16],
            [FC1_BYTES // 16, 128 // 16],
            [128, 128, 2],
            swizzle=TensorMapSwizzle.s128b,
            l2_promotion=TensorMapL2Promotion.l2_256b,
        )
        self.kernel(
            tmap,
            x_fp4,
            x_sf,
            ids,
            topw,
            g1a,
            g2a,
            gs2,
            rscale,
            rows,
            out_fp32,
            sf13,
            fc2pack,
            nclusters,
        ).launch(
            grid=[CLUSTER * nclusters, 1, 1],
            block=[THREADS, 1, 1],
            cluster=[CLUSTER, 1, 1],
            max_number_threads=[THREADS, 1, 1],
            min_blocks_per_mp=1,
            stream=stream,
            use_pdl=True,
        )

    if agentx.TP4_C1:
        @cute.kernel
        def kernel(
            self,
            tmap: cutlass.GridConstant[TensorMap],
            x_fp4: Int64,
            x_sf: Int64,
            ids: Int64,
            topw: Int64,
            g1a: Int64,
            g2a: Int64,
            gs2: Int64,
            rscale: Float32,
            rows: Int32,
            out_fp32: Int64,
            sf13: Int64,
            fc2pack: Int64,
            nclusters: Int32,
        ):
            tid, _, _ = cute.arch.thread_idx()
            block, _, _ = cute.arch.block_idx()
            warp = tid >> 5
            lane = tid & 31
            crank = Int32(cute.arch.block_idx_in_cluster())
            cl = block // CLUSTER
            P.trap_if(Int32(cute.arch.cluster_size() != CLUSTER))
            P.pdl_launch_dependents()
            if cutlass.const_expr(self.trace_addr != 0):
                if tid == 0:
                    self.tr(0)
                    self.tr_val(30, P.smid())

            sm = SmemAllocator().allocate_tensor(Uint8, cute.make_layout(self.smem_bytes), 1024)
            base = Int32(sm.iterator.toint())
            misc = base + self.off_misc

            # Init barriers, TMEM, zero XSF & H BEFORE pdl_wait -> overlaps with routing!

            if cutlass.const_expr(self.early_fc1):
                # The 45 eight-byte barriers preceding M_TMEM are adjacent.
                # Use lanes 0..31 of warp 0 to initialize them in two batches.
                if warp == 0:
                    for j in cutlass.range_constexpr(2):
                        o = (lane + 32 * j) * 8
                        if o < M_TMEM:
                            cnt = Int32(1)
                            if ((o >= B_ACC1_EMPTY) & (o < B_SFH_READY)) | (
                                (o >= B_ACC2_EMPTY) & (o < B_PRECV)
                            ):
                                cnt = Int32(4)

                            if (o >= B_CONSUMED) & (o < B_PFREE):
                                cnt = Int32(4)
                            if o >= B_PFREE:
                                cnt = Int32(CLUSTER - 1)

                            P.mbarrier_init(misc + o, cnt)
                    if lane == 0:
                        P.mbarrier_init(base + self.off_xst_bar, 4)

                    P.fence_mbarrier_init_release_cluster()
            else:
                if tid == 0:
                    for s in cutlass.range_constexpr(RING):
                        P.mbarrier_init(misc + B_FULL + 8 * s, 1)
                        P.mbarrier_init(misc + B_EMPTY + 8 * s, 1)
                        P.mbarrier_init(misc + B_SFA_FULL + 8 * s, 1)
                    for s in cutlass.range_constexpr(X_SLOTS):
                        P.mbarrier_init(misc + B_XREADY + 8 * s, 1)
                        P.mbarrier_init(misc + B_XFREE + 8 * s, 1)
                        P.mbarrier_init(misc + B_SFX_READY + 8 * s, 1)
                    P.mbarrier_init(misc + B_SFX_FREE, 1)
                    for s in cutlass.range_constexpr(2):
                        P.mbarrier_init(misc + B_ACC1_FULL + 8 * s, 1)
                        P.mbarrier_init(misc + B_ACC1_EMPTY + 8 * s, 4)
                        P.mbarrier_init(misc + B_ACC2_FULL + 8 * s, 1)
                        P.mbarrier_init(misc + B_ACC2_EMPTY + 8 * s, 4)
                    for s in cutlass.range_constexpr(H_BUFS):
                        P.mbarrier_init(misc + B_HREADY + 8 * s, 4)
                        P.mbarrier_init(misc + B_SFH_READY + 8 * s, 1)
                    for s in cutlass.range_constexpr(RECV_BUFS):
                        P.mbarrier_init(misc + B_PRECV + 8 * s, 1)
                        P.mbarrier_init(misc + B_CONSUMED + 8 * s, 4)
                        P.mbarrier_init(misc + B_PFREE + 8 * s, CLUSTER - 1)
                    if cutlass.const_expr(self.fuse_quant):
                        P.mbarrier_init(base + self.off_xst_bar, 4)
                    P.fence_mbarrier_init_release_cluster()
            if warp == 1:
                P.tmem_alloc(misc + M_TMEM, 512)
            if warp == 8:
                zero = (Uint32(0), Uint32(0), Uint32(0), Uint32(0))
                if cutlass.const_expr(self.early_fc1):
                    for r in cutlass.range_constexpr(6, 8):
                        P.st_shared_v4(base + OFF_X + lane * 128 + r * 16, zero)
                for s in cutlass.range_constexpr(X_SLOTS):
                    xsf_base = base + OFF_X + s * X_SLOT_STRIDE + X_BYTES
                    for i in cutlass.range(lane, XSF_BYTES // 16, 32, unroll=1):
                        P.st_shared_v4(xsf_base + 16 * i, zero)
            if (warp >= 2) & (warp <= 5):
                zero = (Uint32(0), Uint32(0), Uint32(0), Uint32(0))
                et = tid - 64
                for i in cutlass.range(et, H_BUFS * H_BUF // 16, 128, unroll=1):
                    P.st_shared_v4(base + OFF_H + 16 * i, zero)

            P.tc_fence_before()
            cute.arch.sync_threads()
            P.tc_fence_after()
            if cutlass.const_expr(self.early):
                # mbarrier inits are fenced (release.cluster) above: arrive now, wait after pack, so
                # the cluster round trip overlaps griddepcontrol.wait + routing + pack.
                if tid == 0:
                    P.prefetch_tensormap(tmap.get_ptr().toint())
                cute.arch.cluster_arrive_relaxed(aligned=True)
            if cutlass.const_expr(self.trace_addr != 0):
                if tid == 0:
                    self.tr(1)

            # Fused quantization: issue this thread's BF16 loads now so they fly during pack
            # (H43 xpre: before griddepcontrol.wait, and quantize/stage them before it too).
            if cutlass.const_expr(self.early_fc1):
                if (warp >= 2) & (warp <= 5):
                    xq = []
                    gsv = P.ld_cg_f32(x_sf)
                    for sidx in cutlass.range_constexpr(3):
                        b = tid - 64 + 128 * sidx
                        src = x_fp4 + Int64((b >> 6) * HIDDEN + crank * K_CTA + (b & 63) * 16) * 2
                        xq.append((P.ld_cg_v4_u32(src), P.ld_cg_v4_u32(src + 16), Int32(1), b))
                    self.stage_quant(xq, gsv, base, crank, tid - 64, lane)
            else:
                xq = []
                gsv = Float32(0.0)
                if cutlass.const_expr(self.xpre):
                    et_q = tid - 64
                    isq = Int32((warp >= 2) & (warp <= 5))
                    gsv = P.ld_cg_f32_pred(x_sf, isq)
                    nq = rows * (K_CTA // 16)
                    for sidx in cutlass.range_constexpr(XST_BLOCKS_PER_THREAD):
                        b = et_q + 128 * sidx
                        ok = isq & Int32(b < nq) & Int32(rows <= XST_ROWS)
                        src = x_fp4 + Int64((b >> 6) * HIDDEN + crank * K_CTA + (b & 63) * 16) * 2
                        lo = P.ld_cg_v4_u32_pred(src, ok)
                        hi = P.ld_cg_v4_u32_pred(src + 16, ok)
                        xq.append((lo, hi, ok, b))
                    if (warp >= 2) & (warp <= 5):
                        self.stage_quant(xq, gsv, base, crank, tid - 64, lane)

            P.pdl_wait()
            if cutlass.const_expr(self.trace_addr != 0):
                if tid == 0:
                    self.tr(2)
            if cutlass.const_expr(self.fuse_quant and not self.xpre):
                et_q = tid - 64
                isq = Int32((warp >= 2) & (warp <= 5))
                gsv = P.ld_cg_f32_pred(x_sf, isq)
                nq = rows * (K_CTA // 16)
                for sidx in cutlass.range_constexpr(XST_BLOCKS_PER_THREAD):
                    b = et_q + 128 * sidx
                    ok = isq & Int32(b < nq) & Int32(rows <= XST_ROWS)
                    src = x_fp4 + Int64((b >> 6) * HIDDEN + crank * K_CTA + (b & 63) * 16) * 2
                    lo = P.ld_cg_v4_u32_pred(src, ok)
                    hi = P.ld_cg_v4_u32_pred(src + 16, ok)
                    xq.append((lo, hi, ok, b))
            if cutlass.const_expr(self.fast_pack):
                if cutlass.const_expr(self.early_fc1):
                    P.trap_if(Int32((rows != 6) | (nclusters > TOP_K * self.q_groups)))
                else:
                    P.trap_if(Int32(rows > FP_MAX_ROWS))
                if warp == 0:
                    if cutlass.const_expr(self.early_fc1):
                        self.pack_h54_m6(ids, topw, base, misc, cl, nclusters, lane)
                    else:
                        self.warp_pack(ids, topw, rows, base, misc, cl, nclusters, lane)
                    if cutlass.const_expr(self.trace_addr != 0):
                        if tid == 0:
                            self.tr(3)
                    cute.arch.barrier_arrive(barrier_id=FP_BAR, number_of_threads=THREADS)
                else:
                    if cutlass.const_expr(self.early_fc1):
                        # Warp 7 is idle until pack completes. After the PDL wait it can fetch
                        # unit 0 directly from row 0 in parallel with warp 0 packing the routes.
                        # All clusters start in tiles 0..7. This warp fills the first ring slots
                        # on phase 0. Warp 0 skips those slots and honors the normal EMPTY waits.
                        if tid == 7 * 32:
                            e0 = P.ld_cg_s32(ids + Int64(cl // self.q_groups) * 4)
                            q0 = cl % self.q_groups
                            policy = P.l2_policy("evict_first")
                            for c in cutlass.range_constexpr(FC1_CHUNKS):
                                bar = misc + B_FULL + 8 * c
                                P.mbarrier_arrive_expect_tx(bar, BIG)
                                self.fc1_chunk(
                                    tmap.get_ptr().toint(), sf13, base + OFF_RING + c * BIG,
                                    e0, q0, crank, c, bar, policy,
                                )
                            # Row-zero expert IDs are already final when the router releases us.
                            next_block = cl + nclusters
                            if next_block < TOP_K * self.q_groups:
                                e1 = P.ld_cg_s32(ids + Int64(next_block // self.q_groups) * 4)
                                q1 = next_block % self.q_groups
                                for c in cutlass.range_constexpr(2):
                                    bar = misc + B_FULL + 8 * (FC1_CHUNKS + c)
                                    P.mbarrier_arrive_expect_tx(bar, BIG)
                                    self.fc1_chunk(
                                        tmap.get_ptr().toint(), sf13, base + OFF_RING + (2 + c) * BIG,
                                        e1, q1, crank, c, bar, policy,
                                    )
                            if cutlass.const_expr(self.trace_addr != 0):
                                self.tr(5)
                    if cutlass.const_expr(self.fuse_quant and not self.xpre):
                        if (warp >= 2) & (warp <= 5):
                            self.stage_quant(xq, gsv, base, crank, tid - 64, lane)
                    cute.arch.barrier(barrier_id=FP_BAR, number_of_threads=THREADS)
                if cutlass.const_expr(not self.early):
                    cute.arch.cluster_arrive_relaxed(aligned=True)
                # warp 0 (TMA producer, local SMEM / mbarriers only) defers its cluster wait
                if warp != 0:
                    cute.arch.cluster_wait()
                if cutlass.const_expr(self.trace_addr != 0):
                    if tid == 64:
                        self.tr(4)
            else:
                if cutlass.const_expr(self.fused_route):
                    self.route_in_smem(ids, topw, rscale, rows, base, warp, lane)
                self.pack_in_smem(ids, topw, rows, base, misc, cl, nclusters, tid, warp, lane)
                if cutlass.const_expr(self.trace_addr != 0):
                    if tid == 0:
                        self.tr(3)

                if cutlass.const_expr(not self.early):
                    cute.arch.cluster_arrive_relaxed(aligned=True)
                cute.arch.cluster_wait()
                if cutlass.const_expr(self.trace_addr != 0):
                    if tid == 0:
                        self.tr(4)

            tm = Int32(P.ld_shared_u32(misc + M_TMEM))
            nblocks = Int32(P.ld_shared_u32(misc + M_NBLOCKS))
            nunits = Int32(P.ld_shared_u32(misc + M_NUNITS))

            if warp == 0:
                self.producer_warp(
                    tmap.get_ptr().toint(),
                    sf13,
                    fc2pack,
                    base,
                    misc,
                    crank,
                    cl,
                    nclusters,
                    nunits,
                    lane,
                )
                if cutlass.const_expr(self.fast_pack):
                    cute.arch.cluster_wait()
            elif warp == 1:
                self.mma_warp(base, misc, tm, nunits)
            elif (warp >= 2) & (warp <= 5):
                if cutlass.const_expr(self.fuse_quant and not self.fast_pack):
                    self.stage_quant(xq, gsv, base, crank, tid - 64, lane)
                self.epilogue_warps(
                    g1a,
                    g2a,
                    gs2,
                    out_fp32,
                    base,
                    misc,
                    tm,
                    crank,
                    cl,
                    nclusters,
                    nblocks,
                    nunits,
                    tid - 64,
                    lane,
                )
            elif warp == 6:
                if cutlass.const_expr(self.early_fc1):
                    self.weight_sf_warp(base, misc, tm, nunits)
                else:
                    self.sf_warp(base, misc, tm, nunits)
            elif warp == 7:
                self.release_warp(base, misc, crank, cl, nclusters, nblocks, lane)
            elif (warp == 8) & self.early_fc1:
                self.activation_sf_warp(base, misc, tm, nunits)
            elif (warp == 8) & (not self.early_fc1):
                self.x_gather_warp(
                    x_fp4, x_sf, base, misc, crank, cl, nclusters, nblocks, lane
                )

            P.tc_fence_before()
            cute.arch.sync_threads()
            P.tc_fence_after()
            if cutlass.const_expr(self.trace_addr != 0):
                if tid == 0:
                    self.tr(12)
                    self.tr_val(31, nunits)
            if warp == 1:
                P.tmem_free(tm, 512)
            if cutlass.const_expr(not (self.h127 & 32)):
                cute.arch.cluster_arrive(aligned=True)
                cute.arch.cluster_wait()
            if cutlass.const_expr(self.trace_addr != 0):
                if tid == 0:
                    self.tr(13)
    elif agentx.TP8_C1:
        @cute.kernel
        def kernel(
            self,
            tmap: cutlass.GridConstant[TensorMap],
            x_fp4: Int64,
            x_sf: Int64,
            ids: Int64,
            topw: Int64,
            g1a: Int64,
            g2a: Int64,
            gs2: Int64,
            rscale: Float32,
            rows: Int32,
            out_fp32: Int64,
            sf13: Int64,
            fc2pack: Int64,
            nclusters: Int32,
        ):
            tid, _, _ = cute.arch.thread_idx()
            block, _, _ = cute.arch.block_idx()
            warp = tid >> 5
            lane = tid & 31
            crank = Int32(cute.arch.block_idx_in_cluster())
            cl = block // CLUSTER
            P.trap_if(Int32(cute.arch.cluster_size() != CLUSTER))
            P.pdl_launch_dependents()
            if cutlass.const_expr(self.trace_addr != 0):
                if tid == 0:
                    self.tr(0)
                    self.tr_val(30, P.smid())

            sm = SmemAllocator().allocate_tensor(Uint8, cute.make_layout(self.smem_bytes), 1024)
            base = Int32(sm.iterator.toint())
            misc = base + self.off_misc

            # Init barriers, TMEM, zero XSF & H BEFORE pdl_wait -> overlaps with routing!

            if cutlass.const_expr(self.early_fc1):
                # The 45 eight-byte barriers preceding M_TMEM are adjacent.
                # Use lanes 0..31 of warp 0 to initialize them in two batches.
                if warp == 0:
                    for j in cutlass.range_constexpr(2):
                        o = (lane + 32 * j) * 8
                        if o < M_TMEM:
                            cnt = Int32(1)
                            if ((o >= B_ACC1_EMPTY) & (o < B_SFH_READY)) | (
                                (o >= B_ACC2_EMPTY) & (o < B_PRECV)
                            ):
                                cnt = Int32(4)

                            if (o >= B_CONSUMED) & (o < B_PFREE):
                                cnt = Int32(4)
                            if o >= B_PFREE:
                                cnt = Int32(CLUSTER - 1)

                            P.mbarrier_init(misc + o, cnt)
                    if lane == 0:
                        P.mbarrier_init(base + self.off_xst_bar, 4)

                    P.fence_mbarrier_init_release_cluster()
            else:
                if tid == 0:
                    for s in cutlass.range_constexpr(RING):
                        P.mbarrier_init(misc + B_FULL + 8 * s, 1)
                        P.mbarrier_init(misc + B_EMPTY + 8 * s, 1)
                        P.mbarrier_init(misc + B_SFA_FULL + 8 * s, 1)
                    for s in cutlass.range_constexpr(X_SLOTS):
                        P.mbarrier_init(misc + B_XREADY + 8 * s, 1)
                        P.mbarrier_init(misc + B_XFREE + 8 * s, 1)
                        P.mbarrier_init(misc + B_SFX_READY + 8 * s, 1)
                    P.mbarrier_init(misc + B_SFX_FREE, 1)
                    for s in cutlass.range_constexpr(2):
                        P.mbarrier_init(misc + B_ACC1_FULL + 8 * s, 1)
                        P.mbarrier_init(misc + B_ACC1_EMPTY + 8 * s, 4)
                        P.mbarrier_init(misc + B_ACC2_FULL + 8 * s, 1)
                        P.mbarrier_init(misc + B_ACC2_EMPTY + 8 * s, 4)
                    for s in cutlass.range_constexpr(H_BUFS):
                        P.mbarrier_init(misc + B_HREADY + 8 * s, 4)
                        P.mbarrier_init(misc + B_SFH_READY + 8 * s, 1)
                    for s in cutlass.range_constexpr(RECV_BUFS):
                        P.mbarrier_init(misc + B_PRECV + 8 * s, 1)
                        P.mbarrier_init(misc + B_CONSUMED + 8 * s, 4)
                        P.mbarrier_init(misc + B_PFREE + 8 * s, CLUSTER - 1)
                    if cutlass.const_expr(self.fuse_quant):
                        P.mbarrier_init(base + self.off_xst_bar, 4)
                    P.fence_mbarrier_init_release_cluster()
            if warp == 1:
                P.tmem_alloc(misc + M_TMEM, 512)
            if warp == 8:
                zero = (Uint32(0), Uint32(0), Uint32(0), Uint32(0))
                if cutlass.const_expr(self.early_fc1):
                    for r in cutlass.range_constexpr(6, 8):
                        P.st_shared_v4(base + OFF_X + lane * 128 + r * 16, zero)
                for s in cutlass.range_constexpr(X_SLOTS):
                    xsf_base = base + OFF_X + s * X_SLOT_STRIDE + X_BYTES
                    for i in cutlass.range(lane, XSF_BYTES // 16, 32, unroll=1):
                        P.st_shared_v4(xsf_base + 16 * i, zero)
            if (warp >= 2) & (warp <= 5):
                zero = (Uint32(0), Uint32(0), Uint32(0), Uint32(0))
                et = tid - 64
                for i in cutlass.range(et, H_BUFS * H_BUF // 16, 128, unroll=1):
                    P.st_shared_v4(base + OFF_H + 16 * i, zero)

            P.tc_fence_before()
            cute.arch.sync_threads()
            P.tc_fence_after()
            if cutlass.const_expr(self.early):
                # mbarrier inits are fenced (release.cluster) above: arrive now, wait after pack, so
                # the cluster round trip overlaps griddepcontrol.wait + routing + pack.
                if tid == 0:
                    P.prefetch_tensormap(tmap.get_ptr().toint())
                cute.arch.cluster_arrive_relaxed(aligned=True)
            if cutlass.const_expr(self.trace_addr != 0):
                if tid == 0:
                    self.tr(1)

            # Fused quantization: issue this thread's BF16 loads now so they fly during pack
            # (H43 xpre: before griddepcontrol.wait, and quantize/stage them before it too).
            if cutlass.const_expr(self.early_fc1):
                if (warp >= 2) & (warp <= 5):
                    xq = []
                    gsv = P.ld_cg_f32(x_sf)
                    for sidx in cutlass.range_constexpr(3):
                        b = tid - 64 + 128 * sidx
                        src = x_fp4 + Int64((b >> 6) * HIDDEN + crank * K_CTA + (b & 63) * 16) * 2
                        xq.append((P.ld_cg_v4_u32(src), P.ld_cg_v4_u32(src + 16), Int32(1), b))
                    self.stage_quant(xq, gsv, base, crank, tid - 64, lane)
            else:
                xq = []
                gsv = Float32(0.0)
                if cutlass.const_expr(self.xpre):
                    et_q = tid - 64
                    isq = Int32((warp >= 2) & (warp <= 5))
                    gsv = P.ld_cg_f32_pred(x_sf, isq)
                    nq = rows * (K_CTA // 16)
                    for sidx in cutlass.range_constexpr(XST_BLOCKS_PER_THREAD):
                        b = et_q + 128 * sidx
                        ok = isq & Int32(b < nq) & Int32(rows <= XST_ROWS)
                        src = x_fp4 + Int64((b >> 6) * HIDDEN + crank * K_CTA + (b & 63) * 16) * 2
                        lo = P.ld_cg_v4_u32_pred(src, ok)
                        hi = P.ld_cg_v4_u32_pred(src + 16, ok)
                        xq.append((lo, hi, ok, b))
                    if (warp >= 2) & (warp <= 5):
                        self.stage_quant(xq, gsv, base, crank, tid - 64, lane)

            P.pdl_wait()
            if cutlass.const_expr(self.trace_addr != 0):
                if tid == 0:
                    self.tr(2)
            if cutlass.const_expr(self.fuse_quant and not self.xpre):
                et_q = tid - 64
                isq = Int32((warp >= 2) & (warp <= 5))
                gsv = P.ld_cg_f32_pred(x_sf, isq)
                nq = rows * (K_CTA // 16)
                for sidx in cutlass.range_constexpr(XST_BLOCKS_PER_THREAD):
                    b = et_q + 128 * sidx
                    ok = isq & Int32(b < nq) & Int32(rows <= XST_ROWS)
                    src = x_fp4 + Int64((b >> 6) * HIDDEN + crank * K_CTA + (b & 63) * 16) * 2
                    lo = P.ld_cg_v4_u32_pred(src, ok)
                    hi = P.ld_cg_v4_u32_pred(src + 16, ok)
                    xq.append((lo, hi, ok, b))
            if cutlass.const_expr(self.fast_pack):
                if cutlass.const_expr(self.early_fc1):
                    P.trap_if(Int32((rows != 6) | (nclusters > 64)))
                else:
                    P.trap_if(Int32(rows > FP_MAX_ROWS))
                if warp == 0:
                    if cutlass.const_expr(self.early_fc1):
                        self.pack_h54_m6(ids, topw, base, misc, cl, nclusters, lane)
                    else:
                        self.warp_pack(ids, topw, rows, base, misc, cl, nclusters, lane)
                    if cutlass.const_expr(self.trace_addr != 0):
                        if tid == 0:
                            self.tr(3)
                    cute.arch.barrier_arrive(barrier_id=FP_BAR, number_of_threads=THREADS)
                else:
                    if cutlass.const_expr(self.early_fc1):
                        # Warp 7 is idle until pack completes. After the PDL wait it can fetch
                        # unit 0 directly from row 0 in parallel with warp 0 packing the routes.
                        # Clusters whose first tile comes from row 0 issue early. The rest
                        # defer both chunks to the ordinary producer after the pack barrier.
                        issue = tid == 7 * 32
                        if cutlass.const_expr(self.inter == 256):
                            issue = issue & (cl < TOP_K * self.q_groups)
                        if issue:
                            e0 = P.ld_cg_s32(ids + Int64(cl // self.q_groups) * 4)
                            q0 = cl % self.q_groups
                            policy = P.l2_policy("evict_first")
                            for c in cutlass.range_constexpr(FC1_CHUNKS):
                                bar = misc + B_FULL + 8 * c
                                P.mbarrier_arrive_expect_tx(bar, BIG)
                                self.fc1_chunk(
                                    tmap.get_ptr().toint(), sf13, base + OFF_RING + c * BIG,
                                    e0, q0, crank, c, bar, policy,
                                )
                            # Row-zero expert IDs are already final when the router releases us.
                            next_block = cl + nclusters
                            if next_block < TOP_K * self.q_groups:
                                e1 = P.ld_cg_s32(ids + Int64(next_block // self.q_groups) * 4)
                                q1 = next_block % self.q_groups
                                for c in cutlass.range_constexpr(2):
                                    bar = misc + B_FULL + 8 * (FC1_CHUNKS + c)
                                    P.mbarrier_arrive_expect_tx(bar, BIG)
                                    self.fc1_chunk(
                                        tmap.get_ptr().toint(), sf13, base + OFF_RING + (2 + c) * BIG,
                                        e1, q1, crank, c, bar, policy,
                                    )
                            if cutlass.const_expr(self.trace_addr != 0):
                                self.tr(5)
                    if cutlass.const_expr(self.fuse_quant and not self.xpre):
                        if (warp >= 2) & (warp <= 5):
                            self.stage_quant(xq, gsv, base, crank, tid - 64, lane)
                    cute.arch.barrier(barrier_id=FP_BAR, number_of_threads=THREADS)
                if cutlass.const_expr(not self.early):
                    cute.arch.cluster_arrive_relaxed(aligned=True)
                # warp 0 (TMA producer, local SMEM / mbarriers only) defers its cluster wait
                if warp != 0:
                    cute.arch.cluster_wait()
                if cutlass.const_expr(self.trace_addr != 0):
                    if tid == 64:
                        self.tr(4)
            else:
                if cutlass.const_expr(self.fused_route):
                    self.route_in_smem(ids, topw, rscale, rows, base, warp, lane)
                self.pack_in_smem(ids, topw, rows, base, misc, cl, nclusters, tid, warp, lane)
                if cutlass.const_expr(self.trace_addr != 0):
                    if tid == 0:
                        self.tr(3)

                if cutlass.const_expr(not self.early):
                    cute.arch.cluster_arrive_relaxed(aligned=True)
                cute.arch.cluster_wait()
                if cutlass.const_expr(self.trace_addr != 0):
                    if tid == 0:
                        self.tr(4)

            tm = Int32(P.ld_shared_u32(misc + M_TMEM))
            nblocks = Int32(P.ld_shared_u32(misc + M_NBLOCKS))
            nunits = Int32(P.ld_shared_u32(misc + M_NUNITS))

            if warp == 0:
                self.producer_warp(
                    tmap.get_ptr().toint(),
                    sf13,
                    fc2pack,
                    base,
                    misc,
                    crank,
                    cl,
                    nclusters,
                    nunits,
                    lane,
                )
                if cutlass.const_expr(self.fast_pack):
                    cute.arch.cluster_wait()
            elif warp == 1:
                self.mma_warp(base, misc, tm, nunits)
            elif (warp >= 2) & (warp <= 5):
                if cutlass.const_expr(self.fuse_quant and not self.fast_pack):
                    self.stage_quant(xq, gsv, base, crank, tid - 64, lane)
                self.epilogue_warps(
                    g1a,
                    g2a,
                    gs2,
                    out_fp32,
                    base,
                    misc,
                    tm,
                    crank,
                    cl,
                    nclusters,
                    nblocks,
                    nunits,
                    tid - 64,
                    lane,
                )
            elif warp == 6:
                if cutlass.const_expr(self.early_fc1):
                    self.weight_sf_warp(base, misc, tm, nunits)
                else:
                    self.sf_warp(base, misc, tm, nunits)
            elif warp == 7:
                self.release_warp(base, misc, crank, cl, nclusters, nblocks, lane)
            elif (warp == 8) & self.early_fc1:
                if cutlass.const_expr(self.inter == 256):
                    # Repeated routes can leave entire clusters idle. Do not enqueue
                    # an asynchronous X scale copy without a matching MMA consumer.
                    if nunits > 0:
                        self.activation_sf_warp(base, misc, tm, nunits)
                else:
                    self.activation_sf_warp(base, misc, tm, nunits)
            elif (warp == 8) & (not self.early_fc1):
                self.x_gather_warp(
                    x_fp4, x_sf, base, misc, crank, cl, nclusters, nblocks, lane
                )

            P.tc_fence_before()
            cute.arch.sync_threads()
            P.tc_fence_after()
            if cutlass.const_expr(self.trace_addr != 0):
                if tid == 0:
                    self.tr(12)
                    self.tr_val(31, nunits)
            if warp == 1:
                P.tmem_free(tm, 512)
            if cutlass.const_expr(not (self.h127 & 32)):
                cute.arch.cluster_arrive(aligned=True)
                cute.arch.cluster_wait()
            if cutlass.const_expr(self.trace_addr != 0):
                if tid == 0:
                    self.tr(13)
    elif agentx.TP16_C1:
        @cute.kernel
        def kernel(
            self,
            tmap: cutlass.GridConstant[TensorMap],
            x_fp4: Int64,
            x_sf: Int64,
            ids: Int64,
            topw: Int64,
            g1a: Int64,
            g2a: Int64,
            gs2: Int64,
            rscale: Float32,
            rows: Int32,
            out_fp32: Int64,
            sf13: Int64,
            fc2pack: Int64,
            nclusters: Int32,
        ):
            tid, _, _ = cute.arch.thread_idx()
            block, _, _ = cute.arch.block_idx()
            warp = tid >> 5
            lane = tid & 31
            crank = Int32(cute.arch.block_idx_in_cluster())
            cl = block // CLUSTER
            P.trap_if(Int32(cute.arch.cluster_size() != CLUSTER))
            P.pdl_launch_dependents()
            if cutlass.const_expr(self.trace_addr != 0):
                if tid == 0:
                    self.tr(0)
                    self.tr_val(30, P.smid())

            sm = SmemAllocator().allocate_tensor(Uint8, cute.make_layout(self.smem_bytes), 1024)
            base = Int32(sm.iterator.toint())
            misc = base + self.off_misc

            # Init barriers, TMEM, zero XSF & H BEFORE pdl_wait -> overlaps with routing!

            if cutlass.const_expr(self.early_fc1):
                # The 45 eight-byte barriers preceding M_TMEM are adjacent.
                # Use lanes 0..31 of warp 0 to initialize them in two batches.
                if warp == 0:
                    for j in cutlass.range_constexpr(2):
                        o = (lane + 32 * j) * 8
                        if o < M_TMEM:
                            cnt = Int32(1)
                            if ((o >= B_ACC1_EMPTY) & (o < B_SFH_READY)) | (
                                (o >= B_ACC2_EMPTY) & (o < B_PRECV)
                            ):
                                cnt = Int32(4)

                            # Skip counts for unused B_CONSUMED and B_PFREE.
                            if cutlass.const_expr(not self.fixed_recv):
                                if (o >= B_CONSUMED) & (o < B_PFREE):
                                    cnt = Int32(4)
                                if o >= B_PFREE:
                                    cnt = Int32(CLUSTER - 1)

                            P.mbarrier_init(misc + o, cnt)
                    if lane == 0:
                        P.mbarrier_init(base + self.off_xst_bar, 4)

                    P.fence_mbarrier_init_release_cluster()
            else:
                if tid == 0:
                    for s in cutlass.range_constexpr(RING):
                        P.mbarrier_init(misc + B_FULL + 8 * s, 1)
                        P.mbarrier_init(misc + B_EMPTY + 8 * s, 1)
                        P.mbarrier_init(misc + B_SFA_FULL + 8 * s, 1)
                    for s in cutlass.range_constexpr(X_SLOTS):
                        P.mbarrier_init(misc + B_XREADY + 8 * s, 1)
                        P.mbarrier_init(misc + B_XFREE + 8 * s, 1)
                        P.mbarrier_init(misc + B_SFX_READY + 8 * s, 1)
                    P.mbarrier_init(misc + B_SFX_FREE, 1)
                    for s in cutlass.range_constexpr(2):
                        P.mbarrier_init(misc + B_ACC1_FULL + 8 * s, 1)
                        P.mbarrier_init(misc + B_ACC1_EMPTY + 8 * s, 4)
                        P.mbarrier_init(misc + B_ACC2_FULL + 8 * s, 1)
                        P.mbarrier_init(misc + B_ACC2_EMPTY + 8 * s, 4)
                    for s in cutlass.range_constexpr(H_BUFS):
                        P.mbarrier_init(misc + B_HREADY + 8 * s, 4)
                        P.mbarrier_init(misc + B_SFH_READY + 8 * s, 1)
                    for s in cutlass.range_constexpr(RECV_BUFS):
                        P.mbarrier_init(misc + B_PRECV + 8 * s, 1)
                        P.mbarrier_init(misc + B_CONSUMED + 8 * s, 4)
                        P.mbarrier_init(misc + B_PFREE + 8 * s, CLUSTER - 1)
                    if cutlass.const_expr(self.fuse_quant):
                        P.mbarrier_init(base + self.off_xst_bar, 4)
                    P.fence_mbarrier_init_release_cluster()
            if warp == 1:
                P.tmem_alloc(misc + M_TMEM, 512)
            if warp == 8:
                zero = (Uint32(0), Uint32(0), Uint32(0), Uint32(0))
                if cutlass.const_expr(self.early_fc1):
                    for r in cutlass.range_constexpr(6, 8):
                        P.st_shared_v4(base + OFF_X + lane * 128 + r * 16, zero)
                for s in cutlass.range_constexpr(self.zero_slots):
                    xsf_base = base + OFF_X + s * X_SLOT_STRIDE + X_BYTES
                    for i in cutlass.range(lane, XSF_BYTES // 16, 32, unroll=1):
                        P.st_shared_v4(xsf_base + 16 * i, zero)
            if (warp >= 2) & (warp <= 5):
                zero = (Uint32(0), Uint32(0), Uint32(0), Uint32(0))
                et = tid - 64
                for i in cutlass.range(et, H_BUFS * H_BUF // 16, 128, unroll=1):
                    P.st_shared_v4(base + self.off_h + 16 * i, zero)

            P.tc_fence_before()
            cute.arch.sync_threads()
            P.tc_fence_after()
            if cutlass.const_expr(self.early):
                # mbarrier inits are fenced (release.cluster) above: arrive now, wait after pack, so
                # the cluster round trip overlaps griddepcontrol.wait + routing + pack.
                if tid == 0:
                    P.prefetch_tensormap(tmap.get_ptr().toint())
                cute.arch.cluster_arrive_relaxed(aligned=True)
            if cutlass.const_expr(self.trace_addr != 0):
                if tid == 0:
                    self.tr(1)

            if cutlass.const_expr(self.early_fc1 and self.inter == 128):
                # Check the fixed-width contract before any six-row reads.
                P.trap_if(Int32((rows != 6) | (nclusters < 32) | (nclusters > 64)))

            # Fused quantization: issue this thread's BF16 loads now so they fly during pack
            # (H43 xpre: before griddepcontrol.wait, and quantize/stage them before it too).
            if cutlass.const_expr(self.early_fc1):
                if (warp >= 2) & (warp <= 5):
                    xq = []
                    gsv = P.ld_cg_f32(x_sf)
                    for sidx in cutlass.range_constexpr(3):
                        b = tid - 64 + 128 * sidx
                        src = x_fp4 + Int64((b >> 6) * HIDDEN + crank * K_CTA + (b & 63) * 16) * 2
                        xq.append((P.ld_cg_v4_u32(src), P.ld_cg_v4_u32(src + 16), Int32(1), b))
                    self.stage_quant(xq, gsv, base, crank, tid - 64, lane)
            else:
                xq = []
                gsv = Float32(0.0)
                if cutlass.const_expr(self.xpre):
                    et_q = tid - 64
                    isq = Int32((warp >= 2) & (warp <= 5))
                    gsv = P.ld_cg_f32_pred(x_sf, isq)
                    nq = rows * (K_CTA // 16)
                    for sidx in cutlass.range_constexpr(XST_BLOCKS_PER_THREAD):
                        b = et_q + 128 * sidx
                        ok = isq & Int32(b < nq) & Int32(rows <= XST_ROWS)
                        src = x_fp4 + Int64((b >> 6) * HIDDEN + crank * K_CTA + (b & 63) * 16) * 2
                        lo = P.ld_cg_v4_u32_pred(src, ok)
                        hi = P.ld_cg_v4_u32_pred(src + 16, ok)
                        xq.append((lo, hi, ok, b))
                    if (warp >= 2) & (warp <= 5):
                        self.stage_quant(xq, gsv, base, crank, tid - 64, lane)

            P.pdl_wait()
            if cutlass.const_expr(self.trace_addr != 0):
                if tid == 0:
                    self.tr(2)
            if cutlass.const_expr(self.fuse_quant and not self.xpre):
                et_q = tid - 64
                isq = Int32((warp >= 2) & (warp <= 5))
                gsv = P.ld_cg_f32_pred(x_sf, isq)
                nq = rows * (K_CTA // 16)
                for sidx in cutlass.range_constexpr(XST_BLOCKS_PER_THREAD):
                    b = et_q + 128 * sidx
                    ok = isq & Int32(b < nq) & Int32(rows <= XST_ROWS)
                    src = x_fp4 + Int64((b >> 6) * HIDDEN + crank * K_CTA + (b & 63) * 16) * 2
                    lo = P.ld_cg_v4_u32_pred(src, ok)
                    hi = P.ld_cg_v4_u32_pred(src + 16, ok)
                    xq.append((lo, hi, ok, b))
            if cutlass.const_expr(self.fast_pack):
                if cutlass.const_expr(self.early_fc1):
                    if cutlass.const_expr(self.inter != 128):
                        P.trap_if(Int32((rows != 6) | (nclusters > 64)))
                else:
                    P.trap_if(Int32(rows > FP_MAX_ROWS))
                if warp == 0:
                    if cutlass.const_expr(self.early_fc1):
                        self.pack_h54_m6(ids, topw, base, misc, cl, nclusters, lane)
                    else:
                        self.warp_pack(ids, topw, rows, base, misc, cl, nclusters, lane)
                    if cutlass.const_expr(self.trace_addr != 0):
                        if tid == 0:
                            self.tr(3)
                    cute.arch.barrier_arrive(barrier_id=FP_BAR, number_of_threads=THREADS)
                else:
                    if cutlass.const_expr(self.early_fc1):
                        if cutlass.const_expr(self.inter == 128):
                            if warp == 7:
                                # All four CTAs see the same two ordered tile IDs.
                                # This warp can populate up to four FC1 ring slots
                                # while warp 0 packs routes for all six input rows.
                                pick = P.ld_cg_s32(ids + Int64(lane) * 4)
                                # The first eight expert slots are exactly row zero
                                # because its top eight IDs are distinct. Their issuing
                                # lanes can start before warp-wide deduplication.
                                if cutlass.const_expr(self.tp16_pipeline):
                                    if cl < TOP_K * self.q_groups:
                                        if lane == cl // self.q_groups:
                                            policy = P.l2_policy("evict_first")
                                            for c in cutlass.range_constexpr(FC1_CHUNKS):
                                                bar = misc + B_FULL + 8 * c
                                                P.mbarrier_arrive_expect_tx(bar, self.fc1_wait)
                                                self.fc1_chunk(
                                                    tmap.get_ptr().toint(), sf13, base + OFF_RING + c * BIG,
                                                    pick, cl % self.q_groups, crank, c, bar, policy,
                                                )
                                peers = P.match_any_sync(pick)
                                below = (Uint32(1) << Uint32(lane)) - Uint32(1)
                                leader = (peers & below) == 0
                                mask = Uint32(cute.arch.vote_ballot_sync(leader))
                                ordinal = P.popc(mask & below)
                                policy = P.l2_policy("evict_first")
                                for j in cutlass.range_constexpr(2):
                                    block_j = cl + j * nclusters
                                    tile = block_j // self.q_groups
                                    quarter = block_j % self.q_groups
                                    if cutlass.const_expr(self.tp16_pipeline):
                                        # One issuing lane per unique expert. Warp 0
                                        # still skips the same prefix of ring slots.
                                        take = leader & (ordinal == tile)
                                        if cutlass.const_expr(j == 0):
                                            take = take & (cl >= TOP_K * self.q_groups)
                                        expert = pick
                                    else:
                                        hit = Uint32(cute.arch.vote_ballot_sync(leader & (ordinal == tile)))
                                        idx = P.popc((hit & (Uint32(0) - hit)) - Uint32(1))
                                        expert = cute.arch.shuffle_sync(pick, idx & 31)
                                        take = (lane == 0) & (hit != 0)
                                    if take:
                                        for c in cutlass.range_constexpr(FC1_CHUNKS):
                                            slot = j * FC1_CHUNKS + c
                                            bar = misc + B_FULL + 8 * slot
                                            P.mbarrier_arrive_expect_tx(bar, self.fc1_wait)
                                            self.fc1_chunk(
                                                tmap.get_ptr().toint(), sf13, base + OFF_RING + slot * BIG,
                                                expert, quarter, crank, c, bar, policy,
                                            )
                                if cutlass.const_expr(self.trace_addr != 0):
                                    if lane == 0:
                                        self.tr(5)
                        else:
                            # Warp 7 is idle until pack completes. After the PDL wait it can fetch
                            # unit 0 directly from row 0 in parallel with warp 0 packing the routes.
                            # All clusters start in tiles 0..7. This warp fills the first ring slots
                            # on phase 0. Warp 0 skips those slots and honors the normal EMPTY waits.
                            if tid == 7 * 32:
                                e0 = P.ld_cg_s32(ids + Int64(cl // self.q_groups) * 4)
                                q0 = cl % self.q_groups
                                policy = P.l2_policy("evict_first")
                                for c in cutlass.range_constexpr(FC1_CHUNKS):
                                    bar = misc + B_FULL + 8 * c
                                    P.mbarrier_arrive_expect_tx(bar, self.fc1_wait)
                                    self.fc1_chunk(
                                        tmap.get_ptr().toint(), sf13, base + OFF_RING + c * BIG,
                                        e0, q0, crank, c, bar, policy,
                                    )
                                # Row-zero expert IDs are already final when the router releases us.
                                next_block = cl + nclusters
                                if next_block < TOP_K * self.q_groups:
                                    e1 = P.ld_cg_s32(ids + Int64(next_block // self.q_groups) * 4)
                                    q1 = next_block % self.q_groups
                                    for c in cutlass.range_constexpr(2):
                                        bar = misc + B_FULL + 8 * (FC1_CHUNKS + c)
                                        P.mbarrier_arrive_expect_tx(bar, self.fc1_wait)
                                        self.fc1_chunk(
                                            tmap.get_ptr().toint(), sf13, base + OFF_RING + (2 + c) * BIG,
                                            e1, q1, crank, c, bar, policy,
                                        )
                                if cutlass.const_expr(self.trace_addr != 0):
                                    self.tr(5)
                    if cutlass.const_expr(self.fuse_quant and not self.xpre):
                        if (warp >= 2) & (warp <= 5):
                            self.stage_quant(xq, gsv, base, crank, tid - 64, lane)
                    cute.arch.barrier(barrier_id=FP_BAR, number_of_threads=THREADS)
                if cutlass.const_expr(not self.early):
                    cute.arch.cluster_arrive_relaxed(aligned=True)
                # warp 0 (TMA producer, local SMEM / mbarriers only) defers its cluster wait
                if warp != 0:
                    cute.arch.cluster_wait()
                if cutlass.const_expr(self.trace_addr != 0):
                    if tid == 64:
                        self.tr(4)
            else:
                if cutlass.const_expr(self.fused_route):
                    self.route_in_smem(ids, topw, rscale, rows, base, warp, lane)
                self.pack_in_smem(ids, topw, rows, base, misc, cl, nclusters, tid, warp, lane)
                if cutlass.const_expr(self.trace_addr != 0):
                    if tid == 0:
                        self.tr(3)

                if cutlass.const_expr(not self.early):
                    cute.arch.cluster_arrive_relaxed(aligned=True)
                cute.arch.cluster_wait()
                if cutlass.const_expr(self.trace_addr != 0):
                    if tid == 0:
                        self.tr(4)

            tm = Int32(P.ld_shared_u32(misc + M_TMEM))
            nblocks = Int32(P.ld_shared_u32(misc + M_NBLOCKS))
            nunits = Int32(P.ld_shared_u32(misc + M_NUNITS))

            if warp == 0:
                self.producer_warp(
                    tmap.get_ptr().toint(),
                    sf13,
                    fc2pack,
                    base,
                    misc,
                    crank,
                    cl,
                    nclusters,
                    nunits,
                    lane,
                )
                if cutlass.const_expr(self.fast_pack):
                    cute.arch.cluster_wait()
            elif warp == 1:
                self.mma_warp(base, misc, tm, nunits)
            elif (warp >= 2) & (warp <= 5):
                if cutlass.const_expr(self.fuse_quant and not self.fast_pack):
                    self.stage_quant(xq, gsv, base, crank, tid - 64, lane)
                self.epilogue_warps(
                    g1a,
                    g2a,
                    gs2,
                    out_fp32,
                    base,
                    misc,
                    tm,
                    crank,
                    cl,
                    nclusters,
                    nblocks,
                    nunits,
                    tid - 64,
                    lane,
                )
            elif warp == 6:
                if cutlass.const_expr(self.early_fc1):
                    self.weight_sf_warp(base, misc, tm, nunits)
                else:
                    self.sf_warp(base, misc, tm, nunits)
            elif warp == 7:
                if cutlass.const_expr(not self.fixed_recv):
                    self.release_warp(base, misc, crank, cl, nclusters, nblocks, lane)
            elif (warp == 8) & self.early_fc1:
                if cutlass.const_expr(self.inter == 128):
                    # Repeated routes can leave entire clusters idle. Do not enqueue
                    # an asynchronous X scale copy without a matching MMA consumer.
                    if nunits > 0:
                        self.activation_sf_warp(base, misc, tm, nunits)
                else:
                    self.activation_sf_warp(base, misc, tm, nunits)
            elif (warp == 8) & (not self.early_fc1):
                self.x_gather_warp(
                    x_fp4, x_sf, base, misc, crank, cl, nclusters, nblocks, lane
                )

            P.tc_fence_before()
            cute.arch.sync_threads()
            P.tc_fence_after()
            if cutlass.const_expr(self.trace_addr != 0):
                if tid == 0:
                    self.tr(12)
                    self.tr_val(31, nunits)
            if warp == 1:
                P.tmem_free(tm, 512)
            if cutlass.const_expr(not (self.h127 & 32)):
                cute.arch.cluster_arrive(aligned=True)
                cute.arch.cluster_wait()
            if cutlass.const_expr(self.trace_addr != 0):
                if tid == 0:
                    self.tr(13)
    else:
        @cute.kernel
        def kernel(
            self,
            tmap: cutlass.GridConstant[TensorMap],
            x_fp4: Int64,
            x_sf: Int64,
            ids: Int64,
            topw: Int64,
            g1a: Int64,
            g2a: Int64,
            gs2: Int64,
            rscale: Float32,
            rows: Int32,
            out_fp32: Int64,
            sf13: Int64,
            fc2pack: Int64,
            nclusters: Int32,
        ):
            tid, _, _ = cute.arch.thread_idx()
            block, _, _ = cute.arch.block_idx()
            warp = tid >> 5
            lane = tid & 31
            crank = Int32(cute.arch.block_idx_in_cluster())
            cl = block // CLUSTER
            P.trap_if(Int32(cute.arch.cluster_size() != CLUSTER))
            P.pdl_launch_dependents()
            if cutlass.const_expr(self.trace_addr != 0):
                if tid == 0:
                    self.tr(0)
                    self.tr_val(30, P.smid())

            sm = SmemAllocator().allocate_tensor(Uint8, cute.make_layout(self.smem_bytes), 1024)
            base = Int32(sm.iterator.toint())
            misc = base + self.off_misc

            # Init barriers, TMEM, zero XSF & H BEFORE pdl_wait -> overlaps with routing!
            if tid == 0:
                for s in cutlass.range_constexpr(RING):
                    P.mbarrier_init(misc + B_FULL + 8 * s, 1)
                    P.mbarrier_init(misc + B_EMPTY + 8 * s, 1)
                    P.mbarrier_init(misc + B_SFA_FULL + 8 * s, 1)
                for s in cutlass.range_constexpr(X_SLOTS):
                    P.mbarrier_init(misc + B_XREADY + 8 * s, 1)
                    P.mbarrier_init(misc + B_XFREE + 8 * s, 1)
                    P.mbarrier_init(misc + B_SFX_READY + 8 * s, 1)
                P.mbarrier_init(misc + B_SFX_FREE, 1)
                for s in cutlass.range_constexpr(2):
                    P.mbarrier_init(misc + B_ACC1_FULL + 8 * s, 1)
                    P.mbarrier_init(misc + B_ACC1_EMPTY + 8 * s, 4)
                    P.mbarrier_init(misc + B_ACC2_FULL + 8 * s, 1)
                    P.mbarrier_init(misc + B_ACC2_EMPTY + 8 * s, 4)
                for s in cutlass.range_constexpr(H_BUFS):
                    P.mbarrier_init(misc + B_HREADY + 8 * s, 4)
                    P.mbarrier_init(misc + B_SFH_READY + 8 * s, 1)
                for s in cutlass.range_constexpr(RECV_BUFS):
                    P.mbarrier_init(misc + B_PRECV + 8 * s, 1)
                    P.mbarrier_init(misc + B_CONSUMED + 8 * s, 4)
                    P.mbarrier_init(misc + B_PFREE + 8 * s, CLUSTER - 1)
                if cutlass.const_expr(self.fuse_quant):
                    P.mbarrier_init(base + self.off_xst_bar, 4)
                P.fence_mbarrier_init_release_cluster()
            if warp == 1:
                P.tmem_alloc(misc + M_TMEM, 512)
            if warp == 8:
                zero = (Uint32(0), Uint32(0), Uint32(0), Uint32(0))
                for s in cutlass.range_constexpr(X_SLOTS):
                    xsf_base = base + OFF_X + s * X_SLOT_STRIDE + X_BYTES
                    for i in cutlass.range(lane, XSF_BYTES // 16, 32, unroll=1):
                        P.st_shared_v4(xsf_base + 16 * i, zero)
            if (warp >= 2) & (warp <= 5):
                zero = (Uint32(0), Uint32(0), Uint32(0), Uint32(0))
                et = tid - 64
                for i in cutlass.range(et, H_BUFS * H_BUF // 16, 128, unroll=1):
                    P.st_shared_v4(base + OFF_H + 16 * i, zero)

            P.tc_fence_before()
            cute.arch.sync_threads()
            P.tc_fence_after()
            if cutlass.const_expr(self.early):
                # mbarrier inits are fenced (release.cluster) above: arrive now, wait after pack, so
                # the cluster round trip overlaps griddepcontrol.wait + routing + pack.
                if tid == 0:
                    P.prefetch_tensormap(tmap.get_ptr().toint())
                cute.arch.cluster_arrive_relaxed(aligned=True)
            if cutlass.const_expr(self.trace_addr != 0):
                if tid == 0:
                    self.tr(1)

            # Fused quantization: issue this thread's BF16 loads now so they fly during pack
            # (H43 xpre: before griddepcontrol.wait, and quantize/stage them before it too).
            xq = []
            gsv = Float32(0.0)
            if cutlass.const_expr(self.xpre):
                et_q = tid - 64
                isq = Int32((warp >= 2) & (warp <= 5))
                gsv = P.ld_cg_f32_pred(x_sf, isq)
                nq = rows * (K_CTA // 16)
                for sidx in cutlass.range_constexpr(XST_BLOCKS_PER_THREAD):
                    b = et_q + 128 * sidx
                    ok = isq & Int32(b < nq) & Int32(rows <= XST_ROWS)
                    src = x_fp4 + Int64((b >> 6) * HIDDEN + crank * K_CTA + (b & 63) * 16) * 2
                    lo = P.ld_cg_v4_u32_pred(src, ok)
                    hi = P.ld_cg_v4_u32_pred(src + 16, ok)
                    xq.append((lo, hi, ok, b))
                if (warp >= 2) & (warp <= 5):
                    self.stage_quant(xq, gsv, base, crank, tid - 64, lane)

            P.pdl_wait()
            if cutlass.const_expr(self.trace_addr != 0):
                if tid == 0:
                    self.tr(2)
            if cutlass.const_expr(self.fuse_quant and not self.xpre):
                et_q = tid - 64
                isq = Int32((warp >= 2) & (warp <= 5))
                gsv = P.ld_cg_f32_pred(x_sf, isq)
                nq = rows * (K_CTA // 16)
                for sidx in cutlass.range_constexpr(XST_BLOCKS_PER_THREAD):
                    b = et_q + 128 * sidx
                    ok = isq & Int32(b < nq) & Int32(rows <= XST_ROWS)
                    src = x_fp4 + Int64((b >> 6) * HIDDEN + crank * K_CTA + (b & 63) * 16) * 2
                    lo = P.ld_cg_v4_u32_pred(src, ok)
                    hi = P.ld_cg_v4_u32_pred(src + 16, ok)
                    xq.append((lo, hi, ok, b))
            if cutlass.const_expr(self.fast_pack):
                if cutlass.const_expr(self.early_fc1):
                    P.trap_if(Int32((rows != 6) | (nclusters > TOP_K * self.q_groups)))
                else:
                    P.trap_if(Int32(rows > FP_MAX_ROWS))
                if warp == 0:
                    if cutlass.const_expr(self.early_fc1):
                        self.pack_h54_m6(ids, topw, base, misc, cl, nclusters, lane)
                    else:
                        self.warp_pack(ids, topw, rows, base, misc, cl, nclusters, lane)
                    if cutlass.const_expr(self.trace_addr != 0):
                        if tid == 0:
                            self.tr(3)
                    cute.arch.barrier_arrive(barrier_id=FP_BAR, number_of_threads=THREADS)
                else:
                    if cutlass.const_expr(self.early_fc1):
                        # Warp 7 is idle until pack completes. After the PDL wait it can fetch
                        # unit 0 directly from row 0 in parallel with warp 0 packing the routes.
                        # All clusters start in tiles 0..7. Only this thread fills ring slots 0,1
                        # on phase 0. Warp 0 starts at slot 2 and honors the normal EMPTY waits.
                        if tid == 7 * 32:
                            e0 = P.ld_cg_s32(ids + Int64(cl // self.q_groups) * 4)
                            q0 = cl % self.q_groups
                            policy = P.l2_policy("evict_first")
                            for c in cutlass.range_constexpr(FC1_CHUNKS):
                                bar = misc + B_FULL + 8 * c
                                P.mbarrier_arrive_expect_tx(bar, BIG)
                                self.fc1_chunk(
                                    tmap.get_ptr().toint(), sf13, base + OFF_RING + c * BIG,
                                    e0, q0, crank, c, bar, policy,
                                )
                            if cutlass.const_expr(self.trace_addr != 0):
                                self.tr(5)
                    if cutlass.const_expr(self.fuse_quant and not self.xpre):
                        if (warp >= 2) & (warp <= 5):
                            self.stage_quant(xq, gsv, base, crank, tid - 64, lane)
                    cute.arch.barrier(barrier_id=FP_BAR, number_of_threads=THREADS)
                if cutlass.const_expr(not self.early):
                    cute.arch.cluster_arrive_relaxed(aligned=True)
                # warp 0 (TMA producer, local SMEM / mbarriers only) defers its cluster wait
                if warp != 0:
                    cute.arch.cluster_wait()
                if cutlass.const_expr(self.trace_addr != 0):
                    if tid == 64:
                        self.tr(4)
            else:
                if cutlass.const_expr(self.fused_route):
                    self.route_in_smem(ids, topw, rscale, rows, base, warp, lane)
                if cutlass.const_expr(self.batch):
                    self.pack_scatter(
                        ids, topw, rows, base, misc, cl, nclusters, tid, warp, lane,
                        tmap.get_ptr().toint(), sf13, crank,
                    )
                else:
                    self.pack_in_smem(ids, topw, rows, base, misc, cl, nclusters, tid, warp, lane)
                if cutlass.const_expr(self.trace_addr != 0):
                    if tid == 0:
                        self.tr(3)

                if cutlass.const_expr(not self.early):
                    cute.arch.cluster_arrive_relaxed(aligned=True)
                cute.arch.cluster_wait()
                if cutlass.const_expr(self.trace_addr != 0):
                    if tid == 0:
                        self.tr(4)

            tm = Int32(P.ld_shared_u32(misc + M_TMEM))
            nblocks = Int32(P.ld_shared_u32(misc + M_NBLOCKS))
            nunits = Int32(P.ld_shared_u32(misc + M_NUNITS))

            if warp == 0:
                self.producer_warp(
                    tmap.get_ptr().toint(),
                    sf13,
                    fc2pack,
                    base,
                    misc,
                    crank,
                    cl,
                    nclusters,
                    nunits,
                    lane,
                )
                if cutlass.const_expr(self.fast_pack):
                    cute.arch.cluster_wait()
            elif warp == 1:
                self.mma_warp(base, misc, tm, nunits)
            elif (warp >= 2) & (warp <= 5):
                if cutlass.const_expr(self.fuse_quant and not self.fast_pack):
                    self.stage_quant(xq, gsv, base, crank, tid - 64, lane)
                self.epilogue_warps(
                    g1a,
                    g2a,
                    gs2,
                    out_fp32,
                    base,
                    misc,
                    tm,
                    crank,
                    cl,
                    nclusters,
                    nblocks,
                    nunits,
                    tid - 64,
                    lane,
                )
            elif warp == 6:
                self.sf_warp(base, misc, tm, nunits)
            elif warp == 7:
                self.release_warp(base, misc, crank, cl, nclusters, nblocks, lane)
            elif warp == 8:
                self.x_gather_warp(
                    x_fp4, x_sf, base, misc, crank, cl, nclusters, nblocks, lane
                )

            P.tc_fence_before()
            cute.arch.sync_threads()
            P.tc_fence_after()
            if cutlass.const_expr(self.trace_addr != 0):
                if tid == 0:
                    self.tr(12)
                    self.tr_val(31, nunits)
            if warp == 1:
                P.tmem_free(tm, 512)
            if cutlass.const_expr(not (self.h127 & 32)):
                cute.arch.cluster_arrive(aligned=True)
                cute.arch.cluster_wait()
            if cutlass.const_expr(self.trace_addr != 0):
                if tid == 0:
                    self.tr(13)


class Nvfp4MoeSmallM_H54M6(Nvfp4MoeSmallM_Flash):
    """Specialized engine for six prerouted H54 rows, valid distinct top-8 ids per row."""

    early_fc1 = True

    def __init__(self, *args, **kwargs):
        pipeline = kwargs.pop("tp16_pipeline", False)
        super().__init__(*args, **kwargs)
        if agentx.TP8_C1:
            if (
                self.inter not in (256, 512)
                or self.q_acc != 1
                or self.pre != FC1_CHUNKS
                or not self.xpre
                or self.early
                or self.depth != 3
                or self.bal
                or self.h127 not in (8, 40)
            ):
                raise ValueError("H54 early FC1 requires TP4 or TP8 q_acc=1, two FC1 chunks, XPRE, depth 3 and staged scales")
        elif agentx.TP16_C1:
            if (
                self.inter not in (128, 512)
                or self.q_acc != 1
                or self.pre != FC1_CHUNKS
                or not self.xpre
                or self.early
                or self.depth != 3
                or self.bal
                or self.h127 not in (8, 40)
            ):
                raise ValueError("H54 early FC1 requires TP4 or TP16 q_acc=1, two FC1 chunks, XPRE, depth 3 and staged scales")
        else:
            if (
                self.inter != 512
                or self.q_acc != 1
                or self.pre != FC1_CHUNKS
                or not self.xpre
                or self.early
                or self.depth != 3
                or self.bal
                or self.h127 not in (8, 40)
            ):
                raise ValueError("H54 early FC1 requires TP4 q_acc=1, two FC1 chunks, XPRE, depth 3 and staged scales")

        if pipeline:
            if not (
                agentx.TP16_C1 and self.inter == 128 and self.fixed_recv and self.h127 == 40
                and self.fast_pack and self.fuse_quant and not self.fused_route
            ):
                raise ValueError("The H54 pipeline requires the TP16 C1 fixed-receive M6 specialization")
            # H54 stages X once. Neither XREADY nor XFREE participates in
            # this schedule, leaving four one-arrival barriers for scale data.
            assert B_XREADY + RING * 8 == B_SFX_FREE
            self.tp16_pipeline = True
            self.fc1_wait = 32768


class Fp32ZeroToBf16:
    """Standalone PDL finalizer: reads out_fp32[M, 4096], rounds to BF16 out[M, 4096],
    optionally adds BF16 shared_out, and zeroes out_fp32 in-place (zero cudaMemset!)."""

    def __init__(self, add_shared: bool = False):
        self.add_shared = bool(add_shared)

    @cute.jit
    def __call__(
        self,
        out_fp32: Int64,
        shared_bf16: Int64,
        out_bf16: Int64,
        rows: Int32,
        stream: cuda.CUstream,
    ):
        # 4 CTAs/row x 256 threads x 4 elems = 4096 cols/row
        self.kernel(out_fp32, shared_bf16, out_bf16, rows).launch(
            grid=[rows * 4, 1, 1],
            block=[256, 1, 1],
            max_number_threads=[256, 1, 1],
            stream=stream,
            use_pdl=True,
        )

    @cute.kernel
    def kernel(
        self,
        out_fp32: Int64,
        shared_bf16: Int64,
        out_bf16: Int64,
        rows: Int32,
    ):
        P.pdl_launch_dependents()
        P.pdl_wait()
        tid, _, _ = cute.arch.thread_idx()
        bid, _, _ = cute.arch.block_idx()
        vec_idx = bid * 256 + tid  # 4 elems per thread
        if vec_idx < rows * (HIDDEN // 4):
            f32_addr = out_fp32 + Int64(vec_idx) * 16
            bf16_addr = out_bf16 + Int64(vec_idx) * 8
            v0, v1, v2, v3 = P.ld_cg_v4_f32(f32_addr)
            P.st_global_v4_u32(f32_addr, (Uint32(0), Uint32(0), Uint32(0), Uint32(0)))
            if cutlass.const_expr(self.add_shared):
                s01, s23 = P.ld_cg_v2_u32(shared_bf16 + Int64(vec_idx) * 8)
                a0, a1 = P.bf16x2_unpack(s01)
                a2, a3 = P.bf16x2_unpack(s23)
                v0 = P.add_f32(v0, a0)
                v1 = P.add_f32(v1, a1)
                v2 = P.add_f32(v2, a2)
                v3 = P.add_f32(v3, a3)
            p0 = P.cvt_rn_bf16x2_f32(v0, v1)
            p1 = P.cvt_rn_bf16x2_f32(v2, v3)
            P.st_global_v2_u32(bf16_addr, p0, p1)
