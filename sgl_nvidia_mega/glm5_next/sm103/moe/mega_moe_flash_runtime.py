# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""SGLang Runtime Integration for `Nvfp4MoeSmallM_Flash` (GLM-5.3-Flash SM103 NVFP4 MoE)."""

from __future__ import annotations

from sgl_nvidia_mega import agentx

import dataclasses
import logging
import os
import types
from typing import Callable, Dict, Optional, Tuple

import torch
from sglang.srt.layers.layer_boundary.output import DeferredFinalize

from . import weights as W
from .constants import (
    HIDDEN,
    MAX_ROWS,
    MOE_FLASH_FUSED_ROUTE_MAX_M,
    MOE_FLASH_FUSED_ROUTE_MAX_M_ENV,
    MOE_FLASH_MAX_M,
    NUM_EXPERTS,
    ROUTED_SCALE,
    SWIGLU_LIMIT,
    TOP_K,
)

# The SGLang names this module reads (test/unit/test_contract.py pins them).
SGLANG_READS = {
    "srt/layers/layer_boundary/output.py": ("DeferredFinalize",),
    "srt/layers/moe/moe_runner/flashinfer_trtllm.py": (
        "align_fp4_moe_weights_for_flashinfer_trtllm",
        "quantize_hidden_states_fp4",
    ),
    "srt/batch_invariant_ops/__init__.py": ("is_batch_invariant_mode_enabled",),
    "srt/layers/moe/topk.py": (
        "TopKOutputFormat",
        "BYPASSED",
        "STANDARD",
        "PACKED",
        "output_format",
        "topk_config",
        "num_expert_group",
        "correction_bias",
    ),
}

logger = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True)
class PreparedMoeLayer:
    """Packed SM103 MoE metadata stored outside SGLang layer modules."""

    fc2_records: torch.Tensor
    w2_input_scale_quant: torch.Tensor
    inter: int
    swiglu_limit: float


_RUNTIME: Optional[MegaMoeFlashRuntime] = None
_LAYOUT_VERIFIED: set[int] = set()
_PREPARED_EXPERTS: dict[int, PreparedMoeLayer] = {}


MOE_FLASH_MAX_M_ENV = "SGLANG_NVIDIA_MEGA_MOE_FLASH_MAX_M"


def mega_nvfp4_moe_max_m() -> int:
    """moe_flash dispatch ceiling: MOE_FLASH_MAX_M (16) unless SGLANG_NVIDIA_MEGA_MOE_FLASH_MAX_M
    raises it (clamped to [1, MAX_ROWS = 32]: the engine's pack, tile tables, ids/weights and
    out_fp32 buffers all hold 32 rows; oneshot_ar_mhc serves M <= 32). H17: TP4 MTP-5 B=3 verify
    is 18 rows, which otherwise hands back to SGLang's MoE."""
    raw = os.environ.get(MOE_FLASH_MAX_M_ENV, "").strip()
    if not raw:
        return MOE_FLASH_MAX_M
    return max(1, min(int(raw), MAX_ROWS))


def fused_route_max_m() -> int:
    """Largest M routed in-kernel (``route_in_smem``) instead of by ``MoeRouteTop8_Flash``.

    Read once per runtime (at construction) so CUDA-graph capture and replay agree. Both paths run
    the same ``top8_rows_288`` and the same routing PTX on the same FP32/BF16 inputs, so they
    select the same experts with bit-identical weights (see ``launch_moe_to_fp32``)."""
    raw = os.environ.get(MOE_FLASH_FUSED_ROUTE_MAX_M_ENV, "")
    if not raw.strip():
        return MOE_FLASH_FUSED_ROUTE_MAX_M
    try:
        val = int(raw)
    except ValueError as exc:
        raise ValueError(
            f"{MOE_FLASH_FUSED_ROUTE_MAX_M_ENV} must be an integer, got {raw!r}"
        ) from exc
    return max(0, min(val, MAX_ROWS))


MOE_FQ_ENV = "SGLANG_NVIDIA_MEGA_MOE_FUSED_INPUT_QUANT"
MOE_EARLY_ENV = "SGLANG_NVIDIA_MEGA_MOE_EARLY"
MOE_FQ_MAX_M = 8  # engine staging rows (engine_flash.XST_ROWS)
# opt/moe-pack (default off): warp-0 fast pack + early producer for pre-routed engines at M <= 8
# (MOE_FP=1), and light-cluster ring depth for last-round balance (MOE_BAL = 1 auto | 2 | 3).
MOE_FP_ENV = "SGLANG_NVIDIA_MEGA_MOE_FAST_PACK"
MOE_BAL_ENV = "SGLANG_NVIDIA_MEGA_MOE_BAL"
MOE_DEPTH_ENV = "SGLANG_NVIDIA_MEGA_MOE_RING_DEPTH"  # ring depth of every cluster: 0 (4) | 2 | 3
MOE_FP_MAX_M = 8  # engine_flash.FP_MAX_ROWS
# H43 (default off): FQ x loads + NVFP4 staging before griddepcontrol.wait on the pre-routed FQ+FP engine;
# the standalone route kernel then triggers its dependents only after its own wait (x complete).
MOE_XPRE_ENV = "SGLANG_NVIDIA_MEGA_MOE_QUANT_BEFORE_WAIT"
MOE_EARLY_FC1_ENV = "SGLANG_NVIDIA_MEGAKERNEL_GLM5_NEXT_MOE_EARLY_FC1"
# H54 measurement only (eager servers): compare every fused router+route call with the stock path
_H54_CHECK = os.environ.get("SGLANG_NVIDIA_MEGAKERNEL_ROUTER_FUSED_CHECK", "").strip() == "1"


def _env_choice(name: str, allowed: Tuple[int, ...]) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return 0
    val = int(raw)
    if val not in allowed:
        raise ValueError(f"{name} must be one of {allowed}, got {raw!r}")
    return val


def _env_flag(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in ("1", "true", "yes", "on")


# H17 measurement only (default off; it adds ~5 small kernels per MoE layer, so never in a timed arm):
# SGLANG_NVIDIA_MEGA_MOE_UNION_STATS=1 accumulates, per verify/decode row count m, the routed-expert union
# (distinct experts), the engine tile count (sum over experts of ceil(rows/8)) and the number of experts with
# > 8 rows, on the device (CUDA-graph safe: static shapes), and a daemon thread on TP rank 0 logs them every
# SGLANG_NVIDIA_MEGA_MOE_UNION_STATS_S seconds ("MOE_UNION m=.. calls=.. union=.. tiles=.. over8=..").
MOE_UNION_STATS_ENV = "SGLANG_NVIDIA_MEGA_MOE_UNION_STATS"


class _UnionStats:
    def __init__(self, device: torch.device) -> None:
        import threading

        self.device = device
        # [m, (calls, union, tiles, over8, union^2)] for m = 0..32
        self.acc = torch.zeros((MAX_ROWS + 1, 5), dtype=torch.float64, device=device)
        self.ones = torch.ones((MAX_ROWS * TOP_K,), dtype=torch.int32, device=device)
        self.cnt = torch.zeros((NUM_EXPERTS,), dtype=torch.int32, device=device)
        self.period = float(os.environ.get(MOE_UNION_STATS_ENV + "_S", "15") or 15)
        self.rank0 = True
        try:
            import torch.distributed as dist

            self.rank0 = (not dist.is_initialized()) or dist.get_rank() == 0
        except Exception:  # noqa: BLE001
            pass
        if self.rank0:
            threading.Thread(target=self._loop, daemon=True, name="moe-union-stats").start()

    def record(self, ids: torch.Tensor, m: int) -> None:
        flat = ids[:m].reshape(-1).to(torch.int64)
        self.cnt.zero_()
        self.cnt.index_add_(0, flat, self.ones[: flat.numel()])
        c = self.cnt
        u = (c > 0).sum().to(torch.float64)
        t = ((c + 7) // 8).sum().to(torch.float64)
        o = (c > 8).sum().to(torch.float64)
        row = torch.stack([torch.ones_like(u), u, t, o, u * u])
        self.acc[m].add_(row)

    def _loop(self) -> None:
        import time

        torch.cuda.set_device(self.device)
        last = None
        while True:
            time.sleep(self.period)
            try:
                a = self.acc.cpu()
            except Exception as exc:  # noqa: BLE001
                logger.info("MOE_UNION read failed: %r", exc)
                continue
            if last is not None and torch.equal(a, last):
                continue
            last = a
            for m in range(1, MAX_ROWS + 1):
                n = float(a[m, 0])
                if n > 0:
                    mu = float(a[m, 1]) / n
                    sd = max(0.0, float(a[m, 4]) / n - mu * mu) ** 0.5
                    logger.info(
                        "MOE_UNION m=%d calls=%d union=%.2f sd=%.2f tiles=%.2f over8=%.3f",
                        m, int(n), mu, sd, float(a[m, 2]) / n, float(a[m, 3]) / n,
                    )


# H127 measurement only (default off; ~8 small kernels per MoE layer, never in a timed arm):
# SGLANG_NVIDIA_MEGA_MOE_UNION_DUMP=<dir> records, on EVERY rank, per MoE layer (in first-call order) and row count
# m <= 8: a histogram of the routed-expert union D (distinct experts of the m rows' top-8), and a 512-deep ring of the
# raw top-8 ids per call (rows padded with -1), on the device (CUDA-graph safe), and a daemon thread saves them every
# SGLANG_NVIDIA_MEGA_MOE_UNION_DUMP_S seconds (default 20) to <dir>/moe_union_r<rank>.pt.
MOE_UNION_DUMP_ENV = "SGLANG_NVIDIA_MEGA_MOE_UNION_DUMP"
_UD_L, _UD_M, _UD_D, _UD_R = 64, 9, 65, 512
_UD_TS = (0, 2, 3, 5, 6, 7, 8, 10, 11, 13, 31)


class _UnionDump:
    def __init__(self, device: torch.device, path: str) -> None:
        import threading

        self.device = device
        self.path = path
        self.hist = torch.zeros((_UD_L * _UD_M * _UD_D,), dtype=torch.float64, device=device)
        self.ring = torch.full((_UD_L * _UD_R, 8 * TOP_K), -1, dtype=torch.int32, device=device)
        self.ctr = torch.zeros((_UD_L,), dtype=torch.int64, device=device)
        self.ones = torch.ones((MAX_ROWS * TOP_K,), dtype=torch.int32, device=device)
        self.one64 = torch.ones((1,), dtype=torch.float64, device=device)
        self.cnt = torch.zeros((NUM_EXPERTS,), dtype=torch.int32, device=device)
        self.row = torch.full((8 * TOP_K,), -1, dtype=torch.int32, device=device)
        self.layers: Dict[int, Tuple[int, int]] = {}
        # SGLANG_NVIDIA_MEGA_MOE_UNION_DUMP_TRACE=1: the engines are compiled with the per-CTA globaltimer trace
        # (engine_flash trace_addr) into self.tbuf; after every engine call its slots _UD_TS are copied into a
        # 32-deep per-layer ring (in-server engine span = max(exit) - min(pdl_wait_done), per layer and call).
        self.trace = _env_flag(MOE_UNION_DUMP_ENV + "_TRACE")
        self.tbuf = torch.zeros((4 * 38 * 32,), dtype=torch.int64, device=device)
        self.tsl = torch.tensor(_UD_TS, dtype=torch.int64, device=device)
        self.tring = torch.zeros((_UD_L * 32, 4 * 38, len(_UD_TS)), dtype=torch.int64, device=device)
        self.period = float(os.environ.get(MOE_UNION_DUMP_ENV + "_S", "20") or 20)
        self.rank = 0
        try:
            import torch.distributed as dist

            if dist.is_initialized():
                self.rank = dist.get_rank()
        except Exception:  # noqa: BLE001
            pass
        os.makedirs(path, exist_ok=True)
        threading.Thread(target=self._loop, daemon=True, name="moe-union-dump").start()

    def record(self, ids: torch.Tensor, m: int, layer: object) -> None:
        if m > 8 or m < 1:
            return
        key = id(layer)
        if key not in self.layers:
            if len(self.layers) >= _UD_L:
                return
            self.layers[key] = (len(self.layers), int(getattr(layer, "layer_id", -1) or -1))
        li = self.layers[key][0]
        flat = ids[:m].reshape(-1)
        self.cnt.zero_()
        self.cnt.index_add_(0, flat.to(torch.int64), self.ones[: flat.numel()])
        u = (self.cnt > 0).sum()
        pos = (li * _UD_M + m) * _UD_D + u
        self.hist.index_add_(0, pos.view(1), self.one64)
        self.row.fill_(-1)
        self.row[: flat.numel()].copy_(flat.to(torch.int32))
        slot = self.ctr[li : li + 1] % _UD_R + li * _UD_R
        self.ring.index_copy_(0, slot, self.row.view(1, -1))
        self.ctr[li : li + 1].add_(1)

    def snap(self, layer: object, ncta: int) -> None:
        ent = self.layers.get(id(layer))
        if ent is None or not self.trace:
            return
        li = ent[0]
        slot = (self.ctr[li : li + 1] - 1) % 32 + li * 32
        t = self.tbuf.view(4 * 38, 32).index_select(1, self.tsl)
        self.tring.index_copy_(0, slot, t.view(1, 4 * 38, -1))

    def _loop(self) -> None:
        import time

        torch.cuda.set_device(self.device)
        last = None
        while True:
            time.sleep(self.period)
            try:
                c = self.ctr.cpu()
                if last is not None and torch.equal(c, last):
                    continue
                last = c
                out = {
                    "hist": self.hist.cpu().view(_UD_L, _UD_M, _UD_D),
                    "ring": self.ring.cpu().view(_UD_L, _UD_R, 8, TOP_K),
                    "ctr": c,
                    "layers": sorted(self.layers.values()),
                    "rank": self.rank,
                    "tring": self.tring.cpu().view(_UD_L, 32, 4 * 38, len(_UD_TS)) if self.trace else None,
                    "tslots": _UD_TS,
                    "time": time.time(),
                }
                tmp = os.path.join(self.path, f".moe_union_r{self.rank}.pt.tmp")
                torch.save(out, tmp)
                os.replace(tmp, os.path.join(self.path, f"moe_union_r{self.rank}.pt"))
            except Exception as exc:  # noqa: BLE001
                logger.info("MOE_UNION_DUMP failed: %r", exc)


def get_prepared_moe_layer(experts: object) -> Optional[PreparedMoeLayer]:
    return _PREPARED_EXPERTS.get(id(experts))


def register_prepared_moe_layer(experts: object, prepared: PreparedMoeLayer) -> None:
    _PREPARED_EXPERTS[id(experts)] = prepared


def clear_prepared_moe_layers() -> None:
    _PREPARED_EXPERTS.clear()


class MegaFp32DeferredFinalize(DeferredFinalize, frozen=True):
    """Zero-copy FP32 atomic buffer handoff from ``Nvfp4MoeSmallM_Flash`` to ``oneshot_ar_mhc``.

    The fused AR + mHC kernel reads ``out_fp32[:m]``, zeroes it in-place (avoiding
    ``cudaMemset``), adds ``gated_shared_output``, converts to BF16 in registers, and
    issues the 1-shot sentinel / ``MCAST_1SHOT`` AllReduce + mHC boundary. Any other
    reader falls back to ``finish()``, which runs ``Fp32ZeroToBf16`` (also zeroing
    ``out_fp32[:m]`` in-place) followed by the TP reduction.
    """

    out_fp32: torch.Tensor
    gated_shared_output: Optional[torch.Tensor]
    m: int
    finish: Callable[[], torch.Tensor]

    def complete(self) -> torch.Tensor:
        return self.finish()


if agentx.TP16_C1:
    def _pick_q_acc(inter: int, m: int) -> int:
        # SM103 q_acc split across intermediate_size_per_partition and token count M:
        #   TP16 (inter=128): opt-in, same q_acc split as TP8
        #   TP8 (inter=256):  q_acc=1 for M<=8, q_acc=2 for M>=9
        #   TP4 (inter=512):  q_acc=1 for M<=6, q_acc=2 for M>=7
        #   TP2 (inter=1024): q_acc=2 for all M<=16
        if inter in (128, 256):
            return 1 if m <= 8 else 2
        if inter == 512:
            return 1 if m <= 6 else 2
        return 2
else:
    def _pick_q_acc(inter: int, m: int) -> int:
        # SM103 q_acc split across intermediate_size_per_partition and token count M:
        #   TP8 (inter=256):  q_acc=1 for M<=8, q_acc=2 for M>=9
        #   TP4 (inter=512):  q_acc=1 for M<=6, q_acc=2 for M>=7
        #   TP2 (inter=1024): q_acc=2 for all M<=16
        if inter == 256:
            return 1 if m <= 8 else 2
        if inter == 512:
            return 1 if m <= 6 else 2
        return 2


def _verify_trtllm_layout_once(device: torch.device, inter: int) -> None:
    if inter in _LAYOUT_VERIFIED:
        return
    from sglang.srt.layers.moe.moe_runner.flashinfer_trtllm import (
        align_fp4_moe_weights_for_flashinfer_trtllm,
    )

    def _process_like_server(gate, up, gate_sf, up_sf, w2, w2_sf):
        e = gate.shape[0]
        f8 = torch.float8_e4m3fn

        def _param(t):
            return torch.nn.Parameter(t, requires_grad=False)

        dummy = torch.nn.Module()
        dummy.w13_weight = _param(torch.cat([up, gate], dim=1).contiguous())
        dummy.w2_weight = _param(w2.contiguous())
        dummy.w13_weight_scale = _param(
            torch.cat([up_sf, gate_sf], dim=1).view(f8).contiguous()
        )
        dummy.w2_weight_scale = _param(w2_sf.view(f8).contiguous())
        ones = torch.ones(e, dtype=torch.float32, device=gate.device)
        dummy.w2_input_scale_quant = _param(ones.clone())
        dummy.g1_alphas = _param(ones.clone())
        dummy.g1_alphas_up = _param(ones.clone())
        dummy.moe_runner_config = types.SimpleNamespace(
            is_gated=True, activation="silu"
        )
        align_fp4_moe_weights_for_flashinfer_trtllm(dummy)
        return (
            dummy.w13_weight.data,
            dummy.w13_weight_scale.data,
            dummy.w2_weight.data,
            dummy.w2_weight_scale.data,
        )

    nbytes = W.layout_self_test(_process_like_server, device, inter=inter, experts=3)
    _LAYOUT_VERIFIED.add(inter)
    logger.info(
        "Nvfp4MoeSmallM_Flash: layout_self_test PASS for inter=%d (%d bytes verified)",
        inter,
        nbytes,
    )


class MegaMoeFlashRuntime:
    """Singleton per-rank CuTe DSL kernel cache & static workspace for Nvfp4MoeSmallM_Flash."""

    def __init__(self, device: torch.device) -> None:
        import cutlass.utils

        self.device = device
        self.max_m = mega_nvfp4_moe_max_m()
        self.fused_route_max_m = min(fused_route_max_m(), self.max_m)
        # opt/moe-engine (default off; read once so capture and replay agree):
        #   MOE_FQ: NVFP4 input quantization fused into the engine for M <= 8 (FlashInfer-exact)
        #   MOE_EARLY: early cluster arrive + tensormap prefetch before griddepcontrol.wait
        self.fuse_quant = _env_flag(MOE_FQ_ENV)
        self.early = _env_flag(MOE_EARLY_ENV)
        self.fast_pack = _env_flag(MOE_FP_ENV)
        self.bal = _env_choice(MOE_BAL_ENV, (0, 1, 2, 3))
        self.depth = _env_choice(MOE_DEPTH_ENV, (0, 2, 3))
        self.xpre = _env_flag(MOE_XPRE_ENV) and self.fuse_quant and self.fast_pack
        # H127 engine bits (engine_flash h127): 8 PREG (per-unit g1/gs2/g2 SMEM table,
        # SGLANG_NVIDIA_MEGA_MOE_SMEM_EXPERT_SCALES=1), 32 NOEND (no trailing cluster barrier,
        # SGLANG_NVIDIA_MEGA_MOE_SKIP_EXIT_CLUSTER_BARRIER=1); default 0 = the served engine.
        self.h127 = (8 if _env_flag("SGLANG_NVIDIA_MEGA_MOE_SMEM_EXPERT_SCALES") else 0) | (
            32 if _env_flag("SGLANG_NVIDIA_MEGA_MOE_SKIP_EXIT_CLUSTER_BARRIER") else 0
        )
        dev_idx = (
            device.index if device.index is not None else torch.cuda.current_device()
        )
        self.nclusters = int(
            cutlass.utils.HardwareInfo(dev_idx).get_max_active_clusters(4)
        )
        if agentx.MULTI_NODE_C1:
            if agentx.TP8_C1:
                # Only the admitted SM103 H54 six-row specialization opts into
                # single-token transfers and staged scales. Use the measured exit
                # schedule locally unless the operator explicitly kept the barrier.
                # Its 48 distinct picks can span 384 units. At least two clusters
                # keep each scale table within 256 units. At most 64 clusters put
                # every TP4 first-wave transfer in the first eight expert tiles.
                # TP8 explicitly handles the remaining clusters, including empty ones.
                self.early_tp8 = _env_flag("SGLANG_NVIDIA_MEGAKERNEL_GLM5_NEXT_MOE_EARLY_TP8")
            else:
                # Only the admitted SM103 H54 six-row specialization opts into
                # single-token transfers and staged scales. Use the measured exit
                # schedule locally unless the operator explicitly kept the barrier.
                # Its 48 distinct picks can span 384 units. At least two clusters
                # keep each scale table within 256 units. At most 64 clusters put
                # every TP4 first-wave transfer in the first eight expert tiles.
                # TP16 explicitly handles the remaining clusters, including empty ones.
                self.early_tp16 = _env_flag("SGLANG_NVIDIA_MEGAKERNEL_GLM5_NEXT_MOE_EARLY_TP16")
        # Only the admitted SM103 H54 six-row specialization opts into
        # single-token transfers and staged scales. Use the measured exit
        # schedule locally unless the operator explicitly kept the barrier.
        # Its 48 distinct picks can span 384 units. At least two clusters
        # keep each scale table within 256 units. At most 64 clusters put
        # every first-wave transfer in the first eight expert tiles.
        scales = "SGLANG_NVIDIA_MEGA_MOE_SMEM_EXPERT_SCALES"
        skip = "SGLANG_NVIDIA_MEGA_MOE_SKIP_EXIT_CLUSTER_BARRIER"
        self.early_fc1 = (
            _env_flag(MOE_EARLY_FC1_ENV)
            and self.xpre
            and self.depth == 3
            and not self.early
            and not self.bal
            and 2 <= self.nclusters <= 64
            and (scales not in os.environ or _env_flag(scales))
            and torch.cuda.get_device_capability(device) == (10, 3)
        )
        self.early_fc1_h127 = 40 if skip not in os.environ or _env_flag(skip) else 8
        self.tp16_pipeline = (
            agentx.TP16_C1
            and self.early_fc1
            and self.early_tp16
            and self.early_fc1_h127 == 40
            and self.nclusters == 36
            and _env_flag("SGLANG_NVIDIA_MEGA_H54_PIPELINE_TP16")
        )
        # Only change the launch grid of the qualified M6 engine.
        # Floor of 32 clusters keeps the fixed receive schedule within three units.
        self.tp16_pipeline_clusters = (
            32
            if self.tp16_pipeline and _env_flag("SGLANG_NVIDIA_MEGA_H54_PIPELINE_TP16_GRID32")
            else self.nclusters
        )
        if not agentx.C1:
            # At 32 or more clusters, 256 tiles * four groups per tile
            # need at most 32 groups or 64 units per cluster.
            self.batch_experts = (
                _env_flag("SGLANG_NVIDIA_MEGAKERNEL_GLM5_NEXT_MOE_TP4_BATCH")
                and self.depth == 3
                and not self.early
                and not self.bal
                and 32 <= self.nclusters <= 64
                and scales not in os.environ
                and skip not in os.environ
                and torch.cuda.get_device_capability(device) == (10, 3)
            )
        # Static FP32 atomic accumulation buffer (ALWAYS zeroed in-place by consumer!)
        self.out_fp32 = torch.zeros((32, HIDDEN), dtype=torch.float32, device=device)
        self.ids_buf = torch.empty((32, TOP_K), dtype=torch.int32, device=device)
        self.wts_buf = torch.empty((32, TOP_K), dtype=torch.float32, device=device)

        self.union_stats = _UnionStats(device) if _env_flag(MOE_UNION_STATS_ENV) else None
        _ud = os.environ.get(MOE_UNION_DUMP_ENV, "").strip()
        self.union_dump = _UnionDump(device, _ud) if _ud else None
        # H54 (default off): router GEMM + top-8 route in one launch (router_route.py), built and
        # bitwise-checked in precompile_for_inter; None when off or declined.
        from .router_route import router_fused_enabled, router_fused_fork_after

        self.router_fused_requested = router_fused_enabled()
        self.router_fused_fork_after = router_fused_fork_after()
        self.router_fused = None
        self._engine_cache: Dict[Tuple, object] = {}
        self._route_cache: Dict[Tuple[bool, bool], object] = {}
        self._fin_cache: Dict[bool, object] = {}
        if not agentx.C1:
            self._quant_route = None
            self._gate_quant_12 = None
            if (
                _env_flag("SGLANG_NVIDIA_MEGAKERNEL_GLM_NEXT_QUANT_ROUTE")
                and self.max_m > MOE_FQ_MAX_M
                and not _env_flag("FLASHINFER_NVFP4_4OVER6")
                and not _env_flag("FLASHINFER_DISABLE_FP4_QUANT_FAST_MATH")
                and self.union_stats is None
                and self.union_dump is None
                and torch.cuda.get_device_capability(device) == (10, 3)
            ):
                from .quant_route import QuantRoute

                # Like ids_buf/wts_buf these are reused on the routed stream.
                self._quant_route = QuantRoute.build(device)
                self._x_fp4 = torch.empty((MAX_ROWS, HIDDEN // 2), dtype=torch.uint8, device=device)
                self._x_sf = torch.empty((MAX_ROWS, HIDDEN // 16), dtype=torch.uint8, device=device)
                logger.info("SM103 NVFP4 quantization and top-8 routing ready for 9..%d rows", self.max_m)

    def _get_route(self, logits_bf16: bool, bias_bf16: bool, trigger_after_wait: bool = False):
        key = (bool(logits_bf16), bool(bias_bf16), bool(trigger_after_wait))
        fn = self._route_cache.get(key)
        if fn is None:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError(
                    f"Nvfp4MoeSmallM_Flash: route kernel {key} not precompiled before capture"
                )
            import cutlass.cute as cute
            from cutlass import Float32, Int32, Int64
            from cutlass.cute.runtime import make_fake_stream

            from .routing import MoeRouteTop8_Flash

            z = Int64(0)
            fn = cute.compile(
                MoeRouteTop8_Flash(
                    max_rows=32,
                    multi_cta=True,
                    logits_bf16=key[0],
                    bias_bf16=key[1],
                    trigger_after_wait=key[2],
                ),
                z,
                z,
                Float32(1.0),
                z,
                z,
                Int32(8),
                make_fake_stream(),
            )
            self._route_cache[key] = fn
        return fn

    def _get_fin(self, add_shared: bool):
        key = bool(add_shared)
        fn = self._fin_cache.get(key)
        if fn is None:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError(
                    f"Nvfp4MoeSmallM_Flash: finalizer add_shared={key} not precompiled before capture"
                )
            import cutlass.cute as cute
            from cutlass import Int32, Int64
            from cutlass.cute.runtime import make_fake_stream

            from .engine_flash import Fp32ZeroToBf16

            z = Int64(0)
            fn = cute.compile(
                Fp32ZeroToBf16(add_shared=key),
                z,
                z,
                z,
                Int32(8),
                make_fake_stream(),
            )
            self._fin_cache[key] = fn
        return fn

    def _get_engine(
        self,
        inter: int,
        q_acc: int,
        swiglu_limit: float,
        fused_route: bool,
        logits_bf16: bool,
        bias_bf16: bool,
        fuse_quant: bool = False,
        early: Optional[bool] = None,
        fast_pack: bool = False,
        xpre: bool = False,
        early_fc1: bool = False,
    ):
        if early is None:
            early = self.early
        if fused_route:
            fast_pack = False
        xpre = bool(xpre) and bool(fuse_quant) and bool(fast_pack) and not fused_route
        if not agentx.C1:
            # Only the prequantized TP4 q_acc=2 key changes. This condition
            # is identical during precompile and graph capture.
            batch = (
                self.batch_experts and inter == 512 and q_acc == 2
                and not (early or early_fc1 or fast_pack or fuse_quant or fused_route)
            )
            key = (
                int(inter),
                int(q_acc),
                float(swiglu_limit),
                bool(fused_route),
                bool(logits_bf16) if fused_route else False,
                bool(bias_bf16) if fused_route else False,
                bool(fuse_quant),
                bool(early),
                bool(fast_pack),
                int(self.bal),
                int(self.depth),
                bool(xpre),
                self.early_fc1_h127 if early_fc1 else (40 if batch else int(self.h127)),
                bool(early_fc1),
            )
        else:
            key = (
                int(inter),
                int(q_acc),
                float(swiglu_limit),
                bool(fused_route),
                bool(logits_bf16) if fused_route else False,
                bool(bias_bf16) if fused_route else False,
                bool(fuse_quant),
                bool(early),
                bool(fast_pack),
                int(self.bal),
                int(self.depth),
                bool(xpre),
                self.early_fc1_h127 if early_fc1 else int(self.h127),
                bool(early_fc1),
            )
        fn = self._engine_cache.get(key)
        if fn is None:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError(
                    f"Nvfp4MoeSmallM_Flash: engine {key} not precompiled before capture"
                )
            import cutlass.cute as cute
            from cutlass import Float32, Int32, Int64
            from cutlass.cute.runtime import make_fake_stream

            from .engine_flash import Nvfp4MoeSmallM_Flash, Nvfp4MoeSmallM_H54M6

            z = Int64(0)
            engine = Nvfp4MoeSmallM_H54M6 if early_fc1 else Nvfp4MoeSmallM_Flash
            if not agentx.C1:
                fn = cute.compile(
                    engine(
                        inter=key[0],
                        q_acc=key[1],
                        swiglu_limit=key[2],
                        pre=2,
                        fused_route=key[3],
                        logits_bf16=key[4],
                        bias_bf16=key[5],
                        fuse_quant=key[6],
                        early=key[7],
                        fast_pack=key[8],
                        bal=key[9],
                        depth=key[10],
                        xpre=key[11],
                        h127=key[12],
                        batch_experts=batch,
                        trace_addr=(
                            self.union_dump.tbuf.data_ptr()
                            if (self.union_dump is not None and self.union_dump.trace)
                            else 0
                        ),
                    ),
                    z,
                    z,
                    z,
                    z,
                    z,
                    z,
                    z,
                    z,
                    Float32(1.0),
                    Int32(8),
                    z,
                    z,
                    z,
                    Int32(self.nclusters),
                    make_fake_stream(),
                )
            else:
                pipeline = self.tp16_pipeline and early_fc1 and inter == 128 and q_acc == 1
                fn = cute.compile(
                    engine(
                        **({"tp16_pipeline": True} if pipeline else {}),
                        inter=key[0],
                        q_acc=key[1],
                        swiglu_limit=key[2],
                        pre=2,
                        fused_route=key[3],
                        logits_bf16=key[4],
                        bias_bf16=key[5],
                        fuse_quant=key[6],
                        early=key[7],
                        fast_pack=key[8],
                        bal=key[9],
                        depth=key[10],
                        xpre=key[11],
                        h127=key[12],
                        trace_addr=(
                            self.union_dump.tbuf.data_ptr()
                            if (self.union_dump is not None and self.union_dump.trace)
                            else 0
                        ),
                    ),
                    z,
                    z,
                    z,
                    z,
                    z,
                    z,
                    z,
                    z,
                    Float32(1.0),
                    Int32(8),
                    z,
                    z,
                    z,
                    Int32(self.nclusters),
                    make_fake_stream(),
                )
                if pipeline:
                    logger.info(
                        "H54 TP16 direct row0 split scales compiled for M=6 (%d clusters, h127=%d)",
                        self.tp16_pipeline_clusters,
                        self.early_fc1_h127,
                    )
            self._engine_cache[key] = fn
        return fn

    def _early_fc1_serves(self, inter: int, m: int, xpre: bool) -> bool:
        # Only H54 guarantees valid distinct IDs on this internal buffer.
        if agentx.TP8_C1:
            return (
                self.early_fc1
                and (inter == 512 or (inter == 256 and self.early_tp8))
                and m == 6
                and xpre
                and not self.router_fused_fork_after
                and self.router_fused is not None
                and self.router_fused.min_rows <= m <= self.router_fused.max_rows
            )
        elif agentx.TP16_C1:
            return (
                self.early_fc1
                and (inter == 512 or (inter == 128 and self.early_tp16 and self.nclusters >= 32))
                and m == 6
                and xpre
                and not self.router_fused_fork_after
                and self.router_fused is not None
                and self.router_fused.min_rows <= m <= self.router_fused.max_rows
            )
        else:
            return (
                self.early_fc1
                and inter == 512
                and m == 6
                and xpre
                and not self.router_fused_fork_after
                and self.router_fused is not None
                and self.router_fused.min_rows <= m <= self.router_fused.max_rows
            )

    def precompile_for_inter(
        self,
        inter: int,
        swiglu_limit: float = SWIGLU_LIMIT,
        logits_bf16_modes: Tuple[bool, ...] = (False, True),
        bias_bf16_modes: Tuple[bool, ...] = (False, True),
    ) -> None:
        if agentx.TP16_C1:
            q_accs = (1, 2) if inter in (128, 256, 512) else (2,)
        else:
            q_accs = (1, 2) if inter in (256, 512) else (2,)
        if self.router_fused_requested and self.router_fused is None:
            self._build_router_fused()
        if self._early_fc1_serves(inter, 6, self.xpre):
            self._get_engine(
                inter, 1, swiglu_limit, False, False, False,
                fuse_quant=True, fast_pack=True, xpre=True, early_fc1=True,
            )
            if not getattr(self, "_early_fc1_logged", False):
                if agentx.MULTI_NODE_C1:
                    logger.info(
                        "H54 early FC1 enabled for TP%d M=6 (%d clusters, h127=%d)",
                        2048 // inter,
                        self.tp16_pipeline_clusters if inter == 128 else self.nclusters,
                        self.early_fc1_h127,
                    )
                else:
                    logger.info(
                        "H54 early FC1 enabled for TP4 M=6 (%d clusters, h127=%d)",
                        self.nclusters,
                        self.early_fc1_h127,
                    )
                self._early_fc1_logged = True
        # Finalizers (with and without shared add)
        self._get_fin(False)
        self._get_fin(True)
        # Non-fused engines (for 5 <= M <= 16 and pre-routed topk)
        for qa in q_accs:
            self._get_engine(inter, qa, swiglu_limit, False, False, False)
        if self.fast_pack:
            fp_qas = sorted({_pick_q_acc(inter, m) for m in range(1, MOE_FP_MAX_M + 1)})
            for qa in fp_qas:
                self._get_engine(inter, qa, swiglu_limit, False, False, False, False, None, True)
        if self.fuse_quant:
            fq_qas = sorted({_pick_q_acc(inter, m) for m in range(1, MOE_FQ_MAX_M + 1)})
            for qa in fq_qas:
                self._get_engine(inter, qa, swiglu_limit, False, False, False, True)
                if self.fast_pack:
                    self._get_engine(inter, qa, swiglu_limit, False, False, False, True, None, True)
                    if self.xpre:
                        self._get_engine(inter, qa, swiglu_limit, False, False, False, True, None, True, True)
        # Routing + fused_route=True engines (for M <= fused_route_max_m), one per q_acc the
        # fused range can pick (TP4: q_acc 1 for M <= 6, 2 above; TP8: 1 for M <= 8).
        fused_qas = sorted(
            {_pick_q_acc(inter, m) for m in range(1, self.fused_route_max_m + 1)}
        )
        for lb in logits_bf16_modes:
            for bb in bias_bf16_modes:
                self._get_route(lb, bb)
                if self.xpre:
                    self._get_route(lb, bb, True)
                for qa in fused_qas:
                    self._get_engine(inter, qa, swiglu_limit, True, lb, bb)
                    if self.fuse_quant:
                        self._get_engine(inter, qa, swiglu_limit, True, lb, bb, True)

    def _build_router_fused(self) -> None:
        """H54: build the fused router+route kernels and check them bitwise against tiny_gemm_bf16 +
        MoeRouteTop8_Flash on a random [288, 4096] router (the kernel takes the layer's weight as an
        argument, so one check covers every layer); decline (stay on the stock path) on any failure."""
        from .router_route import FusedRouterRoute, check, router_fused_max_m, stock_min_m

        why = ""
        fused = None
        try:
            from sglang.srt.runtime_context import get_exec

            if get_exec().deterministic.enable_deterministic_inference:
                why = "deterministic inference"
        except Exception:  # noqa: BLE001
            pass
        if not why:
            min_m = stock_min_m()
            if min_m is None:
                why = "SGLang's tiny_mma schedule for [288, 4096] is not (4 warps, cluster 8)"
            else:
                lo = max(min_m, self.fused_route_max_m + 1)
                hi = min(router_fused_max_m(), self.max_m)
                if lo > hi:
                    why = f"no M to serve ({lo}..{hi})"
                else:
                    try:
                        self._get_route(False, False)
                        fused = FusedRouterRoute(self.device, lo, hi)
                        g = torch.Generator(device=self.device).manual_seed(5454)
                        w = (torch.randn(288, HIDDEN, device=self.device, generator=g) * 0.02).bfloat16()
                        b = torch.randn(288, device=self.device, generator=g) * 0.01
                        why = check(fused, self, w, b, ROUTED_SCALE)
                    except Exception as exc:  # noqa: BLE001
                        why = f"build failed: {exc!r}"
        if why:
            logger.warning("H54 fused router+route declined: %s", why)
            self.router_fused_requested = False
            self.router_fused = None
            return
        self.router_fused = fused
        if not agentx.C1:
            if (
                os.environ.get("SGLANG_NVIDIA_MEGA_VERIFY_GATE_QUANT_12", "").strip() == "1"
                and fused.verify
                and self._quant_route is not None
                and self.max_m >= 12 > max(MOE_FQ_MAX_M, self.fused_route_max_m)
                and self.union_stats is None
                and self.union_dump is None
                and not _H54_CHECK
                and not self.router_fused_fork_after
            ):
                try:
                    from .gate_quant_12 import GateQuant12

                    gate12 = GateQuant12(self.device)
                    gate12.verify(self, w, b, ROUTED_SCALE)
                except Exception as exc:
                    logger.warning("GateQuant12 declined: %r", exc)
                else:
                    self._gate_quant_12 = gate12
                    logger.info("GateQuant12 enabled on SM103, bitwise check PASS")
        if _H54_CHECK:
            from .router_route import DeviceCheck

            self._h54_dev_check = DeviceCheck(self.device)
        logger.info(
            "H54 fused router+route active for M %d..%d (bitwise check vs tiny_gemm_bf16 + MoeRouteTop8_Flash PASS)",
            fused.min_rows,
            fused.max_rows,
        )
        if fused.verify:
            logger.info("H54 SM103 verification router enabled, M %d..%d", fused.min_rows, fused.max_rows)

    def router_fused_serves(self, gate, hidden_states: torch.Tensor, routing_bias) -> bool:
        f = self.router_fused
        if f is None or gate is None:
            return False
        if int(hidden_states.shape[0]) > self.max_m:
            return False
        w = getattr(gate, "weight", None)
        if not agentx.C1:
            return (
                w is not None
                and w.dtype == torch.bfloat16
                and tuple(w.shape) == (288, HIDDEN)
                and w.is_contiguous()
                and routing_bias is not None
                and routing_bias.dtype == torch.float32
                and routing_bias.is_contiguous()
                and routing_bias.numel() == 288
                and w.data_ptr() % 16 == 0
                and routing_bias.device == w.device == hidden_states.device == self.out_fp32.device
                and (
                    f.serves(gate, hidden_states)
                    or (
                        self._gate_quant_12 is not None
                        and routing_bias.shape == (288,)
                        and self._gate_quant_12.serves(gate, hidden_states)
                    )
                )
            )
        else:
            return (
                w is not None
                and w.dtype == torch.bfloat16
                and tuple(w.shape) == (288, HIDDEN)
                and w.is_contiguous()
                and routing_bias is not None
                and routing_bias.dtype == torch.float32
                and routing_bias.is_contiguous()
                and routing_bias.numel() == 288
                and w.data_ptr() % 16 == 0
                and routing_bias.device == w.device == hidden_states.device == self.out_fp32.device
                and f.serves(gate, hidden_states)
            )

    if not agentx.C1:
        def launch_router_fused(self, gate, hidden_states, routing_bias, routed_scaling_factor) -> None:
            """H54: ids/weights of every row into ids_buf/wts_buf (the pre-routed engine's inputs)."""
            self.router_fused(
                hidden_states,
                gate.weight,
                routing_bias,
                float(routed_scaling_factor),
                self.ids_buf,
                self.wts_buf,
                None,
                torch.cuda.current_stream(hidden_states.device).cuda_stream,
            )
            if _H54_CHECK:
                if getattr(self, "_h54_dev_check", None) is None:
                    from .router_route import DeviceCheck

                    self._h54_dev_check = DeviceCheck(self.device)
                self._h54_dev_check.run(
                    self, hidden_states, gate.weight, routing_bias, float(routed_scaling_factor), self.ids_buf, self.wts_buf
                )
    else:
        def launch_router_fused(
            self, gate, hidden_states, routing_bias, routed_scaling_factor, shared_experts=None
        ) -> None:
            """H54: ids/weights of every row into ids_buf/wts_buf (the pre-routed engine's inputs)."""
            self.router_fused(
                hidden_states,
                gate.weight,
                routing_bias,
                float(routed_scaling_factor),
                self.ids_buf,
                self.wts_buf,
                None,
                torch.cuda.current_stream(hidden_states.device).cuda_stream,
                shared_experts=shared_experts,
            )
            if _H54_CHECK:
                if getattr(self, "_h54_dev_check", None) is None:
                    from .router_route import DeviceCheck

                    self._h54_dev_check = DeviceCheck(self.device)
                self._h54_dev_check.run(
                    self, hidden_states, gate.weight, routing_bias, float(routed_scaling_factor), self.ids_buf, self.wts_buf
                )

    if not agentx.C1:
        def launch_moe_to_fp32(
            self,
            *,
            layer,
            hidden_states: torch.Tensor,
            router_logits: Optional[torch.Tensor],
            routing_bias: Optional[torch.Tensor],
            routed_scaling_factor: float,
            topk_ids: Optional[torch.Tensor] = None,
            topk_weights: Optional[torch.Tensor] = None,
            fused_gate=None,
        ) -> torch.Tensor:
            import cuda.bindings.driver as cuda
            from cutlass import Float32, Int32, Int64
            from sglang.srt.layers.moe.moe_runner.flashinfer_trtllm import (
                quantize_hidden_states_fp4,
            )

            prepared = get_prepared_moe_layer(layer)
            if prepared is None:
                raise RuntimeError(
                    "Nvfp4MoeSmallM_Flash layer is missing prepared SM103 metadata"
                )
            m = int(hidden_states.shape[0])
            inter = prepared.inter
            swiglu_limit = prepared.swiglu_limit
            qa = _pick_q_acc(inter, m)
            cstr = cuda.CUstream(
                torch.cuda.current_stream(hidden_states.device).cuda_stream
            )

            fq = (
                self.fuse_quant
                and m <= MOE_FQ_MAX_M
                and hidden_states.dtype == torch.bfloat16
            )
            # H54 selected this branch before the layer metadata was available.
            # Hand unsupported layer layouts back to the regular tiny GEMM path.
            gate12 = None
            if self._gate_quant_12 is not None and m == 12 and fused_gate is not None and fused_gate is not True:
                gs = layer.w13_input_scale_quant
                if (
                    inter == 512
                    and gs.dtype == torch.float32
                    and gs.is_contiguous()
                    and gs.device == hidden_states.device
                    and gs.numel() == 1
                    and topk_ids is None and topk_weights is None
                    and self.router_fused_serves(fused_gate, hidden_states, routing_bias)
                ):
                    gate12 = self._gate_quant_12
                else:
                    router_logits = fused_gate(hidden_states)
                    fused_gate = None
            # The H54/engine quantizers retain the small rows. Only fuse the
            # two standalone launches when both are actually needed.
            routed = (
                self._quant_route is not None
                and inter == 512
                and max(self.fused_route_max_m, MOE_FQ_MAX_M) < m <= self.max_m
                and fused_gate is None
                and hidden_states.device == self.out_fp32.device
                and self._quant_route.handback_reason(
                    hidden_states, layer.w13_input_scale_quant, router_logits,
                    routing_bias, topk_ids, topk_weights,
                ) is None
            )
            if gate12 is not None:
                gate12.run(
                    hidden_states, fused_gate.weight, routing_bias, routed_scaling_factor,
                    gs, self._x_fp4, self._x_sf, self.ids_buf, self.wts_buf,
                )
                routed = True
                x_ptr = Int64(self._x_fp4.data_ptr())
                xs_ptr = Int64(self._x_sf.data_ptr())
            elif routed:
                self._quant_route.run(
                    hidden_states, layer.w13_input_scale_quant, router_logits,
                    routing_bias, routed_scaling_factor, self._x_fp4, self._x_sf,
                    self.ids_buf, self.wts_buf,
                )
                x_ptr = Int64(self._x_fp4.data_ptr())
                xs_ptr = Int64(self._x_sf.data_ptr())
            elif fq:
                # The engine quantizes in-kernel with FlashInfer fp4_quantize's exact math
                # (sf_vec 16, E4M3 scales, linear layout, global scale = input_scale_quant[0]).
                x_bf16 = hidden_states.contiguous()
                gscale = layer.w13_input_scale_quant
                if gscale.dtype != torch.float32 or not gscale.is_contiguous():
                    gscale = gscale.float().contiguous()
                x_ptr = Int64(x_bf16.data_ptr())
                xs_ptr = Int64(gscale.data_ptr())
            else:
                # Quantize BF16 hidden_states -> linear-layout NVFP4 (exact FlashInfer TRT-LLM match)
                x_fp4, x_sf = quantize_hidden_states_fp4(
                    hidden_states, layer.w13_input_scale_quant
                )
                x_fp4_u8 = x_fp4.view(torch.uint8).contiguous()
                x_sf_u8 = x_sf.view(torch.uint8).contiguous()
                x_ptr = Int64(x_fp4_u8.data_ptr())
                xs_ptr = Int64(x_sf_u8.data_ptr())

            out_slice = self.out_fp32[:m]
            fp = self.fast_pack and m <= MOE_FP_MAX_M

            if routed:
                eng = self._get_engine(inter, qa, swiglu_limit, False, False, False)
                id_ptr = Int64(self.ids_buf.data_ptr())
                wt_ptr = Int64(self.wts_buf.data_ptr())
            elif topk_ids is not None and topk_weights is not None:
                ids_arg = topk_ids.to(torch.int32).contiguous()
                wts_arg = topk_weights.to(torch.float32)
                if routed_scaling_factor != 1.0:
                    wts_arg = wts_arg * float(routed_scaling_factor)
                wts_arg = wts_arg.contiguous()
                eng = self._get_engine(inter, qa, swiglu_limit, False, False, False, fq, None, fp)
                if self.union_stats is not None:
                    self.union_stats.record(ids_arg, m)
                if self.union_dump is not None:
                    self.union_dump.record(ids_arg, m, layer)
                id_ptr = Int64(ids_arg.data_ptr())
                wt_ptr = Int64(wts_arg.data_ptr())
            elif fused_gate is not None:
                # H54: router GEMM + top-8 in one launch (bitwise = tiny_gemm_bf16 + MoeRouteTop8_Flash);
                # it releases its dependents after its own wait, so the XPRE engine may read x early.
                # fused_gate=True: launch_router_fused already ran on this stream (before the shared fork).
                if fused_gate is not True:
                    self.launch_router_fused(
                        fused_gate, hidden_states, routing_bias, routed_scaling_factor
                    )
                xp = self.xpre and fq and fp
                eng = self._get_engine(
                    inter, qa, swiglu_limit, False, False, False, fq, None, fp, xp,
                    early_fc1=self._early_fc1_serves(inter, m, xp),
                )
                if self.union_stats is not None:
                    self.union_stats.record(self.ids_buf, m)
                if self.union_dump is not None:
                    self.union_dump.record(self.ids_buf, m, layer)
                id_ptr = Int64(self.ids_buf.data_ptr())
                wt_ptr = Int64(self.wts_buf.data_ptr())
            else:
                assert router_logits is not None and routing_bias is not None
                logits_c = router_logits.contiguous()
                bias_c = routing_bias.contiguous()
                lb = logits_c.dtype == torch.bfloat16
                bb = bias_c.dtype == torch.bfloat16
                if m <= self.fused_route_max_m:
                    # In-SMEM fused top-8 routing (zero routing launch!). Exact w.r.t. the standalone
                    # path below: both call routing.top8_rows_288 on the same logits/bias loads with
                    # the same routing_sigmoid / routing_key / routing_weight PTX; the standalone
                    # kernel's FP32 global round-trip of ids/weights is lossless, and pack_in_smem
                    # reads the same (ids, weights) pairs from SMEM instead of global memory.
                    eng = self._get_engine(inter, qa, swiglu_limit, True, lb, bb, fq)
                    id_ptr = Int64(logits_c.data_ptr())
                    wt_ptr = Int64(bias_c.data_ptr())
                else:
                    # PDL-overlapped standalone MoeRouteTop8_Flash
                    xp = self.xpre and fq and fp
                    r_fn = self._get_route(lb, bb, xp)
                    r_fn(
                        Int64(logits_c.data_ptr()),
                        Int64(bias_c.data_ptr()),
                        Float32(routed_scaling_factor),
                        Int64(self.ids_buf.data_ptr()),
                        Int64(self.wts_buf.data_ptr()),
                        Int32(m),
                        cstr,
                    )
                    eng = self._get_engine(inter, qa, swiglu_limit, False, False, False, fq, None, fp, xp)
                    if self.union_stats is not None:
                        self.union_stats.record(self.ids_buf, m)
                    if self.union_dump is not None:
                        self.union_dump.record(self.ids_buf, m, layer)
                    id_ptr = Int64(self.ids_buf.data_ptr())
                    wt_ptr = Int64(self.wts_buf.data_ptr())

            eng(
                Int64(layer.w13_weight.data.data_ptr()),
                x_ptr,
                xs_ptr,
                id_ptr,
                wt_ptr,
                Int64(layer.g1_alphas.data.data_ptr()),
                Int64(layer.g2_alphas.data.data_ptr()),
                Int64(prepared.w2_input_scale_quant.data_ptr()),
                Float32(routed_scaling_factor),
                Int32(m),
                Int64(out_slice.data_ptr()),
                Int64(layer.w13_weight_scale.data.data_ptr()),
                Int64(prepared.fc2_records.data_ptr()),
                Int32(self.nclusters),
                cstr,
            )
            if self.union_dump is not None:
                self.union_dump.snap(layer, 4 * self.nclusters)
            return out_slice
    else:
        def launch_moe_to_fp32(
            self,
            *,
            layer,
            hidden_states: torch.Tensor,
            router_logits: Optional[torch.Tensor],
            routing_bias: Optional[torch.Tensor],
            routed_scaling_factor: float,
            topk_ids: Optional[torch.Tensor] = None,
            topk_weights: Optional[torch.Tensor] = None,
            fused_gate=None,
            shared_experts=None,
        ) -> torch.Tensor:
            import cuda.bindings.driver as cuda
            from cutlass import Float32, Int32, Int64
            from sglang.srt.layers.moe.moe_runner.flashinfer_trtllm import (
                quantize_hidden_states_fp4,
            )

            prepared = get_prepared_moe_layer(layer)
            if prepared is None:
                raise RuntimeError(
                    "Nvfp4MoeSmallM_Flash layer is missing prepared SM103 metadata"
                )
            m = int(hidden_states.shape[0])
            inter = prepared.inter
            swiglu_limit = prepared.swiglu_limit
            qa = _pick_q_acc(inter, m)
            cstr = cuda.CUstream(
                torch.cuda.current_stream(hidden_states.device).cuda_stream
            )

            fq = (
                self.fuse_quant
                and m <= MOE_FQ_MAX_M
                and hidden_states.dtype == torch.bfloat16
            )
            if fq:
                # The engine quantizes in-kernel with FlashInfer fp4_quantize's exact math
                # (sf_vec 16, E4M3 scales, linear layout, global scale = input_scale_quant[0]).
                x_bf16 = hidden_states.contiguous()
                gscale = layer.w13_input_scale_quant
                if gscale.dtype != torch.float32 or not gscale.is_contiguous():
                    gscale = gscale.float().contiguous()
                x_ptr = Int64(x_bf16.data_ptr())
                xs_ptr = Int64(gscale.data_ptr())
            else:
                # Quantize BF16 hidden_states -> linear-layout NVFP4 (exact FlashInfer TRT-LLM match)
                x_fp4, x_sf = quantize_hidden_states_fp4(
                    hidden_states, layer.w13_input_scale_quant
                )
                x_fp4_u8 = x_fp4.view(torch.uint8).contiguous()
                x_sf_u8 = x_sf.view(torch.uint8).contiguous()
                x_ptr = Int64(x_fp4_u8.data_ptr())
                xs_ptr = Int64(x_sf_u8.data_ptr())

            out_slice = self.out_fp32[:m]
            fp = self.fast_pack and m <= MOE_FP_MAX_M
            early_fc1 = False
            launch_clusters = self.nclusters

            if topk_ids is not None and topk_weights is not None:
                ids_arg = topk_ids.to(torch.int32).contiguous()
                wts_arg = topk_weights.to(torch.float32)
                if routed_scaling_factor != 1.0:
                    wts_arg = wts_arg * float(routed_scaling_factor)
                wts_arg = wts_arg.contiguous()
                eng = self._get_engine(inter, qa, swiglu_limit, False, False, False, fq, None, fp)
                if self.union_stats is not None:
                    self.union_stats.record(ids_arg, m)
                if self.union_dump is not None:
                    self.union_dump.record(ids_arg, m, layer)
                id_ptr = Int64(ids_arg.data_ptr())
                wt_ptr = Int64(wts_arg.data_ptr())
            elif fused_gate is not None:
                # H54: router GEMM + top-8 in one launch (bitwise = tiny_gemm_bf16 + MoeRouteTop8_Flash);
                # it releases its dependents after its own wait, so the XPRE engine may read x early.
                # fused_gate=True: launch_router_fused already ran on this stream (before the shared fork).
                if fused_gate is not True:
                    self.launch_router_fused(
                        fused_gate, hidden_states, routing_bias, routed_scaling_factor,
                        shared_experts=shared_experts if inter == 2048 // agentx.C1_TP else None,
                    )
                xp = self.xpre and fq and fp
                early_fc1 = self._early_fc1_serves(inter, m, xp)
                if early_fc1 and inter == 128 and qa == 1:
                    launch_clusters = self.tp16_pipeline_clusters
                eng = self._get_engine(
                    inter, qa, swiglu_limit, False, False, False, fq, None, fp, xp,
                    early_fc1=early_fc1,
                )
                if early_fc1 and not getattr(self, "_h54_m6_dispatch_logged", False):
                    if agentx.TP4_C1:
                        logger.info("H54 TP4 M6 expert dispatch xdb_q6_pf4_sf (%d clusters, h127=%d)",
                                    launch_clusters, self.early_fc1_h127)
                    elif agentx.TP8_C1:
                        logger.info("H54 TP%d M6 expert dispatch %s (%d clusters, h127=%d)",
                                    2048 // inter, "xdb_q6_pf4_sf" if inter == 512 else "row0",
                                    launch_clusters, self.early_fc1_h127)
                    else:
                        logger.info("H54 TP%d M6 expert dispatch %s (%d clusters, h127=%d)",
                                    2048 // inter, "xdb_q6_pf4_sf" if inter == 512 else "i128_slotsdense",
                                    launch_clusters, self.early_fc1_h127)
                    self._h54_m6_dispatch_logged = True
                if self.union_stats is not None:
                    self.union_stats.record(self.ids_buf, m)
                if self.union_dump is not None:
                    self.union_dump.record(self.ids_buf, m, layer)
                id_ptr = Int64(self.ids_buf.data_ptr())
                wt_ptr = Int64(self.wts_buf.data_ptr())
            else:
                assert router_logits is not None and routing_bias is not None
                logits_c = router_logits.contiguous()
                bias_c = routing_bias.contiguous()
                lb = logits_c.dtype == torch.bfloat16
                bb = bias_c.dtype == torch.bfloat16
                if m <= self.fused_route_max_m:
                    # In-SMEM fused top-8 routing (zero routing launch!). Exact w.r.t. the standalone
                    # path below: both call routing.top8_rows_288 on the same logits/bias loads with
                    # the same routing_sigmoid / routing_key / routing_weight PTX; the standalone
                    # kernel's FP32 global round-trip of ids/weights is lossless, and pack_in_smem
                    # reads the same (ids, weights) pairs from SMEM instead of global memory.
                    eng = self._get_engine(inter, qa, swiglu_limit, True, lb, bb, fq)
                    id_ptr = Int64(logits_c.data_ptr())
                    wt_ptr = Int64(bias_c.data_ptr())
                else:
                    # PDL-overlapped standalone MoeRouteTop8_Flash
                    xp = self.xpre and fq and fp
                    r_fn = self._get_route(lb, bb, xp)
                    r_fn(
                        Int64(logits_c.data_ptr()),
                        Int64(bias_c.data_ptr()),
                        Float32(routed_scaling_factor),
                        Int64(self.ids_buf.data_ptr()),
                        Int64(self.wts_buf.data_ptr()),
                        Int32(m),
                        cstr,
                    )
                    eng = self._get_engine(inter, qa, swiglu_limit, False, False, False, fq, None, fp, xp)
                    if self.union_stats is not None:
                        self.union_stats.record(self.ids_buf, m)
                    if self.union_dump is not None:
                        self.union_dump.record(self.ids_buf, m, layer)
                    id_ptr = Int64(self.ids_buf.data_ptr())
                    wt_ptr = Int64(self.wts_buf.data_ptr())

            eng(
                Int64(layer.w13_weight.data.data_ptr()),
                x_ptr,
                xs_ptr,
                id_ptr,
                wt_ptr,
                Int64(layer.g1_alphas.data.data_ptr()),
                Int64(layer.g2_alphas.data.data_ptr()),
                Int64(prepared.w2_input_scale_quant.data_ptr()),
                Float32(routed_scaling_factor),
                Int32(m),
                Int64(out_slice.data_ptr()),
                Int64(layer.w13_weight_scale.data.data_ptr()),
                Int64(prepared.fc2_records.data_ptr()),
                Int32(launch_clusters),
                cstr,
            )
            if early_fc1:
                agentx.log_dispatch_once(
                    "h54_early_fc1", __file__, inter=inter, rows=m, qa=qa, clusters=launch_clusters,
                )
            if self.union_dump is not None:
                self.union_dump.snap(layer, 4 * launch_clusters)
            return out_slice

    def finalize_fp32_to_bf16(
        self,
        out_fp32: torch.Tensor,
        shared_output: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        import cuda.bindings.driver as cuda
        from cutlass import Int32, Int64

        m = int(out_fp32.shape[0])
        out_bf16 = torch.empty(
            (m, HIDDEN), dtype=torch.bfloat16, device=out_fp32.device
        )
        add_shared = shared_output is not None and shared_output.numel() > 0
        sh_ptr = (
            Int64(shared_output.contiguous().data_ptr()) if add_shared else Int64(0)
        )
        cstr = cuda.CUstream(torch.cuda.current_stream(out_fp32.device).cuda_stream)
        self._get_fin(add_shared)(
            Int64(out_fp32.data_ptr()),
            sh_ptr,
            Int64(out_bf16.data_ptr()),
            Int32(m),
            cstr,
        )
        return out_bf16


def get_mega_moe_flash_runtime(
    device: Optional[torch.device] = None,
) -> Optional[MegaMoeFlashRuntime]:
    global _RUNTIME
    if _RUNTIME is None:
        if not torch.cuda.is_available():
            return None
        major, minor = torch.cuda.get_device_capability()
        if (major, minor) < (10, 0):
            return None
        dev = device or torch.device("cuda", torch.cuda.current_device())
        _RUNTIME = MegaMoeFlashRuntime(dev)
    return _RUNTIME


def prepare_nvfp4_moe_layer(layer, quant_method) -> bool:
    """Pack FC2 records & precompile Nvfp4MoeSmallM_Flash for GLM-5.3-Flash MoE layers.

    Raises ``ValueError`` / ``RuntimeError`` on contract or preparation failures
    instead of silently falling back.
    """
    if get_prepared_moe_layer(layer) is not None:
        return True
    rc = getattr(layer, "moe_runner_config", None)
    if rc is None:
        raise ValueError("Nvfp4MoeSmallM_Flash requires layer.moe_runner_config")
    if not rc.is_gated or rc.activation != "silu":
        raise ValueError(
            f"Nvfp4MoeSmallM_Flash requires gated silu, got is_gated={rc.is_gated!r} "
            f"activation={rc.activation!r}"
        )
    raw_lim = getattr(rc, "gemm1_clamp_limit", None)
    if raw_lim is None:
        raw_lim = getattr(rc, "swiglu_limit", None)
    if raw_lim is None or abs(float(raw_lim) - SWIGLU_LIMIT) > 1e-6:
        raise ValueError(
            f"Nvfp4MoeSmallM_Flash requires swiglu_limit == {SWIGLU_LIMIT!r}, "
            f"got {raw_lim!r}"
        )
    swiglu_limit = float(raw_lim)

    if not torch.cuda.is_available():
        raise RuntimeError("Nvfp4MoeSmallM_Flash requires CUDA")
    major, minor = torch.cuda.get_device_capability()
    if (major, minor) < (10, 0):
        raise RuntimeError(
            f"Nvfp4MoeSmallM_Flash requires SM100+, got sm_{major}{minor}"
        )
    if not getattr(quant_method, "enable_flashinfer_trtllm_moe", False):
        raise ValueError("Nvfp4MoeSmallM_Flash requires enable_flashinfer_trtllm_moe")
    if getattr(quant_method.quant_config, "use_per_token_activation", False):
        raise ValueError("Nvfp4MoeSmallM_Flash does not support per-token activation")
    if int(getattr(layer, "num_experts", 0) or 0) != NUM_EXPERTS:
        raise ValueError(
            f"Nvfp4MoeSmallM_Flash requires {NUM_EXPERTS} experts, "
            f"got {getattr(layer, 'num_experts', None)!r}"
        )
    if int(getattr(layer, "num_local_experts", 0) or 0) != NUM_EXPERTS:
        raise ValueError(
            f"Nvfp4MoeSmallM_Flash requires {NUM_EXPERTS} local experts, "
            f"got {getattr(layer, 'num_local_experts', None)!r}"
        )
    if int(getattr(layer, "moe_ep_size", 1) or 1) != 1:
        raise ValueError(
            f"Nvfp4MoeSmallM_Flash requires moe_ep_size == 1, "
            f"got {getattr(layer, 'moe_ep_size', None)!r}"
        )
    if int(getattr(layer, "top_k", 0) or 0) != TOP_K:
        raise ValueError(
            f"Nvfp4MoeSmallM_Flash requires top_k == {TOP_K}, "
            f"got {getattr(layer, 'top_k', None)!r}"
        )
    if int(getattr(layer, "hidden_size", 0) or 0) != HIDDEN:
        raise ValueError(
            f"Nvfp4MoeSmallM_Flash requires hidden_size == {HIDDEN}, "
            f"got {getattr(layer, 'hidden_size', None)!r}"
        )
    padded_h = getattr(layer, "trtllm_padded_hidden_size", None)
    if padded_h is not None and int(padded_h) != HIDDEN:
        raise ValueError(
            f"Nvfp4MoeSmallM_Flash requires trtllm_padded_hidden_size == {HIDDEN}, "
            f"got {padded_h!r}"
        )
    inter = int(getattr(layer, "intermediate_size_per_partition", 0) or 0)
    if agentx.TP16_C1:
        allow_i128 = inter == 128 and _env_flag("SGLANG_NVIDIA_MEGAKERNEL_GLM5_NEXT_MOE_EARLY_TP16")
        if not allow_i128 and inter not in (256, 512, 1024):
            raise ValueError(
                f"Nvfp4MoeSmallM_Flash requires intermediate_size_per_partition in "
                f"(256, 512, 1024), got {inter}"
            )
    else:
        if inter not in (256, 512, 1024):
            raise ValueError(
                f"Nvfp4MoeSmallM_Flash requires intermediate_size_per_partition in "
                f"(256, 512, 1024), got {inter}"
            )

    w2_in_q = getattr(layer, "w2_input_scale_quant", None)
    if w2_in_q is None:
        raise ValueError("Nvfp4MoeSmallM_Flash requires layer.w2_input_scale_quant")
    if w2_in_q.numel() == 1:
        w2_in_q_vec = (
            w2_in_q.detach().to(torch.float32).expand(NUM_EXPERTS).contiguous()
        )
    elif w2_in_q.numel() == NUM_EXPERTS:
        w2_in_q_vec = w2_in_q.detach().to(torch.float32).contiguous()
    else:
        raise ValueError(
            f"Nvfp4MoeSmallM_Flash requires w2_input_scale_quant numel in "
            f"(1, {NUM_EXPERTS}), got {w2_in_q.numel()}"
        )
    if hasattr(layer, "g1_alphas_up") and not torch.equal(
        layer.g1_alphas.data, layer.g1_alphas_up.data
    ):
        raise ValueError("Nvfp4MoeSmallM_Flash requires g1_alphas == g1_alphas_up")

    dev = layer.w2_weight.device
    _verify_trtllm_layout_once(dev, inter)
    fc2_records = W.fc2_records(
        layer.w2_weight.data, layer.w2_weight_scale.data, inter=inter
    )
    register_prepared_moe_layer(
        layer,
        PreparedMoeLayer(
            fc2_records=fc2_records,
            w2_input_scale_quant=w2_in_q_vec,
            inter=inter,
            swiglu_limit=swiglu_limit,
        ),
    )

    rt = get_mega_moe_flash_runtime(dev)
    if rt is None:
        raise RuntimeError("Nvfp4MoeSmallM_Flash failed to initialize runtime")
    first = len(rt._engine_cache) == 0
    rt.precompile_for_inter(inter=inter, swiglu_limit=swiglu_limit)
    if first:
        logger.info(
            "Nvfp4MoeSmallM_Flash: ready (inter=%d, swiglu_limit=%.2f, max_m=%d, "
            "fused_route_max_m=%d, nclusters=%d)",
            inter,
            swiglu_limit,
            rt.max_m,
            rt.fused_route_max_m,
            rt.nclusters,
        )
    return True


def get_routing_bias(moe_module) -> Optional[torch.Tensor]:
    gate = getattr(moe_module, "gate", None)
    if gate is not None:
        b = getattr(gate, "e_score_correction_bias", None)
        if b is not None:
            return b
    topk = getattr(moe_module, "topk", None)
    if topk is not None:
        b = getattr(topk, "e_score_correction_bias", None)
        if b is not None:
            return b
        tc = getattr(topk, "topk_config", None)
        if tc is not None:
            b = getattr(tc, "correction_bias", None)
            if b is not None:
                return b
    return None


def _topk_output_format(moe_module):
    topk = getattr(moe_module, "topk", None)
    tc = getattr(topk, "topk_config", None) if topk is not None else None
    return getattr(tc, "output_format", None)


def _topk_num_expert_group(moe_module) -> Optional[int]:
    topk = getattr(moe_module, "topk", None)
    if topk is None:
        return None
    tc = getattr(topk, "topk_config", None)
    n_grp = (
        getattr(tc, "num_expert_group", None)
        if tc is not None
        else getattr(topk, "num_expert_group", None)
    )
    return int(n_grp) if n_grp is not None else None


def moe_module_routing_handback_reason(
    moe_module, *, force_bypass: bool = False
) -> Optional[str]:
    """Static routing checks that run before ``gate`` and ``topk`` (0 syncs)."""
    from sglang.srt.layers.moe.topk import TopKOutputFormat

    fmt = _topk_output_format(moe_module)
    if fmt == TopKOutputFormat.PACKED:
        return "topk_output_format=PACKED"
    if fmt == TopKOutputFormat.BYPASSED or force_bypass:
        if get_routing_bias(moe_module) is None:
            return "missing_routing_bias"
        n_grp = _topk_num_expert_group(moe_module)
        if n_grp is not None and n_grp > 1:
            return f"num_expert_group={n_grp}"
    elif fmt is not None and fmt != TopKOutputFormat.STANDARD:
        return f"unsupported_topk_format={fmt}"
    return None


def mega_nvfp4_moe_handback_reason(
    moe_module,
    hidden_states: torch.Tensor,
    *,
    force_bypass: bool = False,
) -> Optional[str]:
    """Pre-gate eligibility check returning a hand-back reason or ``None`` if eligible.

    Every static and dynamic check runs before ``self.gate`` and ``self.topk`` so a
    hand-back to SGLang never executes gate or topk twice.
    """
    experts = getattr(moe_module, "experts", None)
    if experts is None or get_prepared_moe_layer(experts) is None:
        return "layer_not_prepared"
    rt = get_mega_moe_flash_runtime()
    if rt is None:
        return "runtime_unavailable"
    m = int(hidden_states.shape[0])
    if m <= 0 or m > rt.max_m:
        return f"m_out_of_range(m={m},max_m={rt.max_m})"
    if hidden_states.dtype != torch.bfloat16:
        return f"hidden_dtype={hidden_states.dtype}"
    if hidden_states.shape[-1] != HIDDEN:
        return f"hidden_dim={hidden_states.shape[-1]}"
    if getattr(moe_module, "num_fused_shared_experts", 0) != 0:
        return "fused_shared_experts"
    from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled

    if is_batch_invariant_mode_enabled():
        return "batch_invariant_mode"
    return moe_module_routing_handback_reason(moe_module, force_bypass=force_bypass)


def can_precheck_mega_nvfp4_moe(
    moe_module, hidden_states: torch.Tensor, *, force_bypass: bool = False
) -> bool:
    """Fast pre-gate eligibility check (0 syncs, CUDA-graph safe)."""
    return (
        mega_nvfp4_moe_handback_reason(
            moe_module, hidden_states, force_bypass=force_bypass
        )
        is None
    )
