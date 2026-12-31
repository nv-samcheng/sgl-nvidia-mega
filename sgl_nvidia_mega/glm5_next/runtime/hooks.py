# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Live HookRegistry wiring for GLM-5.3-Flash SM103 slots.

Hooks are registered only when ``BuiltGlm5Next.build`` or
``BuiltGlm5NextDraft._build`` runs under ``--enable-nvidia-megakernel``.
Nothing is registered at plugin import or ``plugin.register()`` time.
All per-layer megakernel state lives in module registries keyed by ``id(...)``
so SGLang module instances are never mutated with private attributes.
"""

from __future__ import annotations

from sgl_nvidia_mega import agentx

import copy
from contextvars import ContextVar
import dataclasses
import logging
import os
from typing import Any, Optional

import torch
import torch.nn.functional as F

from sgl_nvidia_mega.glm5_next.sm103.draft.eh_norm_sm103 import (
    eh_norm_sm103_supported,
    fused_eh_norm_sm103,
)
from sgl_nvidia_mega.glm5_next.sm103.draft.helpers import (
    compute_draft_extend_select_index,
    compute_lm_head_with_tgv,
)
from sgl_nvidia_mega.glm5_next.sm103.mhc.api import (
    ONESHOT_AR_MHC_POST_MULT,
    get_oneshot_ar_mhc_runtime,
)
from sgl_nvidia_mega.glm5_next.sm103.moe.mega_moe_flash_runtime import (
    MegaFp32DeferredFinalize,
    get_mega_moe_flash_runtime,
    get_routing_bias,
    mega_nvfp4_moe_handback_reason,
)

_H124_ROWSEL = os.environ.get("SGLANG_NVIDIA_MEGA_DRAFT_EXTEND_FUSED_ROW_SELECT", "0").strip() not in ("", "0")

# The SGLang names this module reads (test/unit/test_contract.py pins them).
SGLANG_READS = {
    "kernels/ops/gemm/cutedsl_bf16_gemm.py": (
        "_pick_tactic",
        "use_cutedsl_bf16_gemm",
    ),
    "srt/layers/quantization/unquant.py": ("_bf16_low_m_autotune",),
    "kernels/ops/layernorm/fused_eh_norm.py": ("fused_eh_norm",),
    "srt/arg_groups/fields/exec_.py": (
        "enable_linear_replayssm_spec",
        "enable_quant_communications",
    ),
    "srt/batch_invariant_ops/__init__.py": ("is_batch_invariant_mode_enabled",),
    "srt/distributed/communication_op.py": ("tensor_model_parallel_all_reduce",),
    "srt/layers/attention/hybrid_linear_attn_backend.py": (
        "MambaAttnBackendBase",
        "state_layer_cache",
        "state_pool",
        "req_to_token_pool",
    ),
    "srt/layers/attention/linear/kda_backend.py": (
        "KDAAttnBackend",
        "_forward_target_verify",
        "forward_metadata",
        "verify_intermediate_state_indices",
        "retrieve_parent_token",
        "query_start_loc",
    ),
    "srt/layers/attention/linear/utils.py": (
        "select_verify_intermediate_state_indices",
    ),
    "srt/layers/attention/mamba/mamba2_metadata.py": ("mamba_cache_indices",),
    "srt/layers/cp/interleave.py": (
        "cp_interleave_to_sequence_order",
        "cp_sequence_to_interleave_order",
    ),
    "srt/layers/layer_boundary/__init__.py": ("get_attn_tp_context",),
    "srt/layers/layer_boundary/output.py": ("DeferredFinalize",),
    "srt/layers/layer_boundary/prepare.py": ("AttentionInputs",),
    "srt/layers/layer_boundary/residual/batch.py": ("stream_of",),
    "srt/layers/layer_boundary/residual/mhc.py": (
        "MHCState",
        "apply_post",
        "clear_coefficients",
        "h_res",
        "h_post",
    ),
    "srt/layers/layer_boundary/stage.py": (
        "StageBoundary",
        "finish",
        "prepare",
        "plan",
        "input_on_attn_tp_slices",
        "uses_row_transport",
    ),
    "srt/layers/logits_processor.py": (
        "LogitsProcessor",
        "_compute_lm_head",
        "_get_pruned_states",
        "should_apply_lm_head_quant_method",
        "rl_on_policy_target",
        "use_fp32_lm_head",
        "use_fp32_lm_head_output",
        "draft_extend_select_index",
    ),
    "srt/layers/moe/topk.py": (
        "TopKOutputFormat",
        "BYPASSED",
        "STANDARD",
        "topk_config",
        "apply_routed_scaling_factor_on_output",
        "forward_cuda",
        "topk_ids",
        "topk_weights",
        "router_logits",
        "format",
    ),
    "srt/model_executor/forward_batch_info.py": (
        "forward_mode",
        "ragged_verify_layout",
        "spec_info",
        "batch_size",
        "req_pool_indices",
        "residual_stream",
    ),
    "srt/model_executor/forward_mode.py": ("is_idle", "is_target_verify"),
    "srt/models/deepseek_v2.py": (
        "DeepseekV2MoE",
        "forward_normal",
        "forward_normal_dual_stream",
        "gate",
        "topk",
        "experts",
        "shared_experts",
        "num_fused_shared_experts",
        "routed_scaling_factor",
        "reduce_results",
        "alt_stream",
        "_forward_shared_experts",
        "_shared_expert_tp1",
        "_adds_replicated_output",
        "is_hash",
    ),
    "srt/models/glm5_next.py": (
        "Glm5NextForConditionalGeneration",
        "end_layer",
        "layers",
        "lm_head",
        "Glm5NextDecoderLayer",
        "Glm5NextLinearAttention",
        "forward",
        "_run_attn",
        "attn_boundary",
        "ffn_boundary",
        "hc_attn_fn",
        "hc_attn_scale",
        "hc_attn_base",
        "hc_ffn_fn",
        "hc_ffn_scale",
        "hc_ffn_base",
        "input_layernorm",
        "post_attention_layernorm",
        "mlp",
        "self_attn",
        "is_linear_attn",
        "attn",
        "o_norm",
        "o_proj",
        "head_dim",
        "fused_fg_b_proj",
        "do_fuse_qkvbfg",
        "fused_qkvbfg_a_proj",
        "split_sizes",
        "qkv_proj",
        "fused_bfg_a_proj",
        "bfg_split_sizes",
    ),
    "srt/plugins/hook_registry.py": ("HookRegistry", "HookType"),
    "srt/runtime_context.py": (
        "get_exec",
        "get_forward",
        "scoped",
        '"sp_active"',
        '"defer_moe_finalize"',
        '"flashinfer_trtllm_bypass"',
    ),
}

logger = logging.getLogger(__name__)

if not agentx.C1:
    _GLM53_DENSE_TP4 = os.getenv("SGLANG_OPT_GLM53_DENSE_TP4", "0") == "1"
else:
    _GLM53_DENSE_M6 = os.getenv("SGLANG_OPT_GLM53_DENSE_M6", "0") == "1"

_INSTALLED_TARGETS: set[str] = set()
_ACTIVE_SLOTS: set[str] = set()
_INVOCATION_COUNTS: dict[str, int] = {}
_LOGGED_FIRST_USE: set[str] = set()
_LOGGED_HANDBACKS: set[tuple[str, str]] = set()
_DEFERRED_FFN: Optional[tuple[int, Any, Any]] = None

# Per-layer megakernel registries (stored here instead of mutating SGLang modules).
_MOE_FLASH_MODULES: set[int] = set()
_MHC_LAYER_STATES: dict[int, Any] = {}
_KDA_ROUTERS: dict[int, Any] = {}
_KDA_CLUSTER_INPUTS: dict[int, tuple[Any, torch.Tensor, torch.Tensor]] = {}
_KDA_CLUSTER_CONSUMED: set[int] = set()
# H33: persistent KDA half-layer kernels (SGLANG_NVIDIA_MEGA_KDA_PERSIST=1), id(linear-attn module) -> KdaPersistLayer
_KDA_PERSIST: dict[int, Any] = {}
_DRAFT_ROWSELECT_BOUNDARIES: set[int] = set()
_GEMM_PLAN: Optional[Any] = None


def _is_rank0() -> bool:
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        return torch.distributed.get_rank() == 0
    return True


def _record_invocation(name: str) -> None:
    _INVOCATION_COUNTS[name] = _INVOCATION_COUNTS.get(name, 0) + 1
    if name not in _LOGGED_FIRST_USE:
        _LOGGED_FIRST_USE.add(name)
        if _is_rank0():
            logger.info("NVIDIA megakernel: GLM-5.3-Flash slot engaged: %s", name)


def _log_handback_once(slot: str, reason: str) -> None:
    key = (slot, reason.split("(", 1)[0])
    if key in _LOGGED_HANDBACKS:
        return
    _LOGGED_HANDBACKS.add(key)
    if _is_rank0():
        logger.info(
            "NVIDIA megakernel: GLM-5.3-Flash slot %s handing back to SGLang: %s",
            slot,
            reason,
        )


# ---------------------------------------------------------------------------
# L2 weight prefetch under latency-bound phases (opt-in, bit-exact by construction)
# ---------------------------------------------------------------------------
# SGLANG_NVIDIA_MEGA_L2_PREFETCH=1 turns it on. At each fused AR+mHC boundary (latency-bound,
# HBM idle) a side stream prefetches into L2 a share of the weights the next bandwidth-bound
# op reads: the attention's first projections (KDA fused qkvbfg; MLA fused q_a/kv_a, q_b,
# indexer, w_kc, o_proj) at the FFN(L-1)->Attn(L) boundary, the router + shared expert (or the
# dense NVFP4 MLP) at the Attn(L)->FFN(L) boundary, and the KDA o_proj during the KDA cluster
# core. The side stream joins back at the end of every decoder layer. Prefetch moves no data
# into registers and writes nothing, so every output is bit-identical with it on or off.
#   SGLANG_NVIDIA_MEGA_L2_PREFETCH_MB      bytes per prefetch point (default 48)
#   SGLANG_NVIDIA_MEGA_L2_PREFETCH_MODE    strided (default) | head
#   SGLANG_NVIDIA_MEGA_L2_PREFETCH_POINTS  comma list of attn,ffn,oproj (default all)
#   SGLANG_NVIDIA_MEGA_L2_PREFETCH_MAX_M   only forwards with <= this many rows (default 16)
#   SGLANG_NVIDIA_MEGA_L2_PREFETCH_BULK    1 = cp.async.bulk.prefetch.L2 (default), 0 = per line
#   SGLANG_NVIDIA_MEGA_L2_PREFETCH_ISSUER  legacy (default: the 16-CTA kernel above, ~250 GB/s) |
#                                          ld | ldlast | pl2 | pl2last | bulk: the many-CTA issuer
#                                          l2_prefetch.l2_stream_ranges (R2, kbench7)
#   SGLANG_NVIDIA_MEGA_L2_PREFETCH_CTAS    CTAs of the many-CTA issuer (default 0 = one per SM)
#   SGLANG_NVIDIA_MEGA_L2_PREFETCH_ATTN_OPROJ  1 = the KDA attn point also prefetches the KDA o_proj
#                                          after qkvbfg (for when the oproj point cannot fire, e.g.
#                                          SGLANG_NVIDIA_MEGA_KDA_EARLY_HANDBACK=1)
L2_PREFETCH_ENV = "SGLANG_NVIDIA_MEGA_L2_PREFETCH"
_PF_STATE: dict[str, Any] = {}
_PF_PLANS: dict[tuple[int, str], list] = {}


def _pf_config() -> Optional[dict[str, Any]]:
    cfg = _PF_STATE.get("cfg")
    if cfg is not None:
        return cfg or None
    import os

    if os.environ.get(L2_PREFETCH_ENV, "0").strip().lower() not in ("1", "true", "yes"):
        _PF_STATE["cfg"] = {}
        return None
    from sgl_nvidia_mega.common import l2_prefetch

    points = os.environ.get("SGLANG_NVIDIA_MEGA_L2_PREFETCH_POINTS", "attn,ffn,oproj")
    cfg = {
        "budget": l2_prefetch.env_mb("SGLANG_NVIDIA_MEGA_L2_PREFETCH_MB", 48),
        "mode": os.environ.get("SGLANG_NVIDIA_MEGA_L2_PREFETCH_MODE", "strided").strip(),
        "points": frozenset(p.strip() for p in points.split(",") if p.strip()),
        "max_m": int(os.environ.get("SGLANG_NVIDIA_MEGA_L2_PREFETCH_MAX_M", "16")),
        "bulk": os.environ.get("SGLANG_NVIDIA_MEGA_L2_PREFETCH_BULK", "1").strip() != "0",
        "issuer": os.environ.get("SGLANG_NVIDIA_MEGA_L2_PREFETCH_ISSUER", "legacy").strip() or "legacy",
        "ctas": int(os.environ.get("SGLANG_NVIDIA_MEGA_L2_PREFETCH_CTAS", "0") or 0),
        "attn_oproj": os.environ.get("SGLANG_NVIDIA_MEGA_L2_PREFETCH_ATTN_OPROJ", "0").strip()
        not in ("", "0"),
    }
    if cfg["issuer"] != "legacy" and cfg["issuer"] not in l2_prefetch.FAST_MODES:
        logger.warning("NVIDIA megakernel: unknown SGLANG_NVIDIA_MEGA_L2_PREFETCH_ISSUER=%s, using legacy",
                       cfg["issuer"])
        cfg["issuer"] = "legacy"
    _PF_STATE["cfg"] = cfg
    if _is_rank0():
        logger.info("NVIDIA megakernel: GLM-5.3-Flash L2 weight prefetch on: %s", cfg)
    return cfg


def _pf_prefetcher(device: torch.device) -> Optional[Any]:
    """The side-stream prefetcher, created (and the kernel compiled) outside graph capture."""
    pf = _PF_STATE.get("pf")
    if pf is not None:
        return pf
    if torch.cuda.is_current_stream_capturing():
        return None  # first use must be eager (warm-up forwards run before every capture)
    from sgl_nvidia_mega.common import l2_prefetch

    cfg = _pf_config()
    index = device.index if device.index is not None else torch.cuda.current_device()
    if cfg["issuer"] == "legacy":
        l2_prefetch.precompile(index)
    else:
        l2_prefetch.fast_precompile(index)
    pf = l2_prefetch.SideStreamPrefetcher(
        device, use_bulk=cfg["bulk"], issuer=cfg["issuer"], fast_ctas=cfg["ctas"]
    )
    _PF_STATE["pf"] = pf
    return pf


def _pf_params(module: Any, recurse: bool = False) -> list:
    if module is None:
        return []
    out = [p for p in module.parameters(recurse=recurse)]
    return [t for t in out if isinstance(t, torch.Tensor) and t.is_cuda and t.numel() * t.element_size() >= (64 << 10)]


def _pf_layer_weights(layer: Any, point: str) -> list:
    """Weights in the order the op after the prefetch point reads them."""
    if point == "attn":
        attn = getattr(layer, "self_attn", None)
        if getattr(layer, "is_linear_attn", False):
            fused = getattr(attn, "fused_qkvbfg_a_proj", None)
            if fused is not None:
                tensors = _pf_params(fused)
            else:
                tensors = _pf_params(getattr(attn, "qkv_proj", None)) + _pf_params(
                    getattr(attn, "fused_bfg_a_proj", None)
                )
            cfg = _pf_config() or {}
            if cfg.get("attn_oproj"):
                tensors += _pf_params(getattr(attn, "o_proj", None))
            return tensors
        tensors = []
        for name in ("fused_qkv_a_proj_with_mqa", "q_a_proj", "kv_a_proj_with_mqa", "q_b_proj"):
            tensors += _pf_params(getattr(attn, name, None))
        tensors += _pf_params(getattr(attn, "indexer", None), recurse=True)
        for name in ("w_kc", "w_vc"):
            t = getattr(attn, name, None)
            if isinstance(t, torch.Tensor):
                tensors.append(t)
        tensors += _pf_params(getattr(attn, "o_proj", None))
        return tensors
    if point == "ffn":
        mlp = getattr(layer, "mlp", None)
        if hasattr(mlp, "experts"):
            tensors = _pf_params(getattr(mlp, "gate", None))
            shared = getattr(mlp, "shared_experts", None)
            tensors += _pf_params(getattr(shared, "gate_up_proj", None))
            tensors += _pf_params(getattr(shared, "down_proj", None))
            return tensors
        return _pf_params(getattr(mlp, "gate_up_proj", None)) + _pf_params(getattr(mlp, "down_proj", None))
    if point == "oproj":
        return _pf_params(getattr(layer, "o_proj", None))
    return []


def _pf_issue(module: Any, point: str, num_rows: int) -> None:
    cfg = _pf_config()
    if cfg is None or point not in cfg["points"] or num_rows > cfg["max_m"] or num_rows <= 0:
        return
    key = (id(module), point)
    ranges = _PF_PLANS.get(key)
    if ranges is None:
        from sgl_nvidia_mega.common import l2_prefetch

        if cfg["issuer"] != "legacy" and torch.cuda.is_current_stream_capturing():
            # The many-CTA issuer's range table is a device tensor: build it eagerly only
            # (every graph capture is preceded by eager warm-up forwards of the same layers).
            _record_invocation("l2_prefetch_skipped_capture")
            return
        spans = l2_prefetch.unique_spans(_pf_layer_weights(module, point))
        if cfg["mode"] == "head":
            ranges = l2_prefetch.head_ranges(spans, cfg["budget"])
        else:
            ranges = l2_prefetch.strided_ranges(spans, cfg["budget"])
        if point == "attn" and not getattr(module, "is_linear_attn", False) and _h151_on():
            _H151.setdefault("keys", set()).add(key)  # a DSA layer: gets the top-k code prefetch once resolved
        if cfg["issuer"] != "legacy":
            ranges = l2_prefetch.FastPlan(ranges, torch.device("cuda", torch.cuda.current_device()))
            if ranges.n == 0:
                ranges = []
        _PF_PLANS[key] = ranges
    if not ranges:
        return
    pf = _pf_prefetcher(torch.device("cuda", torch.cuda.current_device()))
    if pf is None:
        return
    pf.issue(ranges)
    _record_invocation("l2_prefetch")
    if key in _H151.get("keys", ()) and _h151_ready():
        # H151: the top-k code lines, per-line prefetch.global.L2::evict_last (legacy issuer), after the
        # weights on the same side stream (~20 us before the top-k; evict_last keeps them through the
        # layer's weight stream: H151 p2 t5 arm D)
        from sgl_nvidia_mega.common import l2_prefetch

        l2_prefetch.prefetch(_H151["ranges"], pf.stream, use_bulk=False, max_ctas=16)
        _record_invocation("h151_code_prefetch")


# ---------------------------------------------------------------------------
# H151: L2 prefetch of the DSA indexer top-k's own SASS (SGLANG_NVIDIA_MEGA_TOPK_CODE_L2_PREFETCH=1)
# ---------------------------------------------------------------------------
# The served top-k (sglang topk_v2 module, topk_small_batch_cluster_kernel<PDL, KPOOL, 16, 1>) runs once per
# DSA layer; between two DSA layers its code is evicted from L2, and its first instructions are fetched
# from HBM (~3 us/call at 550k, H121 K4 / H151 p2). Its code range is appended to the attn-point prefetch
# table of every DSA layer, so the bytes reach L2 under the FFN->Attn boundary. Nothing is computed or
# written: every result is bit-identical with it on or off. The code VA comes from the CUDA Sanitizer API
# (common/codepf.py), subscribed at hook install and unsubscribed as soon as the range is read, i.e. before
# any graph capture: no sanitizer callback is live while serving.
_H151: dict[str, Any] = {}


def _h151_on() -> bool:
    on = _H151.get("on")
    if on is None:
        import os

        on = os.environ.get("SGLANG_NVIDIA_MEGA_TOPK_CODE_L2_PREFETCH", "0").strip() not in ("", "0")
        _H151["on"] = on
    return on


def _h151_init() -> None:
    if not _h151_on() or "init" in _H151:
        return
    try:
        from sgl_nvidia_mega.common import codepf

        _H151["init"] = codepf.init("topk_small_batch_cluster_kernel")
    except Exception as e:  # never fatal: the feature just stays off
        _H151["init"] = -100
        logger.warning("H151 code prefetch: sanitizer init failed (%s); off", e)


def _h151_ready() -> bool:
    """True once the top-k code ranges are known. Resolution runs on eager calls only (never inside a capture);
    a capture that happens before it gets no code prefetch (logged)."""
    code = _H151.get("ranges")
    if code is None:
        if torch.cuda.is_current_stream_capturing():
            if not _H151.get("cap_warned"):
                _H151["cap_warned"] = True
                logger.warning("H151 code prefetch: a graph capture began before the top-k range was resolved")
            return False
        code = _h151_code_ranges()
    return bool(code)


def _h151_code_ranges() -> Optional[list]:
    """The top-k code Ranges, or None while the module is not loaded yet (the caller retries)."""
    if "ranges" in _H151:
        return _H151["ranges"]
    from sgl_nvidia_mega.common import codepf, l2_prefetch

    if _H151.get("init", -1) != 0:
        _H151["ranges"] = []
        return []
    import os

    must = [m for m in os.environ.get("SGLANG_NVIDIA_MEGA_TOPK_CODE_L2_PREFETCH_FUNCTIONS", "topk_small_batch_cluster_kernel,TopKModeE3ELj16ELj1E").split(",") if m]
    found = codepf.ranges(must)
    if not found:
        _H151["tries"] = _H151.get("tries", 0) + 1
        if _H151["tries"] in (1, 64):
            logger.info("H151 code prefetch: top-k not resolved yet (try %d, modules %s, candidates %s, errors %s)",
                        _H151["tries"], codepf.stats(), codepf.candidates("topk_small_batch_cluster_kernel")[:8],
                        codepf.last_errors()[:4])
        if _H151["tries"] < 4096:
            return None
        logger.warning("H151 code prefetch: top-k kernel not found after %d tries (%s, %s); off", _H151["tries"],
                       codepf.stats(), codepf.last_errors()[:4])
        codepf.stop()
        _H151["ranges"] = []
        return []
    out = []
    for name, pc, size in found:
        base = pc & ~127
        n = (size + (pc - base) + 127) & ~127
        out.append(l2_prefetch.Range(base, n, l2_prefetch.MAX_BULK_BYTES, l2_prefetch.MAX_BULK_BYTES))
    rc = codepf.stop()  # no sanitizer callback stays live
    l2_prefetch.precompile(torch.cuda.current_device())  # the legacy per-line issuer (eager, outside capture)
    _H151["ranges"] = out
    if _is_rank0():
        logger.info("H151 code prefetch on: %s (%d B), sanitizer unsubscribed rc=%s",
                    [n[:90] for n, _, _ in found], sum(r.nbytes for r in out), rc)
    return out


def _pf_join() -> None:
    pf = _PF_STATE.get("pf")
    if pf is not None:
        pf.join()
    ipf = _IDXK_STATE.get("pf")
    if ipf is not None:
        ipf.join()


# Terminal verification only. Keep a separate issuer so the ordinary
# layer-prefetch join cannot serialize this hint before the all-reduce.
_HEAD_PF_ENV = "SGLANG_NVIDIA_MEGA_VERIFY_HEAD_PL2_MIB"
_HEAD_PF_MB = int(os.getenv(_HEAD_PF_ENV, "") or 0) if agentx.C1 else 0
_HEAD_PF = ContextVar("glm53_terminal_head_prefetch", default=None)
_HEAD_PLANS: dict[tuple, Any] = {}


def prepare_verify_head(model):
    if not _HEAD_PF_MB:
        return
    if _HEAD_PF_MB not in (16, 24, 32, 40, 48, 64):
        raise ValueError(f"Unsupported {_HEAD_PF_ENV}={_HEAD_PF_MB}")
    if os.getenv("SGLANG_NVIDIA_MEGA_L2_PREFETCH_TILED") != "1":
        return
    weight = getattr(getattr(model, "lm_head", None), "weight", None)
    if (
        not isinstance(weight, torch.Tensor)
        or not weight.is_cuda
        or weight.dtype != torch.bfloat16
        or weight.requires_grad
        or not weight.is_contiguous()
        or tuple(weight.shape) != (154880 // agentx.C1_TP, 4096)
        or weight.device.index != torch.cuda.current_device()
    ):
        return
    key = (weight.device, weight.data_ptr(), tuple(weight.shape))
    if key not in _HEAD_PLANS:
        from sgl_nvidia_mega.common import l2_prefetch

        ranges = l2_prefetch.head_ranges(
            l2_prefetch.unique_spans([weight]), _HEAD_PF_MB << 20
        )
        plan = l2_prefetch.FastPlan(ranges, weight.device)
        if (
            plan.tiles is None
            or plan.tiles[0] != _HEAD_PF_MB * 2
            or plan.nbytes != (_HEAD_PF_MB << 20)
        ):
            return
        pf = l2_prefetch.SideStreamPrefetcher(weight.device, issuer="pl2", fast_ctas=0)
        _HEAD_PLANS[key] = (pf, plan)


def _around_head_prefetch(original, self, input_ids, positions, forward_batch, *args, **kwargs):
    # Only issue on the exact immutable BF16 shard prepared at model build.
    weight = getattr(getattr(self, "lm_head", None), "weight", None)
    if not forward_batch.forward_mode.is_target_verify() or not isinstance(weight, torch.Tensor):
        return original(self, input_ids, positions, forward_batch, *args, **kwargs)
    entry = _HEAD_PLANS.get((weight.device, weight.data_ptr(), tuple(weight.shape)))
    if entry is None or weight.dtype != torch.bfloat16 or not weight.is_contiguous():
        return original(self, input_ids, positions, forward_batch, *args, **kwargs)
    last = self.model.layers[self.model.end_layer - 1]
    if not last.ffn_boundary.plan.terminal:
        return original(self, input_ids, positions, forward_batch, *args, **kwargs)
    pf, plan = entry
    token = _HEAD_PF.set((last.mlp, pf, plan))
    try:
        return original(self, input_ids, positions, forward_batch, *args, **kwargs)
    finally:
        _HEAD_PF.reset(token)
        pf.join()


def _issue_head_prefetch(moe):
    ctx = _HEAD_PF.get()
    if ctx is None or ctx[0] is not moe:
        return
    _, pf, plan = ctx
    pf.issue(plan)
    if torch.cuda.is_current_stream_capturing() and "head_pl2_capture" not in _LOGGED_FIRST_USE:
        _LOGGED_FIRST_USE.add("head_pl2_capture")
        logger.info(
            "VERIFY_HEAD_PL2_CAPTURE rank=%d rows=6 bytes=%d grid=%d",
            torch.distributed.get_rank(),
            plan.nbytes,
            plan.tiles[0],
        )


# ---------------------------------------------------------------------------
# H87: L2 prefetch of the next DSA layer's live pooled index-K pages (opt-in, bit-exact by construction)
# ---------------------------------------------------------------------------
# SGLANG_NVIDIA_MEGA_IDXK_L2PF=1: at the FFN(L-1) -> Attn(L) AR+mHC boundary of a DSA layer whose indexer
# runs, a side stream prefetches into L2 the request's pooled index-K pages of layer L (from the indexer's
# own 64-token page table and seq lens), so the paged-MQA logits read them from L2. Prefetch only: nothing
# is written, every output is bit-identical with it on or off.
#   SGLANG_NVIDIA_MEGA_IDXK_L2PF_MODE   pl2 (default) | pl2last | bulk
#   SGLANG_NVIDIA_MEGA_IDXK_L2PF_CTAS   CTAs per request (default 32)
#   SGLANG_NVIDIA_MEGA_IDXK_L2PF_MAX_M  only forwards with <= this many rows (default 16)
#   SGLANG_NVIDIA_MEGA_IDXK_L2PF_MAX_PAGES  cap on pooled pages per request, newest kept (default 0 = all)
_IDXK_STATE: dict[str, Any] = {}


def _idxk_config() -> Optional[dict[str, Any]]:
    cfg = _IDXK_STATE.get("cfg")
    if cfg is not None:
        return cfg or None
    import os

    if os.environ.get("SGLANG_NVIDIA_MEGA_IDXK_L2PF", "0").strip().lower() not in ("1", "true", "yes"):
        _IDXK_STATE["cfg"] = {}
        return None
    cfg = {
        "mode": os.environ.get("SGLANG_NVIDIA_MEGA_IDXK_L2PF_MODE", "pl2").strip() or "pl2",
        "ctas": int(os.environ.get("SGLANG_NVIDIA_MEGA_IDXK_L2PF_CTAS", "32") or 32),
        "max_m": int(os.environ.get("SGLANG_NVIDIA_MEGA_IDXK_L2PF_MAX_M", "16") or 16),
        "max_pages": int(os.environ.get("SGLANG_NVIDIA_MEGA_IDXK_L2PF_MAX_PAGES", "0") or 0),
    }
    from sgl_nvidia_mega.common import idxk_prefetch

    if cfg["mode"] not in idxk_prefetch.MODES:
        cfg["mode"] = "pl2"
    _IDXK_STATE["cfg"] = cfg
    if _is_rank0():
        logger.info("NVIDIA megakernel: GLM-5.3-Flash index-K L2 prefetch (H87) on: %s", cfg)
    return cfg


def _idxk_issue(layer: Any, forward_batch: Any, prev_topk_indices: Any, num_rows: int) -> None:
    cfg = _idxk_config()
    if cfg is None or _IDXK_STATE.get("off") or num_rows <= 0 or num_rows > cfg["max_m"]:
        return
    if getattr(layer, "is_linear_attn", False):
        return
    attn = getattr(layer, "self_attn", None)
    indexer = getattr(attn, "indexer", None)
    if indexer is None or not hasattr(indexer, "index_kpool"):
        return
    mode = forward_batch.forward_mode
    if not (mode.is_target_verify() or mode.is_decode() or mode.is_draft_extend_v2()):
        return
    sri = getattr(attn, "should_run_indexer", None)
    try:
        if sri is not None and not sri(prev_topk_indices):
            return
        from sglang.srt.model_executor.forward_context import get_attn_backend, get_token_to_kv_pool

        layer_id = attn.layer_id
        md = get_attn_backend().get_indexer_metadata(layer_id, forward_batch)
        pt = md.get_page_table_64()
        sl = md.get_seqlens_int32()
        pool = get_token_to_kv_pool()
        buf = type(indexer)._get_index_k_read_buffer(pool, layer_id)
        if buf.dim() != 2:
            buf = buf.reshape(buf.shape[0], -1)
        bs = int(getattr(forward_batch, "batch_size", 0) or sl.shape[0])
        kpool = int(indexer.index_kpool)
        tpp = int(getattr(pool, "index_page_size", 64))
        if pt is None or sl is None or pt.dtype != torch.int32 or sl.dtype != torch.int32 or pt.dim() != 2:
            raise RuntimeError(f"unexpected tables pt={getattr(pt, 'shape', None)} sl={getattr(sl, 'shape', None)}")
        pf = _IDXK_STATE.get("pf")
        if pf is None:
            if torch.cuda.is_current_stream_capturing():
                return  # first use must be eager (kernel compile)
            from sgl_nvidia_mega.common import idxk_prefetch

            idxk_prefetch.precompile(torch.cuda.current_device())
            pf = idxk_prefetch.IdxkPrefetcher(
                torch.device("cuda", torch.cuda.current_device()),
                mode=cfg["mode"], ctas=cfg["ctas"], max_pages=cfg["max_pages"],
            )
            _IDXK_STATE["pf"] = pf
        key = ("shape", tuple(pt.shape), tuple(sl.shape), bs, str(mode))
        if key not in _LOGGED_FIRST_USE and _is_rank0():
            _LOGGED_FIRST_USE.add(key)
            logger.info(
                "NVIDIA megakernel: H87 idxk L2 prefetch layer %s mode %s bs %d pt %s sl %s buf %s kpool %d",
                layer_id, mode, bs, tuple(pt.shape), tuple(sl.shape), tuple(buf.shape), kpool,
            )
        pf.issue(pt, sl, bs, buf, kpool=kpool, tok_per_page=tpp)
        _record_invocation("idxk_l2_prefetch")
    except Exception as exc:  # never break the forward over a prefetch
        _IDXK_STATE["off"] = True
        logger.warning("NVIDIA megakernel: H87 idxk L2 prefetch turned off: %r", exc)


def register_moe_flash_module(mlp: Any) -> None:
    _MOE_FLASH_MODULES.add(id(mlp))


def register_mhc_layer(layer: Any, mhc_state: Any) -> None:
    _MHC_LAYER_STATES[id(layer)] = mhc_state
    if not agentx.C1:
        if _GLM53_DENSE_TP4 and not hasattr(layer.mlp, "experts"):
            from ..sm103.glm53_dense_act import prepare

            prepare(layer.mlp)
    else:
        if _GLM53_DENSE_M6 and not hasattr(layer.mlp, "experts"):
            from ..sm103.glm53_dense_act import prepare

            prepare(layer.mlp)


def register_kda_router(linear_attn_module: Any, router: Any) -> None:
    _KDA_ROUTERS[id(linear_attn_module)] = router


def register_kda_persist(linear_attn_module: Any, layer: Any) -> None:
    _KDA_PERSIST[id(linear_attn_module)] = layer
    if _KDA_PERSIST_BCHECK:
        ref = layer.clone_with_defs(tuple(d for d in _KDA_PERSIST_BCHECK.split(",") if d))
        for t in sorted(layer._built):
            ref.precompile(t)
        _KDA_BCHECK_REF[id(linear_attn_module)] = ref


def register_draft_rowselect_boundary(attn_boundary: Any) -> None:
    _DRAFT_ROWSELECT_BOUNDARIES.add(id(attn_boundary))


def set_gemm_plan(plan: Optional[Any]) -> None:
    global _GEMM_PLAN
    _GEMM_PLAN = plan


def slot_invocation_counts() -> dict[str, int]:
    """Return per-slot live invocation counts since build()."""
    return dict(_INVOCATION_COUNTS)


def reset_runtime_state() -> None:
    """Reset runtime hook bookkeeping (intended for unit tests)."""
    global _DEFERRED_FFN, _GEMM_PLAN
    _INSTALLED_TARGETS.clear()
    _ACTIVE_SLOTS.clear()
    _INVOCATION_COUNTS.clear()
    _LOGGED_FIRST_USE.clear()
    _LOGGED_HANDBACKS.clear()
    _MOE_FLASH_MODULES.clear()
    _MHC_LAYER_STATES.clear()
    _HEAD_PLANS.clear()
    _KDA_ROUTERS.clear()
    _KDA_CLUSTER_INPUTS.clear()
    _KDA_CLUSTER_CONSUMED.clear()
    _KDA_PERSIST.clear()
    _KDA_BCHECK_REF.clear()
    _DRAFT_ROWSELECT_BOUNDARIES.clear()
    _DEFERRED_FFN = None
    _GEMM_PLAN = None


def _register_once(target: str, fn) -> None:
    if target in _INSTALLED_TARGETS:
        return
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    HookRegistry.register(target, fn, HookType.AROUND)
    _INSTALLED_TARGETS.add(target)


def _apply_registered_hooks() -> None:
    from sglang.srt.plugins.hook_registry import HookRegistry

    HookRegistry.apply_hooks()


# ---------------------------------------------------------------------------
# Slot 1: moe_flash (Nvfp4MoeSmallM_Flash, M <= 16)
# ---------------------------------------------------------------------------
# H54: stands for the BYPASSED top-k output when the fused router+route kernel serves the call
_H54_FUSED_ROUTE = object()


def _h54_fused_route_ok(moe_module: Any, hidden_states: torch.Tensor) -> bool:
    """The call routes on SGLang's BYPASSED path (mega route kernel) with no expert remapping and the
    fused router+route kernel serves its shape (SGLang's own tiny_mma router at this M)."""
    rt = get_mega_moe_flash_runtime()
    if rt is None or getattr(rt, "router_fused", None) is None:
        return False
    try:
        from sglang.srt.layers.moe import topk as _T

        topk = moe_module.topk
        if topk.topk_config.output_format != _T.TopKOutputFormat.BYPASSED:
            return False
        _, info = topk._resolve_routing_inputs(None, None)
        if info is not None and (
            _T.is_expert_remapping_enabled() or info.ep_dispatch_algorithm in ("fake", "lp")
        ):
            return False
        if int(hidden_states.shape[0]) <= rt.fused_route_max_m:
            return False
        return rt.router_fused_serves(
            moe_module.gate, hidden_states, get_routing_bias(moe_module)
        )
    except Exception:  # noqa: BLE001
        return False


def _launch_mega_moe_fp32(
    rt: Any,
    moe_module: Any,
    hidden_states: torch.Tensor,
    topk_output: Any,
    router_logits: Optional[torch.Tensor],
    fused_done: bool = False,
) -> torch.Tensor:
    from sglang.srt.layers.moe.topk import TopKOutputFormat

    if topk_output is _H54_FUSED_ROUTE:
        if not agentx.C1:
            return rt.launch_moe_to_fp32(
                layer=moe_module.experts,
                hidden_states=hidden_states,
                router_logits=None,
                routing_bias=get_routing_bias(moe_module),
                routed_scaling_factor=float(moe_module.routed_scaling_factor),
                fused_gate=True if fused_done else moe_module.gate,
            )
        else:
            return rt.launch_moe_to_fp32(
                layer=moe_module.experts,
                hidden_states=hidden_states,
                router_logits=None,
                routing_bias=get_routing_bias(moe_module),
                routed_scaling_factor=float(moe_module.routed_scaling_factor),
                fused_gate=True if fused_done else moe_module.gate,
                shared_experts=getattr(moe_module, "shared_experts", None),
            )
    if topk_output.format == TopKOutputFormat.BYPASSED:
        logits = (
            router_logits
            if router_logits is not None
            else getattr(topk_output, "router_logits", None)
        )
        return rt.launch_moe_to_fp32(
            layer=moe_module.experts,
            hidden_states=hidden_states,
            router_logits=logits,
            routing_bias=get_routing_bias(moe_module),
            routed_scaling_factor=float(moe_module.routed_scaling_factor),
        )
    if topk_output.format == TopKOutputFormat.STANDARD:
        topk = getattr(moe_module, "topk", None)
        tc = getattr(topk, "topk_config", None) if topk is not None else None
        fused_in_topk = bool(
            getattr(tc, "apply_routed_scaling_factor_on_output", False)
        )
        std_scale = 1.0 if fused_in_topk else float(moe_module.routed_scaling_factor)
        return rt.launch_moe_to_fp32(
            layer=moe_module.experts,
            hidden_states=hidden_states,
            router_logits=None,
            routing_bias=None,
            routed_scaling_factor=std_scale,
            topk_ids=topk_output.topk_ids,
            topk_weights=topk_output.topk_weights,
        )
    raise RuntimeError(
        f"Nvfp4MoeSmallM_Flash received unexpected topk_output.format={topk_output.format!r}"
    )


_SE_MODE = os.environ.get("SGLANG_NVIDIA_MEGA_SE_MODE", "alt").strip().lower() or "alt"
# early/serial only up to this many rows (K5 B<=2): at M=18/24 early costs +0.2/+0.26 ms (s5, router squeezed)
_SE_EARLY_MAX_M = int(os.environ.get("SGLANG_NVIDIA_MEGA_SE_EARLY_MAX_M", "12") or 12)
if _SE_MODE not in ("alt", "early", "serial"):
    raise ValueError(f"SGLANG_NVIDIA_MEGA_SE_MODE must be alt|early|serial, got {_SE_MODE!r}")


# ---------------------------------------------------------------------------
# H145 (SGLANG_NVIDIA_MEGA_MOE_FIRST_CALL_WARM): the first MoE engine call of a forward runs ~10 us long in every
# nsys (TP8 and TP4). Every later engine accumulates into out_fp32 lines that the previous boundary kernel has
# just read and zeroed (L2-hot); the first one (layer 3, after the dense layers and ~650 us of draft) finds them
# cold since the previous forward's terminal finalize. Warm them by re-zeroing the (already zero) buffer:
#   1: on a side stream forked at the first MoE layer's FFN(L-1)->Attn(L) boundary, joined before its engine;
#   2: on the current stream right before the first MoE launch (probe only; serial).
# Writes zeros into a zero buffer: outputs bit-identical.
_H145_MOEWARM = int(os.environ.get("SGLANG_NVIDIA_MEGA_MOE_FIRST_CALL_WARM", "0") or 0)
_H145_WARM = {"first_lid": None, "stream": None, "pending": False, "logged": False}


def _h145_is_first_moe(layer) -> bool:
    mlp = getattr(layer, "mlp", None)
    if mlp is None or not hasattr(mlp, "experts"):
        return False
    lid = getattr(layer, "layer_id", None)
    if not isinstance(lid, int) or lid < 1:
        return False
    if _H145_WARM["first_lid"] is None or lid < _H145_WARM["first_lid"]:
        _H145_WARM["first_lid"] = lid  # the lowest MoE layer seen (the target's first; the draft's is higher)
    return lid == _H145_WARM["first_lid"]


def _h145_warm_fork(layer, num_rows: int) -> None:
    if _H145_MOEWARM != 1 or num_rows <= 0 or num_rows > 32 or not _h145_is_first_moe(layer):
        return
    rt = get_mega_moe_flash_runtime()
    if rt is None:
        return
    if _H145_WARM["stream"] is None:
        _H145_WARM["stream"] = torch.cuda.Stream()
    s = _H145_WARM["stream"]
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        rt.out_fp32.zero_()
    _H145_WARM["pending"] = True
    if not _H145_WARM["logged"]:
        _H145_WARM["logged"] = True
        logger.info("H145 MOEWARM=1: out_fp32 warmed on a side stream at layer %s", _H145_WARM["first_lid"])


def _h145_warm_join(moe_module, rt, m: int) -> None:
    if _H145_MOEWARM == 1:
        if _H145_WARM["pending"]:
            _H145_WARM["pending"] = False
            torch.cuda.current_stream().wait_stream(_H145_WARM["stream"])
    elif _H145_MOEWARM == 2 and 0 < m <= 32:
        lid = getattr(moe_module, "layer_id", None)
        if isinstance(lid, int) and lid >= 1:
            if _H145_WARM["first_lid"] is None or lid < _H145_WARM["first_lid"]:
                _H145_WARM["first_lid"] = lid
            if lid == _H145_WARM["first_lid"]:
                rt.out_fp32.zero_()


def _run_mega_moe_flash(
    self,
    hidden_states: torch.Tensor,
    gemm_output_zero_allocator: Any,
    *,
    use_dual_stream: bool,
    skip_shared_experts: bool,
    topk_output: Any,
    router_logits: Optional[torch.Tensor] = None,
    pre_shared: Any = None,
) -> Any:
    from sglang.srt.distributed.communication_op import (
        tensor_model_parallel_all_reduce,
    )
    from sglang.srt.runtime_context import get_forward

    rt = get_mega_moe_flash_runtime()
    assert rt is not None
    m = int(hidden_states.shape[0])
    if _H145_MOEWARM:
        _h145_warm_join(self, rt, m)
    has_shared_output = (
        not skip_shared_experts
        and m > 0
        and getattr(self, "num_fused_shared_experts", 0) == 0
        and getattr(self, "shared_experts", None) is not None
    )
    current_stream = torch.cuda.current_stream()

    fused_done = False
    if topk_output is _H54_FUSED_ROUTE and rt.router_fused_fork_after:
        # H54: as the router GEMM today, the fused router+route precedes the shared-expert fork
        rt.launch_router_fused(
            self.gate,
            hidden_states,
            get_routing_bias(self),
            float(self.routed_scaling_factor),
        )
        fused_done = True

    if pre_shared is not None:
        # H47 SE_MODE early/serial: the shared expert was issued before the router (see
        # _around_moe_forward_dual_stream); its alt-stream join (early) is the caller's.
        out_fp32 = _launch_mega_moe_fp32(
            rt, self, hidden_states, topk_output, router_logits, fused_done
        )
        shared_output, se_stream = pre_shared
        if se_stream is not None:
            current_stream.wait_stream(se_stream)
    elif (
        use_dual_stream
        and has_shared_output
        and getattr(self, "alt_stream", None) is not None
    ):
        self.alt_stream.wait_stream(current_stream)
        out_fp32 = _launch_mega_moe_fp32(
            rt, self, hidden_states, topk_output, router_logits, fused_done
        )
        with torch.cuda.stream(self.alt_stream):
            shared_output = self._forward_shared_experts(
                hidden_states, gemm_output_zero_allocator
            )
        current_stream.wait_stream(self.alt_stream)
    else:
        out_fp32 = _launch_mega_moe_fp32(
            rt, self, hidden_states, topk_output, router_logits, fused_done
        )
        shared_output = (
            self._forward_shared_experts(hidden_states, gemm_output_zero_allocator)
            if has_shared_output
            else None
        )

    _record_invocation("moe_flash")
    shared_tp1 = bool(getattr(self, "_shared_expert_tp1", False))

    if has_shared_output and not shared_tp1 and get_forward().defer_moe_finalize:
        reduce_results = bool(self.reduce_results)

        def _finish_deferred(
            _rt=rt,
            _fp32=out_fp32,
            _sh=shared_output,
            _reduce=reduce_results,
        ) -> torch.Tensor:
            out = _rt.finalize_fp32_to_bf16(_fp32, _sh)
            if _reduce:
                out = tensor_model_parallel_all_reduce(out)
            return out

        return MegaFp32DeferredFinalize(
            out_fp32=out_fp32,
            gated_shared_output=shared_output,
            m=m,
            finish=_finish_deferred,
        )

    final_hidden_states = rt.finalize_fp32_to_bf16(
        out_fp32, None if shared_tp1 else shared_output
    )
    if _HEAD_PF_MB and m == 6 and has_shared_output and not shared_tp1:
        _issue_head_prefetch(self)
    if self.reduce_results:
        final_hidden_states = tensor_model_parallel_all_reduce(final_hidden_states)
    if (
        shared_tp1
        and shared_output is not None
        and (
            self.reduce_results
            or (
                hasattr(self, "_adds_replicated_output")
                and self._adds_replicated_output()
            )
        )
    ):
        final_hidden_states = final_hidden_states + shared_output
    return final_hidden_states


def _moe_call_handback_reason(
    moe_module: Any,
    hidden_states: torch.Tensor,
    kwargs: dict[str, Any],
    *,
    force_bypass: bool,
) -> Optional[str]:
    if getattr(moe_module, "is_hash", False):
        return "hash_moe"
    if kwargs.get("num_token_non_padded") is not None:
        return "num_token_non_padded"
    if kwargs.get("use_vision_topk", False):
        return "use_vision_topk"
    if kwargs.get("return_moe_output", False):
        return "return_moe_output"
    if kwargs.get("leave_output_sum", False):
        return "leave_output_sum"
    return mega_nvfp4_moe_handback_reason(
        moe_module, hidden_states, force_bypass=force_bypass
    )


def _around_moe_forward_dual_stream(
    original,
    self,
    hidden_states: torch.Tensor,
    gemm_output_zero_allocator: Any = None,
    *args,
    **kwargs,
):
    if "moe_flash" not in _ACTIVE_SLOTS or id(self) not in _MOE_FLASH_MODULES:
        return original(
            self, hidden_states, gemm_output_zero_allocator, *args, **kwargs
        )

    from sglang.srt.runtime_context import get_forward

    bypass = bool(get_forward().flashinfer_trtllm_bypass)
    reason = _moe_call_handback_reason(self, hidden_states, kwargs, force_bypass=bypass)
    if reason is not None:
        _log_handback_once("moe_flash", reason)
        return original(
            self, hidden_states, gemm_output_zero_allocator, *args, **kwargs
        )

    # H47: SGLANG_NVIDIA_MEGA_SE_MODE places the shared expert (BF16 gate_up / act / down):
    #   alt (default): alt stream, issued after the routed engine launch (stock order);
    #   early: alt stream, forked before the router GEMV, so its GEMMs run under the router/route
    #          chain (HBM mostly idle) and leave the SMs before the engine needs them;
    #   serial: main stream, before the router. Same kernels and shapes in every mode (numerics unchanged).
    pre_shared = None
    se_mode = _SE_MODE
    if (
        se_mode != "alt"
        and 0 < int(hidden_states.shape[0]) <= _SE_EARLY_MAX_M
        and getattr(self, "num_fused_shared_experts", 0) == 0
        and getattr(self, "shared_experts", None) is not None
    ):
        cur = torch.cuda.current_stream()
        alt = getattr(self, "alt_stream", None)
        if se_mode == "early" and alt is not None:
            alt.wait_stream(cur)
            with torch.cuda.stream(alt):
                sh = self._forward_shared_experts(hidden_states, gemm_output_zero_allocator)
            pre_shared = (sh, alt)
        else:
            sh = self._forward_shared_experts(hidden_states, gemm_output_zero_allocator)
            pre_shared = (sh, None)

    if _h54_fused_route_ok(self, hidden_states):
        router_logits = None
        topk_output = _H54_FUSED_ROUTE
    else:
        router_logits = self.gate(hidden_states, gemm_output_zero_allocator)
        if bypass:
            topk_output = self.topk.forward_cuda(hidden_states, router_logits)
        else:
            topk_output = self.topk(hidden_states, router_logits)

    return _run_mega_moe_flash(
        self,
        hidden_states,
        gemm_output_zero_allocator,
        use_dual_stream=True,
        skip_shared_experts=False,
        topk_output=topk_output,
        router_logits=router_logits,
        pre_shared=pre_shared,
    )


def _around_moe_forward_normal(
    original,
    self,
    hidden_states: torch.Tensor,
    gemm_output_zero_allocator: Any = None,
    *args,
    **kwargs,
):
    if "moe_flash" not in _ACTIVE_SLOTS or id(self) not in _MOE_FLASH_MODULES:
        return original(
            self, hidden_states, gemm_output_zero_allocator, *args, **kwargs
        )

    reason = _moe_call_handback_reason(self, hidden_states, kwargs, force_bypass=False)
    if reason is not None:
        _log_handback_once("moe_flash", reason)
        return original(
            self, hidden_states, gemm_output_zero_allocator, *args, **kwargs
        )

    if _h54_fused_route_ok(self, hidden_states):
        router_logits = None
        topk_output = _H54_FUSED_ROUTE
    else:
        router_logits = self.gate(hidden_states, gemm_output_zero_allocator)
        topk_output = self.topk(hidden_states, router_logits)

    return _run_mega_moe_flash(
        self,
        hidden_states,
        gemm_output_zero_allocator,
        use_dual_stream=False,
        skip_shared_experts=bool(kwargs.get("skip_shared_experts", False)),
        topk_output=topk_output,
        router_logits=router_logits,
    )


# ---------------------------------------------------------------------------
# Slot 2: oneshot_ar_mhc (fused 1-shot sentinel AR + single-pass mHC, M <= 32)
# ---------------------------------------------------------------------------
def _stash_deferred_ffn(stream: Any, prev_mhc_state: Any, owed: Any) -> None:
    global _DEFERRED_FFN
    _DEFERRED_FFN = (id(stream), prev_mhc_state, owed)


def _pop_deferred_ffn(stream: Any) -> Optional[tuple[Any, Any]]:
    global _DEFERRED_FFN
    if _DEFERRED_FFN is None or _DEFERRED_FFN[0] != id(stream):
        return None
    _, prev_mhc_state, owed = _DEFERRED_FFN
    _DEFERRED_FFN = None
    return prev_mhc_state, owed


def _materialize_deferred_ffn(stream: Any, prev_mhc_state: Any, owed: Any) -> None:
    from sglang.srt.distributed.communication_op import (
        tensor_model_parallel_all_reduce,
    )
    from sglang.srt.layers.layer_boundary.output import DeferredFinalize

    if isinstance(owed, DeferredFinalize):
        completed = owed.complete()
    else:
        partial = owed.partial if hasattr(owed, "partial") else owed
        completed = tensor_model_parallel_all_reduce(partial)
    rt = get_oneshot_ar_mhc_runtime()
    if rt is not None and hasattr(rt, "finalize_comb"):
        # opt/ar-mhc deferred Sinkhorn: the boundary kernel may have left raw comb logits.
        prev_mhc_state.h_res = rt.finalize_comb(prev_mhc_state.h_res)
    stream.residual = prev_mhc_state.apply_post(completed, stream.residual)
    prev_mhc_state.clear_coefficients()


def _is_moe_deferred(owed: Any) -> bool:
    from sglang.srt.layers.layer_boundary.output import DeferredFinalize

    return (
        isinstance(owed, DeferredFinalize)
        and hasattr(owed, "routed_output")
        and hasattr(owed, "expert_weights")
        and hasattr(owed, "permuted_indices")
    )


def _owed_num_tokens(owed: Any, fallback: torch.Tensor) -> int:
    if isinstance(owed, MegaFp32DeferredFinalize):
        return int(owed.m)
    if _is_moe_deferred(owed):
        return int(owed.m)
    if hasattr(owed, "partial") and isinstance(owed.partial, torch.Tensor):
        return int(owed.partial.shape[0])
    if isinstance(owed, torch.Tensor):
        return int(owed.shape[0])
    return int(fallback.shape[0])


def _decoder_layer_handback_reason(
    layer: Any,
    rt: Any,
    hidden_states: torch.Tensor,
    forward_batch: Any,
    deferred: Optional[tuple[Any, Any]],
    capture_output: Any,
) -> Optional[str]:
    from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled
    from sglang.srt.layers.layer_boundary import get_attn_tp_context
    from sglang.srt.runtime_context import get_exec, get_forward

    if rt is None:
        return "runtime_unavailable"
    if capture_output is not None:
        return "capture_output"
    if get_forward().sp_active:
        return "sp_active"
    if get_attn_tp_context().input_scattered:
        return "input_scattered"
    if is_batch_invariant_mode_enabled():
        return "batch_invariant_mode"
    if get_exec().comm.enable_quant_communications:
        return "quant_communications"
    uses_rt = getattr(layer.ffn_boundary, "uses_row_transport", None)
    if uses_rt is not None and uses_rt(forward_batch):
        return "uses_row_transport"
    m = (
        _owed_num_tokens(deferred[1], hidden_states)
        if deferred is not None
        else int(hidden_states.shape[0])
    )
    if not rt.supports_m(m):
        return f"m_out_of_range(m={m},max_m={rt.max_m})"
    return None



if agentx.MULTI_NODE_C1:
    if agentx.TP8_C1:
        # The scope binds one persistent projection to the immediately following
        # mHC exchange. Other consumers of KDA must retain the ordinary send path.
        @dataclasses.dataclass
        class _Mcast8:
            module: Any
            runtime: Any
            output: Optional[torch.Tensor] = None


        _MCAST8 = ContextVar("_MCAST8", default=None)


        def _mcast8_context(layer, rt, rows, batch):
            if rows != 6 or rt.tp_size != 8 or not rt.tp8_cluster or not rt.use_pdl:
                return None
            kp = _KDA_PERSIST.get(id(layer.self_attn))
            if kp is None or not kp.mcast8_ready or not batch.forward_mode.is_target_verify():
                return None
            if not rt.defer_sinkhorn or float(layer.config.hc_eps) != 1.e-6:
                return None
            from sglang.srt.runtime_context import get_parallel

            if get_parallel().attn_cp_size != 1 or not rt.ext_cl.kda_mcast8_ready(rt.ring_cl):
                return None
            return _Mcast8(layer.self_attn, rt)


        def _mcast8_forward(link, kp, x, ops):
            if link.output is not None:
                raise RuntimeError("duplicate projection for one mHC consumer")
            rt = link.runtime
            handoff = (rt.ext_cl, rt.ring_cl, rt.row_steps_cl)
            link.output = kp.run(x, **ops, mcast8=handoff)
            return link.output
    else:
        # The scope binds one persistent projection to the immediately following
        # mHC exchange. Other consumers of KDA must retain the ordinary send path.
        @dataclasses.dataclass
        class _Mcast16:
            module: Any
            runtime: Any
            output: Optional[torch.Tensor] = None


        _MCAST16 = ContextVar("_MCAST16", default=None)


        def _mcast16_context(layer, rt, rows, batch):
            if rows != 6 or rt.tp_size != 16 or rt.max_m < 6 or not rt.use_pdl:
                return None
            kp = _KDA_PERSIST.get(id(layer.self_attn))
            if kp is None or not kp.mcast16_ready or not batch.forward_mode.is_target_verify():
                return None
            if not rt.defer_sinkhorn or float(layer.config.hc_eps) != 1.e-6:
                return None
            from sglang.srt.runtime_context import get_parallel

            if get_parallel().attn_cp_size != 1 or not rt.ext.kda_mcast16_ready(rt.ring_id):
                return None
            return _Mcast16(layer.self_attn, rt)


        def _mcast16_forward(link, kp, x, ops):
            if link.output is not None:
                raise RuntimeError("duplicate projection for one mHC consumer")
            rt = link.runtime
            handoff = (rt.ext, rt.ring_id, rt.row_steps)
            link.output = kp.run(x, **ops, mcast16=handoff)
            return link.output


def _around_glm5_next_decoder_layer_forward(
    original,
    self,
    positions: torch.Tensor,
    hidden_states: torch.Tensor,
    forward_batch: Any,
    zero_allocator: Any = None,
    gemm_output_zero_allocator: Any = None,
    prev_topk_indices: Optional[torch.Tensor] = None,
    capture_output: Any = None,
):
    from sglang.srt.layers.layer_boundary import get_attn_tp_context
    from sglang.srt.layers.layer_boundary.prepare import AttentionInputs
    from sglang.srt.layers.layer_boundary.residual.batch import stream_of
    from sglang.srt.runtime_context import get_forward

    stream = stream_of(forward_batch)
    deferred = _pop_deferred_ffn(stream)

    my_mhc_state = _MHC_LAYER_STATES.get(id(self))
    if "oneshot_ar_mhc" not in _ACTIVE_SLOTS or my_mhc_state is None:
        if deferred is not None:
            _materialize_deferred_ffn(stream, deferred[0], deferred[1])
            hidden_states = stream.residual
        out = original(
            self,
            positions,
            hidden_states,
            forward_batch,
            zero_allocator=zero_allocator,
            gemm_output_zero_allocator=gemm_output_zero_allocator,
            prev_topk_indices=prev_topk_indices,
            capture_output=capture_output,
        )
        _pf_join()  # a hooked sub-module (KDA) may have prefetched
        return out

    rt = get_oneshot_ar_mhc_runtime()
    reason = _decoder_layer_handback_reason(
        self, rt, hidden_states, forward_batch, deferred, capture_output
    )
    if reason is not None:
        _log_handback_once("oneshot_ar_mhc", reason)
        if deferred is not None:
            _materialize_deferred_ffn(stream, deferred[0], deferred[1])
            hidden_states = stream.residual
        out = original(
            self,
            positions,
            hidden_states,
            forward_batch,
            zero_allocator=zero_allocator,
            gemm_output_zero_allocator=gemm_output_zero_allocator,
            prev_topk_indices=prev_topk_indices,
            capture_output=capture_output,
        )
        _pf_join()  # a hooked sub-module (KDA) may have prefetched
        return out

    # 1. FFN(L-1) -> Attn(L) boundary.
    num_rows = (
        _owed_num_tokens(deferred[1], hidden_states)
        if deferred is not None
        else int(hidden_states.shape[0])
    )
    if _H145_MOEWARM == 1:
        _h145_warm_fork(self, num_rows)
    if deferred is not None:
        # The boundary kernel is latency-bound: warm L2 with Attn(L)'s first weights meanwhile
        # (not for a persistent KDA layer: it streams its own qkvbfg weights under the boundary).
        if not _kda_persist_takes(getattr(self, "self_attn", None), num_rows):
            _pf_issue(self, "attn", num_rows)
        _idxk_issue(self, forward_batch, prev_topk_indices, num_rows)
        prev_mhc_state, owed = deferred
        boundary_kw = dict(
            residual=stream.residual,
            prev_post=prev_mhc_state.h_post,
            prev_comb=prev_mhc_state.h_res,
            hc_fn=self.hc_attn_fn,
            hc_scale=self.hc_attn_scale,
            hc_base=self.hc_attn_base,
            norm_weight=self.input_layernorm.weight.data,
            rms_eps=self.config.rms_norm_eps,
            hc_eps=self.config.hc_eps,
            norm_eps=self.input_layernorm.variance_epsilon,
            hc_post_mult=ONESHOT_AR_MHC_POST_MULT,
        )
        if isinstance(owed, MegaFp32DeferredFinalize):
            x_normed, residual_out, next_comb, next_post = rt.run_deferred_fp32_ar_mhc(
                moe_fp32=owed.out_fp32[: owed.m],
                shared_output=owed.gated_shared_output,
                **boundary_kw,
            )
        elif _is_moe_deferred(owed):
            x_normed, residual_out, next_comb, next_post = rt.run_deferred_moe_ar_mhc(
                routed_output=owed.routed_output,
                expert_weights=owed.expert_weights,
                permuted_indices=owed.permuted_indices,
                shared_output=owed.gated_shared_output,
                **boundary_kw,
            )
        else:
            x_local = owed.partial if hasattr(owed, "partial") else owed
            x_normed, residual_out, next_comb, next_post = rt.run_ar_mhc(
                x_local=x_local,
                **boundary_kw,
            )
        _record_invocation("oneshot_ar_mhc")
        prev_mhc_state.clear_coefficients()
        my_mhc_state.h_res = next_comb
        my_mhc_state.h_post = next_post
        stream.residual = residual_out
        hidden_states = x_normed
        qkv_latent_func = self.attn_boundary.plan.qkv_latent_func
        if qkv_latent_func is not None:
            get_attn_tp_context().set_attn_inputs(
                AttentionInputs(hidden_states, forward_batch, qkv_latent_func)
            )
    else:
        hidden_states = self.attn_boundary.prepare(
            hidden_states, forward_batch, capture=capture_output
        )

    if agentx.TP8_C1:
        # 2. Attention stage (returns unreduced TP partial).
        link = _mcast8_context(self, rt, num_rows, forward_batch)
        token = _MCAST8.set(link)
        try:
            attn_out, topk_indices = self._run_attn(
                positions=positions,
                hidden_states=hidden_states,
                forward_batch=forward_batch,
                zero_allocator=zero_allocator,
                input_on_attn_tp_slices=self.attn_boundary.input_on_attn_tp_slices,
                prev_topk_indices=prev_topk_indices,
            )
        finally:
            _MCAST8.reset(token)
    elif agentx.TP16_C1:
        # 2. Attention stage (returns unreduced TP partial).
        link = _mcast16_context(self, rt, num_rows, forward_batch)
        token = _MCAST16.set(link)
        try:
            attn_out, topk_indices = self._run_attn(
                positions=positions,
                hidden_states=hidden_states,
                forward_batch=forward_batch,
                zero_allocator=zero_allocator,
                input_on_attn_tp_slices=self.attn_boundary.input_on_attn_tp_slices,
                prev_topk_indices=prev_topk_indices,
            )
        finally:
            _MCAST16.reset(token)
    else:
        # 2. Attention stage (returns unreduced TP partial).
        attn_out, topk_indices = self._run_attn(
            positions=positions,
            hidden_states=hidden_states,
            forward_batch=forward_batch,
            zero_allocator=zero_allocator,
            input_on_attn_tp_slices=self.attn_boundary.input_on_attn_tp_slices,
            prev_topk_indices=prev_topk_indices,
        )
    get_attn_tp_context().clear_attn_inputs()

    # 3. Attn(L) -> FFN(L) boundary.
    attn_local = attn_out.partial if hasattr(attn_out, "partial") else attn_out
    if agentx.MULTI_NODE_C1:
        if link is not None and link.output is not None and link.output is not attn_local:
            if agentx.TP8_C1:
                raise RuntimeError("TP8 KDA output reordered before multicast consumer")
            else:
                raise RuntimeError("TP16 KDA output reordered before multicast consumer")
    _pf_issue(self, "ffn", num_rows)
    x_normed, residual_out, next_comb, next_post = rt.run_ar_mhc(
        x_local=attn_local,
        residual=stream.residual,
        prev_post=my_mhc_state.h_post,
        prev_comb=my_mhc_state.h_res,
        hc_fn=self.hc_ffn_fn,
        hc_scale=self.hc_ffn_scale,
        hc_base=self.hc_ffn_base,
        norm_weight=self.post_attention_layernorm.weight.data,
        rms_eps=self.config.rms_norm_eps,
        hc_eps=self.config.hc_eps,
        norm_eps=self.post_attention_layernorm.variance_epsilon,
        hc_post_mult=ONESHOT_AR_MHC_POST_MULT,
        # The terminal layer's FFN boundary is finished by SGLang (hc_post on h_res): keep it final.
        next_comb_raw_ok=not bool(self.ffn_boundary.plan.terminal),
    )
    if agentx.MULTI_NODE_C1 and link is not None and link.output is not None:
        agentx.log_dispatch_once(
            "armhc_tp8_relay" if agentx.TP8_C1 else "armhc_tp16_relay",
            __file__, rows=num_rows, tp=rt.tp_size,
        )
    _record_invocation("oneshot_ar_mhc")
    my_mhc_state.h_res = next_comb
    my_mhc_state.h_post = next_post
    stream.residual = residual_out

    # 4. FFN stage.
    is_last = bool(self.ffn_boundary.plan.terminal)
    mlp_alloc = gemm_output_zero_allocator if hasattr(self.mlp, "experts") else None
    with get_forward().scoped(defer_moe_finalize=not is_last):
        mlp_out = None
        if not agentx.C1:
            if (
                _GLM53_DENSE_TP4 and num_rows in (6, 12, 18, 24, 30) and not hasattr(self.mlp, "experts")
                and forward_batch.forward_mode.is_target_verify() and not get_forward().sp_active
            ):
                from ..sm103.glm53_dense_act import try_mlp

                mlp_out = try_mlp(self.mlp, x_normed)
                if mlp_out is not None:
                    _record_invocation("dense_tp4")
        else:
            if (
                _GLM53_DENSE_M6 and num_rows == 6 and not hasattr(self.mlp, "experts")
                and forward_batch.forward_mode.is_target_verify() and not get_forward().sp_active
            ):
                from ..sm103.glm53_dense_act import try_mlp

                mlp_out = try_mlp(self.mlp, x_normed)
                if mlp_out is not None:
                    _record_invocation("dense_m6")
        if mlp_out is None:
            mlp_out = self.mlp(x_normed, forward_batch, mlp_alloc)

    # Every prefetch of this layer retired long ago; join so a graph capture closes cleanly.
    _pf_join()
    if not is_last:
        _stash_deferred_ffn(stream, my_mhc_state, mlp_out)
        return (stream.residual, topk_indices)

    hidden_states = self.ffn_boundary.finish(mlp_out, forward_batch)
    return (hidden_states, topk_indices)


# ---------------------------------------------------------------------------
# Slot 3: kda_cluster (SM103 CTA-cluster KDA verify)
# ---------------------------------------------------------------------------
_KDA_LMK: list[int] = []


def _kda_lmk() -> int:
    """KDA cluster level from SGLANG_NVIDIA_MEGA_KDA_CLUSTER_REQUEST_RING / _FOLD_GATE_PROJ (read once; see kda_cluster_integration.py)."""
    if not _KDA_LMK:
        from sgl_nvidia_mega.glm5_next.sm103.kda.kda_cluster_integration import (
            kda_lmk_level,
        )

        _KDA_LMK.append(kda_lmk_level())
    return _KDA_LMK[0]


# SGLANG_NVIDIA_MEGA_KDA_EARLY_HANDBACK=1: when the KDA backend is known to hand the verify back
# for a static reason (the ReplaySSM request ring), hand the whole linear-attention forward back
# at layer level instead. The layer-level hook path would otherwise run SGLang's verify with two
# extra .contiguous() copies (f_a, g_a) and two separate f_b / g_b GEMMs, where SGLang's own
# forward runs one strided bmm for both (fused_fg_b_proj). Same math (K=128 BF16 GEMMs, FP32
# accumulate; only the cuBLAS kernel choice may differ), 3 kernels fewer per KDA layer.
KDA_EARLY_HANDBACK_ENV = "SGLANG_NVIDIA_MEGA_KDA_EARLY_HANDBACK"
_KDA_EARLY_HANDBACK = os.environ.get(KDA_EARLY_HANDBACK_ENV, "0").strip() not in ("", "0")


def _kda_static_verify_handback(forward_batch: Any) -> Optional[str]:
    backend = getattr(forward_batch, "attn_backend", None)
    lin = getattr(backend, "linear_attn_backend", backend)
    pool = getattr(lin, "state_pool", None)
    if _kda_lmk() >= 1:
        # lev3: the layer megakernel (KDA cluster level >= 1) takes the request ring itself;
        # it supersedes the early handback (both target the same kernels), so never hand back here.
        return None
    if pool is not None and bool(getattr(pool, "replayssm_request_ring", False)):
        return "replayssm_request_ring(layer-level early handback)"
    return None


def _linear_attn_handback_reason(
    module: Any, router: Any, hidden_states: torch.Tensor, forward_batch: Any
) -> Optional[str]:
    if forward_batch.forward_mode.is_idle():
        return "forward_mode=idle"
    if not forward_batch.forward_mode.is_target_verify():
        return "forward_mode!=target_verify"
    if _KDA_EARLY_HANDBACK:
        static_reason = _kda_static_verify_handback(forward_batch)
        if static_reason is not None:
            return static_reason
    if getattr(forward_batch, "ragged_verify_layout", None) is not None:
        return "ragged_verify_layout"
    if getattr(forward_batch, "spec_info", None) is None:
        return "missing_spec_info"
    if not hasattr(module, "fused_fg_b_proj"):
        return "missing_fused_fg_b_proj"

    from sglang.srt.runtime_context import get_exec

    if not bool(get_exec().mamba.enable_linear_replayssm_spec):
        return "replayssm_disabled"

    q_w = int(forward_batch.spec_info.draft_token_num)
    b_req = int(forward_batch.batch_size)
    if (
        router.can_use_cluster(
            requests=b_req,
            queries=q_w,
            replayssm_on=True,
            ragged=False,
            device=hidden_states.device,
        )
        is None
    ):
        return f"cluster_unsupported(requests={b_req},queries={q_w})"
    return None


def _around_glm5_next_linear_attn_forward(
    original,
    self,
    hidden_states: torch.Tensor,
    forward_batch: Any,
    **kwargs,
):
    router = _KDA_ROUTERS.get(id(self))
    if _KDA_PERSIST_GCHECK and not torch.cuda.is_current_stream_capturing():
        _kda_gcheck_report()
    if "kda_cluster" not in _ACTIVE_SLOTS or router is None:
        return original(self, hidden_states, forward_batch, **kwargs)

    reason = _linear_attn_handback_reason(self, router, hidden_states, forward_batch)
    if reason is not None:
        _log_handback_once("kda_cluster", reason)
        return original(self, hidden_states, forward_batch, **kwargs)

    kp = _KDA_PERSIST.get(id(self))
    if kp is not None:
        out = _kda_persist_forward(self, kp, hidden_states, forward_batch)
        if out is not None:
            return out

    from sglang.srt.layers.cp.interleave import (
        cp_interleave_to_sequence_order,
        cp_sequence_to_interleave_order,
    )

    gathered_rows = hidden_states.shape[0]
    hidden_states = cp_interleave_to_sequence_order(hidden_states, forward_batch)

    if getattr(self, "do_fuse_qkvbfg", False):
        fused_states = self.fused_qkvbfg_a_proj(hidden_states)
        mixed_qkv, beta, fg_a_states = torch.split(
            fused_states, self.split_sizes, dim=-1
        )
    else:
        mixed_qkv, _ = self.qkv_proj(hidden_states)
        fused_states = self.fused_bfg_a_proj(hidden_states)
        beta, fg_a_states = torch.split(fused_states, self.bfg_split_sizes, dim=-1)

    # The KDA cluster core after this GEMM is latency-bound: warm L2 with o_proj meanwhile
    # (joined at the end of the decoder layer).
    _pf_issue(self, "oproj", int(hidden_states.shape[0]))
    if _kda_lmk() >= 2:
        # Strided views (16-B aligned rows); the cluster kernel and its folded g_b read them.
        f_a = fg_a_states[:, : self.head_dim]
        g_a = fg_a_states[:, self.head_dim :]
    else:
        f_a = fg_a_states[:, : self.head_dim].contiguous()
        g_a = fg_a_states[:, self.head_dim :].contiguous()

    attn_key = id(self.attn)
    _KDA_CLUSTER_INPUTS[attn_key] = (router, f_a, g_a)
    _KDA_CLUSTER_CONSUMED.discard(attn_key)
    try:
        core_attn_out = self.attn(
            forward_batch,
            mixed_qkv=mixed_qkv,
            a=f_a.unsqueeze(0),
            b=beta.unsqueeze(0),
        )
    finally:
        _KDA_CLUSTER_INPUTS.pop(attn_key, None)

    consumed = attn_key in _KDA_CLUSTER_CONSUMED
    _KDA_CLUSTER_CONSUMED.discard(attn_key)
    if not consumed:
        g_proj_states = F.linear(g_a, router.g_b_weight)
        norm_gate = g_proj_states.unflatten(-1, (-1, self.head_dim))
        core_attn_out = self.o_norm(core_attn_out, norm_gate)
    core_attn_out = core_attn_out.squeeze(0).flatten(-2)
    return cp_sequence_to_interleave_order(
        self.o_proj(core_attn_out)[0], forward_batch, gathered_rows
    )


_KDA_PERSIST_KEEP_PF = os.environ.get("SGLANG_NVIDIA_MEGA_KDA_PERSIST_KEEP_PF", "0").strip() not in ("", "0")
# SGLANG_NVIDIA_MEGAKERNEL_KDA_PERSIST_CHECK=N: eager calls only, the first N per layer also run the separate-kernel
# path on the same inputs and log the differences (Y, ring rows, conv window); the served result is the persistent one.
_KDA_PERSIST_CHECK = int(os.environ.get("SGLANG_NVIDIA_MEGAKERNEL_KDA_PERSIST_CHECK", "0").strip() or 0)
_KDA_PERSIST_CHECKED: dict[int, int] = {}


def _kda_persist_takes(linear_attn_module: Any, num_rows: int) -> bool:
    """Whether the persistent KDA kernel will serve this layer's verify (batch 1, 5, 6 or 7 rows, built)."""
    if _KDA_PERSIST_KEEP_PF or linear_attn_module is None or not _KDA_PERSIST:
        return False
    kp = _KDA_PERSIST.get(id(linear_attn_module))
    return kp is not None and num_rows in _kda_persist_tokens() and kp.ready(num_rows)


def _kda_persist_tokens() -> tuple:
    from sgl_nvidia_mega.glm5_next.sm103.kda.persist import SUPPORTED_TOKENS

    return SUPPORTED_TOKENS


def _kda_persist_operands(lin: Any, layer: Any, forward_batch: Any, seq_len: int):
    """(operands dict, None) for the persistent kernel, or (None, handback reason)."""
    from sglang.srt.layers.attention.linear.utils import (
        select_verify_intermediate_state_indices,
    )

    fm = getattr(lin, "forward_metadata", None)
    if fm is None or getattr(fm, "query_start_loc", None) is None:
        return None, "persist:no_forward_metadata"
    if int(fm.query_start_loc.shape[0]) - 1 != 1:
        return None, f"persist:requests={int(fm.query_start_loc.shape[0]) - 1}"
    draft = int(forward_batch.spec_info.draft_token_num)
    if seq_len != draft or draft not in _kda_persist_tokens():
        return None, f"persist:rows={seq_len},draft={draft}"
    if getattr(forward_batch, "ragged_verify_layout", None) is not None:
        return None, "persist:ragged_verify_layout"
    if fm.retrieve_parent_token is not None:
        return None, "persist:retrieve_parent_token"
    cache = lin.state_layer_cache(layer.layer_id)
    if getattr(cache, "replayssm_rawv", None) is None:
        return None, "persist:missing_replayssm_rawv"
    cache_indices = fm.mamba_cache_indices
    query_start_loc = fm.query_start_loc
    scratch = select_verify_intermediate_state_indices(
        lin.verify_intermediate_state_indices,
        forward_batch.req_pool_indices,
        lambda: cache_indices[: query_start_loc.shape[0] - 1] >= 0,
        lin.req_to_token_pool.size,
    )
    ring_rows = cache_indices
    if lin.state_pool is not None and lin.state_pool.replayssm_request_ring:
        ring_rows = getattr(fm, "replayssm_ring_indices", None)
        if ring_rows is None:
            return None, "persist:request_ring_without_rows"
    ops = dict(
        conv_state=cache.conv[0],
        ssm_state=cache.temporal,
        state_slots=cache_indices[:1],
        scratch_rows=scratch[:1],
        ring_rows=ring_rows[:1],
        conv_window=cache.intermediate_conv_window[0],
        rings=(cache.replayssm_rawv, cache.replayssm_rawk, cache.replayssm_g, cache.replayssm_beta),
    )
    return ops, None


def _kda_persist_forward(module: Any, kp: Any, hidden_states: torch.Tensor, forward_batch: Any):
    """The persistent KDA half-layer (qkvbfg + conv + recurrence + rings + gated norm + o_proj) in one launch,
    or None to hand back to the separate-kernel path."""
    from sglang.srt.layers.cp.interleave import (
        cp_interleave_to_sequence_order,
        cp_sequence_to_interleave_order,
    )

    lin = _kda_linear_backend(forward_batch)
    gathered_rows = hidden_states.shape[0]
    x = cp_interleave_to_sequence_order(hidden_states, forward_batch)
    ops, reason = _kda_persist_operands(lin, module.attn, forward_batch, int(x.shape[0]))
    if agentx.TP16_C1:
        # TP16 builds the four-head persistent kernel only at verify width six.
        if reason is None and kp.heads == 4 and int(x.shape[0]) != 6:
            reason = "persist:four_heads_require_six_rows"
    if reason is None and not x.is_contiguous():
        reason = "persist:x_not_contiguous"
    if reason is None and not kp.ready(int(x.shape[0])) and (torch.cuda.is_current_stream_capturing() or int(x.shape[0]) > 6):
        reason = "persist:kernel_not_built_before_capture"
    if reason is not None:
        _log_handback_once("kda_persist", reason)
        return None
    key = id(module)
    if _KDA_PERSIST_CHECK and not torch.cuda.is_current_stream_capturing():
        n = _KDA_PERSIST_CHECKED.get(key, 0)
        if n < _KDA_PERSIST_CHECK:
            _KDA_PERSIST_CHECKED[key] = n + 1
            _kda_persist_check(module, kp, x, ops, forward_batch)
    if _KDA_PERSIST_GCHECK:
        y = _kda_persist_gcheck(module, kp, x, ops, forward_batch)
    elif _KDA_PERSIST_BCHECK:
        y = _kda_persist_bcheck(module, kp, x, ops)
    else:
        if agentx.TP8_C1:
            link = _MCAST8.get()
            if link is not None and link.module is module:
                y = _mcast8_forward(link, kp, x, ops)
            else:
                y = kp.run(x, **ops)
        elif agentx.TP16_C1:
            link = _MCAST16.get()
            if link is not None and link.module is module:
                y = _mcast16_forward(link, kp, x, ops)
            else:
                y = kp.run(x, **ops)
        else:
            y = kp.run(x, **ops)
    _record_invocation("kda_persist")
    return cp_sequence_to_interleave_order(y, forward_batch, gathered_rows)


# SGLANG_NVIDIA_MEGAKERNEL_KDA_PERSIST_GRAPH_CHECK=1 (check arm only, slower): every verify call, eager or inside the CUDA
# graph, also runs the separate-kernel path on the same inputs (rings and conv window restored in between) and
# accumulates on the device, per layer: [calls, sum y_rel, max y_rel, max rawv_rel, max rawk_rel, max g_rel,
# max beta_rel, max cwin_rel, nan count]. The served result is the persistent one; eager forwards log the table.
_KDA_PERSIST_GCHECK = os.environ.get("SGLANG_NVIDIA_MEGAKERNEL_KDA_PERSIST_GRAPH_CHECK", "0").strip() not in ("", "0")
_KDA_GCHECK_STATS: dict[int, Any] = {}
_KDA_GCHECK_LAST = [0.0]
_KDA_GCHECK_THREAD: list = []


def _kda_persist_gcheck(module: Any, kp: Any, x: torch.Tensor, ops: dict, forward_batch: Any) -> torch.Tensor:
    router = _KDA_ROUTERS.get(id(module))
    T = int(x.shape[0])
    rawv, rawk, rg, rb = ops["rings"]
    rr = ops["ring_rows"].long().clamp(min=0)[:1]
    sr = ops["scratch_rows"].long().clamp(min=0)[:1]
    cw = ops["conv_window"]
    saved = [t.index_select(0, rr) for t in (rawv, rawk, rg, rb)] + [cw.index_select(0, sr)]
    fused = module.fused_qkvbfg_a_proj(x)
    mixed, beta, fg = torch.split(fused, module.split_sizes, dim=-1)
    on, _ = router.forward_verify(
        mixed_qkv=mixed, f_a=fg[:, : module.head_dim], g_a=fg[:, module.head_dim :], beta=beta,
        conv_state=ops["conv_state"], ssm_state=ops["ssm_state"], state_slots=ops["state_slots"],
        scratch_rows=ops["scratch_rows"], conv_window=cw, rings=ops["rings"], cu_seqlens=lin_qsl(forward_batch),
        query_width=T, ring_rows=ops["ring_rows"], fold_gate_proj=router.executor.g_b_weight is not None,
    )
    y_ref = module.o_proj(on)[0]
    ref = [t.index_select(0, rr)[:, :, :T] for t in (rawv, rawk, rg, rb)] + [cw.index_select(0, sr)[:, :T]]
    for t, sv in zip((rawv, rawk, rg, rb), saved[:4]):
        t.index_copy_(0, rr, sv)
    cw.index_copy_(0, sr, saved[4])
    y = kp.run(x, **ops)
    got = [t.index_select(0, rr)[:, :, :T] for t in (rawv, rawk, rg, rb)] + [cw.index_select(0, sr)[:, :T]]
    st = _KDA_GCHECK_STATS.get(id(module))
    if st is None and torch.cuda.is_current_stream_capturing():
        return y  # the stats buffer must exist before capture (a captured zero-fill would reset it every replay)
    if st is None:
        st = _KDA_GCHECK_STATS[id(module)] = torch.zeros(9, dtype=torch.float64, device=x.device)
        _kda_gcheck_start_reporter(x.device)

    def rel(a_, b_):
        a_, b_ = a_.double(), b_.double()
        return (a_ - b_).norm() / b_.norm().clamp(min=1e-30)

    yr = rel(y, y_ref)
    st[0] += 1
    st[1] += yr
    st[2] = torch.maximum(st[2], yr)
    for i, (g_, r_) in enumerate(zip(got, ref)):
        st[3 + i] = torch.maximum(st[3 + i], rel(g_, r_))
    st[8] += torch.isnan(y.float()).any().double()
    return y


# H90: SGLANG_NVIDIA_MEGAKERNEL_KDA_PERSIST_BITWISE_CHECK=<defs> (exactness arm only, slower): every verify call, eager or inside
# the CUDA graph, first runs a second persistent build with <defs> (e.g. the served S4) on the same live inputs,
# restores the rings and the conv window, then runs the served build, and counts on the device, per layer:
# [calls, calls with any bitwise difference, differing elements] over Y, the 4 ring rows and the conv window.
_KDA_PERSIST_BCHECK = os.environ.get("SGLANG_NVIDIA_MEGAKERNEL_KDA_PERSIST_BITWISE_CHECK", "").strip()
_KDA_BCHECK_REF: dict[int, Any] = {}
_KDA_BCHECK_STATS: dict[int, Any] = {}


def _kda_persist_bcheck(module: Any, kp: Any, x: torch.Tensor, ops: dict) -> torch.Tensor:
    ref = _KDA_BCHECK_REF.get(id(module))
    if ref is None:
        return kp.run(x, **ops)
    T = int(x.shape[0])
    rawv, rawk, rg, rb = ops["rings"]
    rr = ops["ring_rows"].long().clamp(min=0)[:1]
    sr = ops["scratch_rows"].long().clamp(min=0)[:1]
    cw = ops["conv_window"]
    saved = [t.index_select(0, rr) for t in (rawv, rawk, rg, rb)] + [cw.index_select(0, sr)]
    y_ref = ref.run(x, **ops)
    want = [t.index_select(0, rr)[:, :, :T] for t in (rawv, rawk, rg, rb)] + [cw.index_select(0, sr)[:, :T]]
    for t, sv in zip((rawv, rawk, rg, rb), saved[:4]):
        t.index_copy_(0, rr, sv)
    cw.index_copy_(0, sr, saved[4])
    y = kp.run(x, **ops)
    got = [t.index_select(0, rr)[:, :, :T] for t in (rawv, rawk, rg, rb)] + [cw.index_select(0, sr)[:, :T]]
    st = _KDA_BCHECK_STATS.get(id(module))
    if st is None and torch.cuda.is_current_stream_capturing():
        return y
    if st is None:
        st = _KDA_BCHECK_STATS[id(module)] = torch.zeros(3, dtype=torch.float64, device=x.device)
        _kda_gcheck_start_reporter(x.device)

    def bits(t):
        return t.view(torch.int16) if t.element_size() == 2 else t.view(torch.int32)

    diff = (bits(y) != bits(y_ref)).sum()
    for g_, w_ in zip(got, want):
        diff = diff + (bits(g_.contiguous()) != bits(w_.contiguous())).sum()
    st[0] += 1
    st[1] += (diff > 0).double()
    st[2] += diff.double()
    return y


def _kda_bcheck_report() -> None:
    if not _KDA_BCHECK_STATS:
        return
    tab = torch.stack([t.clone() for t in list(_KDA_BCHECK_STATS.values())]).cpu()
    n = tab[:, 0]
    if float(n.sum()) == 0:
        return
    logger.info("NVIDIA megakernel: kda_persist bcheck (H90, vs %s) %d layers calls %d..%d | calls with a bitwise "
                "difference %d | differing elements %d", _KDA_PERSIST_BCHECK, tab.shape[0], int(n.min()), int(n.max()),
                int(tab[:, 1].sum()), int(tab[:, 2].sum()))


def _kda_gcheck_start_reporter(device: torch.device) -> None:
    """Decode (and piecewise prefill) run as CUDA graphs, so no eager forward reads the stats: a daemon thread
    copies them on its own stream every 20 s (a racy read of monitoring counters, harmless)."""
    import threading
    import time as _time

    if _KDA_GCHECK_THREAD:
        return
    _KDA_GCHECK_THREAD.append(True)

    def loop():
        torch.cuda.set_device(device)
        side = torch.cuda.Stream(device)
        while True:
            _time.sleep(20.0)
            try:
                with torch.cuda.stream(side):
                    _kda_gcheck_report(force=True)
                    _kda_bcheck_report()
            except Exception as e:  # noqa: BLE001
                logger.info("NVIDIA megakernel: kda_persist gcheck reporter: %r", e)

    threading.Thread(target=loop, name="kda-gcheck", daemon=True).start()


def _kda_gcheck_report(force: bool = False) -> None:
    import time as _time

    if not _KDA_GCHECK_STATS or (not force and _time.time() - _KDA_GCHECK_LAST[0] < 20.0):
        return
    if not force:
        _KDA_GCHECK_LAST[0] = _time.time()
    tab = torch.stack([t.clone() for t in list(_KDA_GCHECK_STATS.values())]).cpu()
    n = tab[:, 0]
    if float(n.sum()) == 0:
        return
    logger.info(
        "NVIDIA megakernel: kda_persist gcheck %d layers calls %d..%d y_rel mean %.3g max %.3g | max rel rawv %.3g "
        "rawk %.3g g %.3g beta %.3g cwin %.3g | nan %d",
        tab.shape[0], int(n.min()), int(n.max()), float(tab[:, 1].sum() / n.sum()), float(tab[:, 2].max()),
        float(tab[:, 3].max()), float(tab[:, 4].max()), float(tab[:, 5].max()), float(tab[:, 6].max()),
        float(tab[:, 7].max()), int(tab[:, 8].sum()),
    )


def _kda_persist_check(module: Any, kp: Any, x: torch.Tensor, ops: dict, forward_batch: Any) -> None:
    """Eager A/B on the served inputs: separate-kernel path (FlashInfer/cuBLAS qkvbfg, LMK2 cluster verify,
    o_proj) vs the persistent kernel; restores the rings and the conv window between the two."""
    router = _KDA_ROUTERS.get(id(module))
    T = int(x.shape[0])
    rawv, rawk, rg, rb = ops["rings"]
    rr = int(ops["ring_rows"][0]); sr = int(ops["scratch_rows"][0])
    cw = ops["conv_window"]
    saved = (rawv[rr].clone(), rawk[rr].clone(), rg[rr].clone(), rb[rr].clone(), cw[sr].clone())
    fused = module.fused_qkvbfg_a_proj(x)
    mixed, beta, fg = torch.split(fused, module.split_sizes, dim=-1)
    f_a = fg[:, : module.head_dim]
    g_a = fg[:, module.head_dim :]
    on, _ = router.forward_verify(
        mixed_qkv=mixed, f_a=f_a, g_a=g_a, beta=beta, conv_state=ops["conv_state"], ssm_state=ops["ssm_state"],
        state_slots=ops["state_slots"], scratch_rows=ops["scratch_rows"], conv_window=cw, rings=ops["rings"],
        cu_seqlens=lin_qsl(forward_batch), query_width=T, ring_rows=ops["ring_rows"],
        fold_gate_proj=router.executor.g_b_weight is not None,
    )
    y_ref = module.o_proj(on)[0].clone()
    ref = (rawv[rr, :, :T].clone(), rawk[rr, :, :T].clone(), rg[rr, :, :T].clone(), rb[rr, :, :T].clone(), cw[sr, :T].clone())
    rawv[rr].copy_(saved[0]); rawk[rr].copy_(saved[1]); rg[rr].copy_(saved[2]); rb[rr].copy_(saved[3]); cw[sr].copy_(saved[4])
    y = kp.run(x, **ops).clone()
    got = (rawv[rr, :, :T], rawk[rr, :, :T], rg[rr, :, :T], rb[rr, :, :T], cw[sr, :T])

    def rel(a_, b_):
        a_, b_ = a_.double(), b_.double()
        return float((a_ - b_).norm() / max(float(b_.norm()), 1e-30))

    stats = dict(y_rel=rel(y, y_ref), y_maxabs=float((y.float() - y_ref.float()).abs().max()),
                 y_absmax=float(y_ref.float().abs().max()), on_rel=rel(kp.On[:T], on),
                 nan=bool(torch.isnan(y.float()).any()))
    for name, g_, r_ in zip(("rawv", "rawk", "g", "beta", "cwin"), got, ref):
        stats[name + "_rel"] = rel(g_, r_)
    logger.info("NVIDIA megakernel: kda_persist check layer %s T=%d %s",
                getattr(module, "layer_idx", "?"), T, " ".join(f"{k}={v:.3g}" if isinstance(v, float) else f"{k}={v}" for k, v in stats.items()))


def _kda_linear_backend(forward_batch: Any):
    """The KDA (linear-attention) backend this forward dispatches to: RadixLinearAttention calls
    forward_context.get_attn_backend(), which can differ from forward_batch.attn_backend."""
    backend = None
    try:
        from sglang.srt.model_executor.forward_context import get_attn_backend

        backend = get_attn_backend()
    except Exception:  # noqa: BLE001
        backend = None
    if backend is None:
        backend = getattr(forward_batch, "attn_backend", None)
    return getattr(backend, "linear_attn_backend", backend)


def lin_qsl(forward_batch: Any):
    return _kda_linear_backend(forward_batch).forward_metadata.query_start_loc


def _kda_verify_handback_reason(
    backend: Any,
    mamba_cache_params: Any,
    forward_batch: Any,
    seq_len: int,
) -> Optional[str]:
    if getattr(mamba_cache_params, "replayssm_rawv", None) is None:
        return "missing_replayssm_rawv"
    if getattr(forward_batch, "ragged_verify_layout", None) is not None:
        return "ragged_verify_layout"
    if backend.state_pool is not None and backend.state_pool.replayssm_request_ring:
        if _kda_lmk() < 1:
            return "replayssm_request_ring"
        if getattr(backend.forward_metadata, "replayssm_ring_indices", None) is None:
            return "replayssm_request_ring_without_rows"
    if backend.forward_metadata.retrieve_parent_token is not None:
        return "retrieve_parent_token"
    draft_token_num = int(forward_batch.spec_info.draft_token_num)
    if draft_token_num <= 0 or seq_len % draft_token_num != 0:
        return (
            f"invalid_verify_shape(seq_len={seq_len},draft_token_num={draft_token_num})"
        )
    return None


def _around_kda_forward_target_verify(
    original,
    self,
    layer: Any,
    forward_batch: Any,
    mixed_qkv: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
):
    attn_key = id(layer)
    k3_in = _KDA_CLUSTER_INPUTS.get(attn_key)
    if "kda_cluster" not in _ACTIVE_SLOTS or k3_in is None:
        return original(self, layer, forward_batch, mixed_qkv, a, b)

    router, f_a, g_a = k3_in
    seq_len = int(mixed_qkv.shape[0])
    if seq_len == 0:
        return mixed_qkv.new_empty((1, 0, layer.num_v_heads, layer.head_v_dim))

    from sglang.srt.layers.attention.linear.utils import (
        select_verify_intermediate_state_indices,
    )

    fm = self.forward_metadata
    mamba_cache_params = self.state_layer_cache(layer.layer_id)
    reason = _kda_verify_handback_reason(
        self, mamba_cache_params, forward_batch, seq_len
    )
    if reason is not None:
        _log_handback_once("kda_cluster", reason)
        a_full = F.linear(f_a[:seq_len], router.f_b_weight).unsqueeze(0)
        return original(self, layer, forward_batch, mixed_qkv, a_full, b)

    draft_token_num = int(forward_batch.spec_info.draft_token_num)
    num_req = seq_len // draft_token_num
    cache_indices = fm.mamba_cache_indices
    query_start_loc = fm.query_start_loc
    intermediate_state_indices = select_verify_intermediate_state_indices(
        self.verify_intermediate_state_indices,
        forward_batch.req_pool_indices,
        lambda: cache_indices[: query_start_loc.shape[0] - 1] >= 0,
        self.req_to_token_pool.size,
    )
    conv_states = mamba_cache_params.conv[0]
    ssm_states = mamba_cache_params.temporal
    rings = (
        mamba_cache_params.replayssm_rawv,
        mamba_cache_params.replayssm_rawk,
        mamba_cache_params.replayssm_g,
        mamba_cache_params.replayssm_beta,
    )
    lmk = _kda_lmk()
    ring_rows = None
    if self.state_pool is not None and self.state_pool.replayssm_request_ring:
        ring_rows = fm.replayssm_ring_indices[:num_req]
    out_2d, _ = router.forward_verify(
        mixed_qkv=mixed_qkv,
        f_a=f_a[:seq_len],
        g_a=g_a[:seq_len],
        beta=b,
        conv_state=conv_states,
        ssm_state=ssm_states,
        state_slots=cache_indices[:num_req],
        scratch_rows=intermediate_state_indices[:num_req],
        conv_window=mamba_cache_params.intermediate_conv_window[0],
        rings=rings,
        cu_seqlens=query_start_loc,
        query_width=draft_token_num,
        ring_rows=ring_rows,
        fold_gate_proj=lmk >= 2 and router.executor.g_b_weight is not None,
    )
    _KDA_CLUSTER_CONSUMED.add(attn_key)
    _record_invocation("kda_cluster")
    return out_2d.view(1, seq_len, layer.num_v_heads, layer.head_v_dim)


# ---------------------------------------------------------------------------
# Slot 4: gemm_tgv (calibrated SM103 BF16 TGV / cuBLAS dispatch, M <= 64)
# ---------------------------------------------------------------------------
def _around_use_cutedsl_bf16_gemm(original, m: int, n: int, k: int) -> bool:
    if "gemm_tgv" in _ACTIVE_SLOTS and _GEMM_PLAN is not None:
        dec = _GEMM_PLAN.tgv_decision(m, n, k)
        if dec is not None:
            if dec:
                _record_invocation("gemm_tgv")
            return dec
    return original(m, n, k)


# Under CUDA-graph capture SGLang serves bias-free BF16 linears with M <= 16 through FlashInfer's
# autotuned ``mm_bf16`` (``unquant._bf16_low_m_autotune``) *before* its TGV/cuBLAS dispatch, so
# the plan above never sees those calls. With this env set, shapes the plan decides for (TGV or
# forced cuBLAS at that M) skip the autotuned path and take the plan's kernel instead.
GEMM_PLAN_OVER_AUTOTUNE_ENV = "SGLANG_NVIDIA_MEGA_GEMM_PLAN_OVER_AUTOTUNE"


def _gemm_plan_over_autotune() -> bool:
    import os

    return os.environ.get(GEMM_PLAN_OVER_AUTOTUNE_ENV, "0").strip().lower() in (
        "1",
        "true",
        "yes",
    )


# ---------------------------------------------------------------------------
# R2: PDL weight-preloading GEMVs (common/preload_gemv.py) for chosen BF16 shapes, opt-in.
# ---------------------------------------------------------------------------
# SGLANG_NVIDIA_MEGA_PRELOAD_GEMV = comma list of NxK weight shapes (per rank), or a preset
#   tp4 = KDA o_proj 4096x2048, KDA qkvbfg 6416x4096, MLA o_proj 4096x4096, MLA q_b/wq_b 4096x1536
#   tp2 = 4096x4096 (KDA o_proj), 12576x4096 (qkvbfg), 4096x8192 (MLA o_proj), 8192x1536, 4096x1536
# Under CUDA-graph capture (where SGLang would run FlashInfer mm_bf16), bias-free M <= 8 calls on
# those shapes run preload_gemv (weights fully resident: <= PRELOAD_GEMV_MAX_MB, default 20 MB)
# or stream_gemv (larger weights; the first STAGES chunks per CTA preload). The weights load into
# shared memory before griddepcontrol.wait, so the stream hides under the previous kernel ONLY if
# that kernel triggers launch_dependents early: the AR+mHC cluster kernel with
# SGLANG_NVIDIA_MEGA_ARMHC_EARLY_PDL=1 (wt-ar-mhc), the LMK KDA cluster kernel. Behind kernels that
# trigger at their end (AR+mHC KERNEL 1, Triton/cuBLAS) it only streams after them like FI does.
# Numerics: exact BF16 products, FP32 accumulate, fixed order: accumulation order only vs FI (Q2).
#   SGLANG_NVIDIA_MEGA_PRELOAD_GEMV_MAX_MB   preload (resident) vs stream cut, default 20
#   SGLANG_NVIDIA_MEGA_PRELOAD_GEMV_KC       stream chunk K (default 2048), _STAGES (default 2)
PRELOAD_GEMV_ENV = "SGLANG_NVIDIA_MEGA_PRELOAD_GEMV"
_PRELOAD_PRESETS = {
    "tp4": "4096x2048,6416x4096,4096x4096,4096x1536",
    "tp2": "4096x4096,12576x4096,4096x8192,8192x1536,4096x1536",
}
_PRELOAD_STATE: dict[str, Any] = {}


def _preload_cfg() -> Optional[dict[str, Any]]:
    cfg = _PRELOAD_STATE.get("cfg")
    if cfg is not None:
        return cfg or None
    raw = os.environ.get(PRELOAD_GEMV_ENV, "").strip().lower()
    if raw in ("", "0", "false", "no"):
        _PRELOAD_STATE["cfg"] = {}
        return None
    shapes = set()
    for tok in ",".join(_PRELOAD_PRESETS.get(t.strip(), t.strip()) for t in raw.split(",")).split(","):
        tok = tok.strip()
        if "x" in tok:
            a, b = tok.split("x", 1)
            shapes.add((int(a), int(b)))
    cfg = {
        "shapes": frozenset(shapes),
        "max_bytes": int(float(os.environ.get("SGLANG_NVIDIA_MEGA_PRELOAD_GEMV_MAX_MB", "20")) * (1 << 20)),
        "kc": int(os.environ.get("SGLANG_NVIDIA_MEGA_PRELOAD_GEMV_KC", "2048")),
        "stages": int(os.environ.get("SGLANG_NVIDIA_MEGA_PRELOAD_GEMV_STAGES", "2")),
        "ready": set(),
    }
    _PRELOAD_STATE["cfg"] = cfg
    if _is_rank0():
        logger.info("NVIDIA megakernel: GLM-5.3-Flash preload GEMV on: shapes=%s max_mb=%.1f kc=%d stages=%d",
                    sorted(shapes), cfg["max_bytes"] / (1 << 20), cfg["kc"], cfg["stages"])
    return cfg


def _preload_gemv_bf16(x: torch.Tensor, weight: torch.Tensor, bias, out) -> Optional[torch.Tensor]:
    cfg = _preload_cfg()
    if cfg is None or bias is not None or weight.dim() != 2 or x.dim() < 2 or not x.is_contiguous():
        return None
    n, k = int(weight.shape[0]), int(weight.shape[1])
    if int(x.shape[-1]) != k:
        return None
    x = x.view(-1, k)
    if (n, k) not in cfg["shapes"]:
        return None
    m = int(x.shape[0])
    if not 1 <= m <= 8 or x.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16:
        return None
    if (x.stride(-1) != 1 or x.stride(0) % 8 or x.data_ptr() % 16 or not weight.is_contiguous()
            or weight.data_ptr() % 16):
        return None
    from sgl_nvidia_mega.common import preload_gemv as pg

    resident = n * k * 2 <= cfg["max_bytes"]
    key = (n, k, resident)
    capturing = torch.cuda.is_current_stream_capturing()
    if key not in cfg["ready"]:
        if capturing:
            return None  # compile eagerly first (warm-up forwards precede every capture)
        try:
            if resident:
                pg.precompile(k)
            else:
                pg._stream_kernel(torch.cuda.current_device(), k, min(cfg["kc"], k), cfg["stages"])
        except Exception as exc:  # noqa: BLE001
            logger.warning("preload GEMV %dx%d unavailable: %s", n, k, exc)
            cfg["shapes"] = frozenset(s for s in cfg["shapes"] if s != (n, k))
            return None
        cfg["ready"].add(key)
    if not capturing:
        return None  # eager calls keep SGLang's own path
    o = out if out is not None and out.dtype == torch.bfloat16 and tuple(out.shape) == (m, n) \
        and out.is_contiguous() else None
    if resident:
        y = pg.preload_gemv(x, weight, o)
    else:
        y = pg.stream_gemv(x, weight, o, kc=cfg["kc"], stages=cfg["stages"])
    _record_invocation("preload_gemv")
    return y


def _around_bf16_low_m_autotune(
    original,
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor],
    out: Optional[torch.Tensor] = None,
) -> Optional[torch.Tensor]:
    if PRELOAD_GEMV_ENV in os.environ:
        y = _preload_gemv_bf16(x, weight, bias, out)
        if y is not None:
            return y
    if not _gemm_plan_over_autotune():
        return original(x, weight, bias, out)
    if (
        "gemm_tgv" in _ACTIVE_SLOTS
        and _GEMM_PLAN is not None
        and x.dim() >= 1
        and weight.dim() == 2
    ):
        m = x.numel() // max(1, int(x.shape[-1]))
        n, k = int(weight.shape[0]), int(weight.shape[1])
        fi_pref = getattr(_GEMM_PLAN, "fi_low_m_preferred", None)
        # Measured (kbench2): FlashInfer beats every TGV tactic on these shapes at M <= 16.
        if fi_pref is not None and fi_pref(n, k):
            return original(x, weight, bias, out)
        if _GEMM_PLAN.tgv_decision(m, n, k) is not None:
            return None
    return original(x, weight, bias, out)


if not agentx.C1:
    _REPORTED_LM_HEAD_TACTICS: set[int] = set()


def _around_pick_tactic(original, m: int, n: int, k: int) -> int:
    if "gemm_tgv" in _ACTIVE_SLOTS and _GEMM_PLAN is not None:
        tactic = _GEMM_PLAN.tgv_tactic(m, n, k)
        if tactic is not None:
            if not agentx.C1:
                if (
                    n == 38720
                    and k == 4096
                    and m in (18, 24, 30)
                    and m not in _REPORTED_LM_HEAD_TACTICS
                    and os.environ.get("SGLANG_NVIDIA_MEGA_LM_HEAD_TGV_VERIFY") == "1"
                    and torch.cuda.is_current_stream_capturing()
                ):
                    _REPORTED_LM_HEAD_TACTICS.add(m)
                    logger.info("GLM TP4 LM head capture rows=%s TGV=%s", m, tactic)
            return tactic
    return original(m, n, k)


# Route the BF16 lm_head GEMV the TGV plan serves (TP4 38720x4096, TP2 77440x4096 vocab shards)
# through FlashInfer's autotuned cute-dsl ``mm_bf16`` under CUDA-graph capture, the kernel SGLang
# already uses for every other bias-free M <= 16 BF16 linear. kbench2 (GB300, cold L2, graph):
# TP4 M=1 44.25 us vs TGV tactic 1 47.17 us, M=6 44.46 vs 48.78; TP2 M=1 85.75 vs TGV 12 90.88,
# M=6 88.11 vs 91.71. Precision is unchanged: both kernels accumulate in FP32 and write BF16
# logits (the FP32-logits configs cast the same BF16 tensor afterwards, exactly as the TGV path
# does); only the K-split / accumulation order differs. Shapes the plan does not route to TGV
# (e.g. TP8's 19360-row shard on cuBLAS) are left alone, so their logits precision is untouched.
LM_HEAD_FI_ENV = "SGLANG_NVIDIA_MEGA_LM_HEAD_FI"
_LM_HEAD_FI_MAX_M = 16


def _lm_head_fi_enabled() -> bool:
    return os.environ.get(LM_HEAD_FI_ENV, "0").strip().lower() in ("1", "true", "yes")


# H83: SGLANG_NVIDIA_MEGA_LM_HEAD_FI_ALL_SHAPES=1 (with LM_HEAD_FI=1) also routes lm_head shapes the plan
# leaves on SGLang's stock path, e.g. TP8's 19360x4096 vocab shard (cuBLAS nvjet, BF16 logits), but
# only when SGLang would produce BF16 logits there (no FP32 lm_head / FP32 logits config): the stock
# kernel then writes BF16 logits from an FP32 accumulator, as FlashInfer does, so precision is
# unchanged (accumulation order only). kb-h83 s1 (GB300, cold, graph): 19360x4096 M=1 25.21 -> 22.96 us,
# M=6 25.41 -> 23.61, M=12 25.67 -> 24.21.
LM_HEAD_FI_ANY_ENV = "SGLANG_NVIDIA_MEGA_LM_HEAD_FI_ALL_SHAPES"


def _lm_head_fi_any() -> bool:
    return os.environ.get(LM_HEAD_FI_ANY_ENV, "0").strip().lower() in ("1", "true", "yes")


def _lm_head_fi_bf16(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    out: Optional[torch.Tensor],
) -> Optional[torch.Tensor]:
    """BF16 logits from FlashInfer mm_bf16 (autotuned, PDL), or None to fall through.

    Mirrors ``sglang...unquant._bf16_low_m_autotune``: served only under graph capture (or a
    prefill-graph scope); while FlashInfer is tuning, the call is profiled and None is returned
    so the caller's kernel still produces the dummy-run output."""
    try:
        from sglang.srt.layers.quantization import unquant as _uq
    except Exception:  # noqa: BLE001
        return None
    mm_bf16 = getattr(_uq, "_mm_bf16", None)
    if mm_bf16 is None:
        return None
    if (
        not hidden_states.is_cuda
        or hidden_states.dtype != torch.bfloat16
        or weight.dtype != torch.bfloat16
        or hidden_states.dim() != 2
        or weight.dim() != 2
        or not hidden_states.is_contiguous()
        or not weight.is_contiguous()
        or weight.requires_grad
    ):
        return None
    m, k = int(hidden_states.shape[0]), int(hidden_states.shape[1])
    n = int(weight.shape[0])
    if m <= 0 or m > _LM_HEAD_FI_MAX_M or k % getattr(_uq, "_CUTE_DSL_BF16_CTA_K", 128) != 0:
        return None
    taken = bool(
        torch.compiler.is_compiling()
        or _uq.get_is_capture_mode()
        or _uq.is_in_prefill_graph_scope()
        or torch.cuda.is_current_stream_capturing()
    )
    tuner = getattr(_uq, "_flashinfer_autotuner", None)
    if not taken:
        if tuner is not None and getattr(tuner, "is_tuning_mode", False):
            mm_bf16(hidden_states, weight.T, None, pdl=True, out=None, backend="cute-dsl")
        return None
    out_bf16 = (
        out
        if out is not None and out.dtype == torch.bfloat16 and tuple(out.shape) == (m, n)
        else None
    )
    return mm_bf16(hidden_states, weight.T, None, pdl=True, out=out_bf16, backend="cute-dsl")


def _around_compute_lm_head(
    original,
    self,
    hidden_states: torch.Tensor,
    lm_head: Any,
    embedding_bias: Optional[torch.Tensor] = None,
    *,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    if (
        "gemm_tgv" in _ACTIVE_SLOTS
        and _GEMM_PLAN is not None
        and embedding_bias is None
        and self.rl_on_policy_target is None
    ):
        from sglang.srt.layers.logits_processor import (
            should_apply_lm_head_quant_method,
        )

        quant_method = getattr(lm_head, "quant_method", None)
        if (
            hasattr(lm_head, "weight")
            and not (hasattr(lm_head, "set_lora") and hasattr(lm_head, "apply_lora"))
            and not should_apply_lm_head_quant_method(lm_head, quant_method)
        ):
            want_fp32 = bool(
                getattr(self, "use_fp32_lm_head", False)
                or getattr(self, "use_fp32_lm_head_output", False)
            )
            if (
                _lm_head_fi_enabled()
                and hidden_states.dim() == 2
                and lm_head.weight.dim() == 2
                and (
                    _GEMM_PLAN.tgv_decision(
                        int(hidden_states.shape[0]),
                        int(lm_head.weight.shape[0]),
                        int(hidden_states.shape[1]),
                    )
                    is True
                    or (_lm_head_fi_any() and not want_fp32)
                )
            ):
                fi_logits = _lm_head_fi_bf16(hidden_states, lm_head.weight, out)
                if fi_logits is not None:
                    _record_invocation("gemm_lm_head_fi")
                    if want_fp32:
                        if (
                            out is not None
                            and out.dtype == torch.float32
                            and out.shape == fi_logits.shape
                        ):
                            out.copy_(fi_logits)
                            return out
                        return fi_logits.to(torch.float32)
                    if (
                        out is not None
                        and out.dtype == torch.bfloat16
                        and out.shape == fi_logits.shape
                        and out.data_ptr() != fi_logits.data_ptr()
                    ):
                        out.copy_(fi_logits)
                        return out
                    return fi_logits
            tgv_logits = compute_lm_head_with_tgv(
                hidden_states,
                lm_head.weight,
                out,
                want_fp32=want_fp32,
                plan=_GEMM_PLAN,
            )
            if tgv_logits is not None:
                _record_invocation("gemm_tgv")
                return tgv_logits
    return original(self, hidden_states, lm_head, embedding_bias, out=out)


# ---------------------------------------------------------------------------
# Slot 5: draft (dual-half SM103 EH RMSNorm + draft-extend row-select)
# ---------------------------------------------------------------------------
def _around_fused_eh_norm(
    original,
    inputs_embeds: torch.Tensor,
    previous_hidden: torch.Tensor,
    enorm_weight: torch.Tensor,
    hnorm_weight: torch.Tensor,
    eps: float = 1e-6,
    *args,
    **kwargs,
) -> torch.Tensor:
    if (
        "draft" in _ACTIVE_SLOTS
        and not args
        and not kwargs
        and eh_norm_sm103_supported(
            inputs_embeds, previous_hidden, enorm_weight, hnorm_weight
        )
    ):
        _record_invocation("draft_eh_norm")
        return fused_eh_norm_sm103(
            inputs_embeds, previous_hidden, enorm_weight, hnorm_weight, eps
        )
    return original(
        inputs_embeds,
        previous_hidden,
        enorm_weight,
        hnorm_weight,
        eps,
        *args,
        **kwargs,
    )


def _around_stage_boundary_finish(
    original,
    self,
    hidden_states: Any,
    forward_batch: Any,
    *args,
    **kwargs,
):
    if "draft" in _ACTIVE_SLOTS and id(self) in _DRAFT_ROWSELECT_BOUNDARIES:
        sel = compute_draft_extend_select_index(forward_batch)
        if sel is not None and sel.numel() > 0:
            did_prune = False
            # H124 (SGLANG_NVIDIA_MEGA_DRAFT_EXTEND_FUSED_ROW_SELECT=1): partial + residual rows in one launch (bit-identical copies).
            rs = getattr(forward_batch, "residual_stream", None)
            # At the TP4 stage boundary partials can arrive as plain tensors.
            plain = isinstance(hidden_states, torch.Tensor)
            part = hidden_states if plain else getattr(hidden_states, "partial", None)
            if not agentx.C1:
                if (
                    _H124_ROWSEL
                    and isinstance(part, torch.Tensor)
                    and (not plain or (
                        1 <= sel.numel() <= 5 and part.shape == (6 * sel.numel(), 4096)
                    ))
                    and sel.numel() < part.shape[0]
                    and rs is not None
                    and isinstance(rs.residual, torch.Tensor)
                    and rs.residual.shape[0] == part.shape[0]
                ):
                    from sgl_nvidia_mega.glm5_next.sm103.draft.h124_rowsel import gather_rows2

                    got = gather_rows2(part, rs.residual, sel)
                    if got is not None:
                        hidden_states = got[0] if plain else dataclasses.replace(hidden_states, partial=got[0])
                        rs.residual = got[1]
                        _record_invocation("draft_rowselect")
                        return original(self, hidden_states, forward_batch, *args, **kwargs)
            else:
                if (
                    _H124_ROWSEL
                    and isinstance(part, torch.Tensor)
                    and (not plain or (part.shape == (6, 4096) and sel.shape == (1,)))
                    and sel.numel() < part.shape[0]
                    and rs is not None
                    and isinstance(rs.residual, torch.Tensor)
                    and rs.residual.shape[0] == part.shape[0]
                ):
                    from sgl_nvidia_mega.glm5_next.sm103.draft.h124_rowsel import gather_rows2

                    got = gather_rows2(part, rs.residual, sel)
                    if got is not None:
                        hidden_states = got[0] if plain else dataclasses.replace(hidden_states, partial=got[0])
                        rs.residual = got[1]
                        _record_invocation("draft_rowselect")
                        return original(self, hidden_states, forward_batch, *args, **kwargs)
            if (
                isinstance(hidden_states, torch.Tensor)
                and sel.numel() < hidden_states.shape[0]
            ):
                hidden_states = hidden_states[sel]
                did_prune = True
            elif (
                hasattr(hidden_states, "partial")
                and isinstance(hidden_states.partial, torch.Tensor)
                and sel.numel() < hidden_states.partial.shape[0]
            ):
                hidden_states = dataclasses.replace(
                    hidden_states, partial=hidden_states.partial[sel]
                )
                did_prune = True
            if did_prune:
                rs = getattr(forward_batch, "residual_stream", None)
                if (
                    rs is not None
                    and rs.residual is not None
                    and rs.residual.shape[0] > sel.numel()
                ):
                    rs.residual = rs.residual[sel]
                _record_invocation("draft_rowselect")
    return original(self, hidden_states, forward_batch, *args, **kwargs)


def _around_get_pruned_states(
    original,
    self,
    hidden_states: torch.Tensor,
    hidden_states_before_norm: Optional[torch.Tensor],
    aux_hidden_states: Any,
    logits_metadata: Any,
):
    if "draft" in _ACTIVE_SLOTS:
        sel = getattr(logits_metadata, "draft_extend_select_index", None)
        if sel is not None and hidden_states.shape[0] == sel.shape[0]:
            meta = copy.copy(logits_metadata)
            meta.draft_extend_select_index = None
            return original(
                self,
                hidden_states,
                hidden_states_before_norm,
                aux_hidden_states,
                meta,
            )
    return original(
        self,
        hidden_states,
        hidden_states_before_norm,
        aux_hidden_states,
        logits_metadata,
    )


# ---------------------------------------------------------------------------
# Public installation entry points (called from BuiltGlm5Next / BuiltGlm5NextDraft)
# ---------------------------------------------------------------------------
def install_target_hooks(slots: frozenset[str]) -> None:
    """Register and apply HookRegistry hooks for active target slots."""
    target_slots = slots & {"moe_flash", "oneshot_ar_mhc", "kda_cluster", "gemm_tgv"}
    if not target_slots:
        return
    _ACTIVE_SLOTS.update(target_slots)
    _h151_init()  # H151: before the first top-k launch, so the sanitizer sees its module load

    if "moe_flash" in target_slots:
        _register_once(
            "sglang.srt.models.deepseek_v2.DeepseekV2MoE.forward_normal_dual_stream",
            _around_moe_forward_dual_stream,
        )
        _register_once(
            "sglang.srt.models.deepseek_v2.DeepseekV2MoE.forward_normal",
            _around_moe_forward_normal,
        )
    if "oneshot_ar_mhc" in target_slots:
        if _HEAD_PF_MB and "moe_flash" in target_slots:
            _register_once(
                "sglang.srt.models.glm5_next.Glm5NextForConditionalGeneration.forward",
                _around_head_prefetch,
            )
        _register_once(
            "sglang.srt.models.glm5_next.Glm5NextDecoderLayer.forward",
            _around_glm5_next_decoder_layer_forward,
        )
    if "kda_cluster" in target_slots:
        _register_once(
            "sglang.srt.models.glm5_next.Glm5NextLinearAttention.forward",
            _around_glm5_next_linear_attn_forward,
        )
        _register_once(
            "sglang.srt.layers.attention.linear.kda_backend.KDAAttnBackend._forward_target_verify",
            _around_kda_forward_target_verify,
        )
    if "gemm_tgv" in target_slots:
        _register_once(
            "sglang.kernels.ops.gemm.cutedsl_bf16_gemm.use_cutedsl_bf16_gemm",
            _around_use_cutedsl_bf16_gemm,
        )
        _register_once(
            "sglang.kernels.ops.gemm.cutedsl_bf16_gemm._pick_tactic",
            _around_pick_tactic,
        )
        _register_once(
            "sglang.srt.layers.logits_processor.LogitsProcessor._compute_lm_head",
            _around_compute_lm_head,
        )
        if _gemm_plan_over_autotune() or _preload_cfg() is not None:
            _register_once(
                "sglang.srt.layers.quantization.unquant._bf16_low_m_autotune",
                _around_bf16_low_m_autotune,
            )
    _apply_registered_hooks()


def extract_mhc_state(layer: Any) -> Optional[Any]:
    """Return the MHCState attached to a Glm5NextDecoderLayer's attn_boundary, or None."""
    attn_boundary = getattr(layer, "attn_boundary", None)
    plan = getattr(attn_boundary, "plan", None)
    edges = getattr(plan, "edges", None)
    if not edges:
        return None
    edge = next(iter(edges.values()))
    read = getattr(getattr(getattr(edge, "incoming", None), "need", None), "read", None)
    return getattr(read, "state", None)


def install_draft_hooks() -> None:
    """Register and apply HookRegistry hooks for the pure-BF16 NextN draft slot."""
    _ACTIVE_SLOTS.add("draft")
    _register_once(
        "sglang.kernels.ops.layernorm.fused_eh_norm.fused_eh_norm",
        _around_fused_eh_norm,
    )
    _register_once(
        "sglang.srt.layers.layer_boundary.stage.StageBoundary.finish",
        _around_stage_boundary_finish,
    )
    _register_once(
        "sglang.srt.layers.logits_processor.LogitsProcessor._get_pruned_states",
        _around_get_pruned_states,
    )
    _apply_registered_hooks()
