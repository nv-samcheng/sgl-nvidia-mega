# SPDX-License-Identifier: Apache-2.0
"""Six-row groups, TP4 NVFP4 dense MLP clamped activation and quantization."""

from sgl_nvidia_mega import agentx

import logging
import os
from pathlib import Path
import torch
logger = logging.getLogger(__name__)
_KERNELS = {}
if agentx.TP4_C1:
    _H147_MODE = int(os.environ.get("SGLANG_OPT_GLM53_DENSE_M6_TP4_ONE_LAUNCH", "0"))
    _H147_OPTIONS = [(), (('TP4_EARLY', 64),), (('TP4_EARLY', 192),), (('TP4_TIGHT', 1),), (('TP4_EARLY', 64), ('TP4_TIGHT', 1)), (('TP4_EARLY', 192), ('TP4_TIGHT', 1)), (('TP4_EARLY', 64), ('TP4_PAIR', 1)), (('TP4_EARLY', 192), ('TP4_PAIR', 1))]


def load(device):
    from sgl_nvidia_mega.common import jit

    with torch.cuda.device(device):
        cubin = jit.compile_source(Path(__file__).with_suffix(".cu").read_text(),
                                  "glm53_act_fp4", "sm_103a", (agentx.CUDA_FLAG, "-std=c++17",))
        return jit.load(cubin, "glm53_act_fp4", (32, 1, 1), 0)


def apply(kernel, gu, scale):
    from sgl_nvidia_mega.common import jit

    if not agentx.C1:
        assert len(gu) in (6, 12, 18, 24, 30) and gu.shape == (len(gu), 6144) and gu.dtype == torch.bfloat16
    else:
        assert gu.shape == (6, 6144) and gu.dtype == torch.bfloat16
    assert gu.data_ptr() % 32 == 0 and gu.is_contiguous()
    assert scale.device == gu.device and scale.numel() == 1 and scale.dtype == torch.float32
    if not agentx.C1:
        packed = gu.new_empty((len(gu),1536), dtype=torch.uint8)
    else:
        packed = gu.new_empty((6,1536), dtype=torch.uint8)
    sf = gu.new_empty((128,192), dtype=torch.uint8)
    args = [jit.pointer(p) for p in (gu, scale, packed, sf)]
    if not agentx.C1:
        jit.launch(kernel, (144,len(gu)//6,1), args, torch.cuda.current_stream().cuda_stream)
    else:
        jit.launch(kernel, (48,1,1), args, torch.cuda.current_stream().cuda_stream)
    return packed, sf

def eligible(mlp, x):
    from sglang.srt.layers.quantization.fp4_utils import get_fp4_gemm_runner_backend
    from sglang.srt.layers.quantization.modelopt_quant import ModelOptFp4LinearMethod
    from sglang.srt.runtime_context import get_exec, get_lora

    gu, dn = mlp.gate_up_proj, mlp.down_proj
    if (
        (x.shape != (6, 4096) if agentx.C1 else (len(x) not in (6, 12, 18, 24, 30) or x.shape != (len(x), 4096)))
        or not x.is_cuda or not x.is_contiguous()
        or x.dtype != torch.bfloat16 or x.data_ptr() % 32
        or mlp.is_replicated or mlp.swiglu_limit != 10.0
        or get_exec().deterministic.enable_deterministic_inference
        or get_lora().enable_lora or get_lora().lora_paths
        or get_fp4_gemm_runner_backend().get_flashinfer_backend() != "cute-dsl"
        or torch.cuda.get_device_capability(x.device) != (10, 3)
        or dn.reduce_results or not dn.input_is_parallel
        or dn.use_decode_attn_tp or dn.use_dp_attention_reduce
        or getattr(mlp, "_enable_nvfp4_gemm_swiglu_fusion", False)
    ):
        return False
    for layer, n, k in ((gu, 6144, 4096), (dn, 4096, 3072)):
        method = getattr(layer, "quant_method", None)
        if (
            not isinstance(method, ModelOptFp4LinearMethod) or method.quant_mode != "w4a4"
            or method.quant_config.is_awq or layer.bias is not None
            or getattr(layer, "weights_padding_cols", 0)
            or layer.output_size_per_partition != n
            or getattr(layer, "_accepts_prequantized_fp4", False)
        ):
            return False
        for attr, shape, dtype in (
            ("weight", (n, k // 2), torch.uint8),
            ("weight_scale_interleaved", (n, k // 16), torch.float8_e4m3fn),
            ("alpha", None, torch.float32),
            ("input_scale_inv", None, torch.float32),
        ):
            t = getattr(layer, attr, None)
            if (
                not isinstance(t, torch.Tensor) or t.device != x.device
                or t.dtype != dtype or not t.is_contiguous()
                or (t.shape != shape if shape else t.numel() != 1)
            ):
                return False
    return True



if agentx.TP4_C1:
    def _h147_attach(mlp, device):
        if _H147_MODE not in range(1, len(_H147_OPTIONS) + 1):
            return
        if torch.cuda.is_current_stream_capturing() or torch.compiler.is_compiling():
            return
        try:
            from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled
            from . import glm53_dense_h147_tp4 as h147

            with torch.cuda.device(device):
                if is_batch_invariant_mode_enabled():
                    return
                x = torch.empty((6, 4096), dtype=torch.bfloat16, device=device)
                if not eligible(mlp, x):
                    return
                props = torch.cuda.get_device_properties(device)
                if (
                    props.multi_processor_count < 128
                    or getattr(props, "shared_memory_per_block_optin", 232448) < h147.SMEM_BYTES + 2048
                ):
                    return
                gu, dn = mlp.gate_up_proj, mlp.down_proj
                if (
                    getattr(gu, "output_size", None) != 24576
                    or getattr(dn, "input_size", None) != 12288
                    or getattr(dn, "input_size_per_partition", None) != 3072
                ):
                    return
                w = gu.weight.view(torch.uint8)
                gs = h147.unswizzle_scale(gu.weight_scale_interleaved, 6144, 256)
                ds = h147.unswizzle_scale(dn.weight_scale_interleaved, 4096, 192)
                packed = h147.prepare_weights(
                    w[:3072], w[3072:], gs[:3072], gs[3072:], dn.weight.view(torch.uint8), ds
                )
                mlp._h147_tp4 = h147.H147DenseMlp(
                    *packed, gu.alpha, dn.alpha, gu.input_scale_inv, dn.input_scale_inv,
                    defs=_H147_OPTIONS[_H147_MODE - 1],
                )
                logger.info("H147 TP4 dense enabled for M6, mode=%d", _H147_MODE)
        except (RuntimeError, ImportError, ValueError, AssertionError):
            logger.exception("H147 TP4 dense unavailable, keeping standard M6 kernels")
            mlp._h147_tp4 = None


def prepare(mlp):
    weight = getattr(mlp.gate_up_proj, "weight", None)
    if weight is None or not weight.is_cuda or weight.shape != (6144, 2048):
        return
    device = weight.device
    if device not in _KERNELS and torch.cuda.get_device_capability(device) == (10, 3):
        if not agentx.C1:
            try:
                _KERNELS[device] = load(device)
            except (RuntimeError, ImportError):
                logger.exception("GLM5-Next dense TP4 activation unavailable")
                _KERNELS[device] = None
        else:
            try:
                _KERNELS[device] = load(device)
            except (RuntimeError, ImportError):
                logger.exception("GLM5-Next dense M6 activation unavailable")
                _KERNELS[device] = None
    if agentx.TP4_C1:
        if _H147_MODE and not getattr(mlp, "_h147_tp4", None):
            _h147_attach(mlp, device)


def try_mlp(mlp, x):
    """Return a TP partial. The existing FFN boundary performs the all-reduce."""
    from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled

    if not eligible(mlp, x) or is_batch_invariant_mode_enabled():
        return None
    if agentx.TP4_C1:
        if _H147_MODE:
            fused = getattr(mlp, "_h147_tp4", None)
            if fused is not None:
                result = fused(x)
                agentx.log_dispatch_once(
                    "h147_tp4", __file__, mode=_H147_MODE,
                    width=mlp.down_proj.input_size_per_partition, rows=x.shape[0],
                )
                return result
    from flashinfer import mm_fp4
    from sglang.srt.layers.quantization.fp4_utils import fp4_quantize

    kernel = _KERNELS.get(x.device)
    if kernel is None:
        return None

    def mm(q, sf, linear):
        return mm_fp4(
            q, linear.weight.T, sf, linear.weight_scale_interleaved.T,
            linear.alpha, torch.bfloat16, backend="cute-dsl",
        )

    gate, down = mlp.gate_up_proj, mlp.down_proj
    gu = mm(*fp4_quantize(x, gate.input_scale_inv), gate)
    out = mm(*apply(kernel, gu, down.input_scale_inv), down)
    return out
