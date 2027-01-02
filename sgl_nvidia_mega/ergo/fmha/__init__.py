# SPDX-License-Identifier: Apache-2.0
"""GB300 paged decode for BF16 draft and K-only FP8 target attention."""

from functools import lru_cache
from pathlib import Path


@lru_cache(maxsize=1)
def _module():
    from flashinfer.artifacts import ArtifactPath, CheckSumHash
    from flashinfer.jit import env
    from flashinfer.jit.core import gen_jit_spec
    from flashinfer.jit.cubin_loader import (
        get_artifact,
        get_meta_hash,
        setup_cubin_loader,
    )

    root = Path(__file__).resolve().parent
    path = ArtifactPath.TRTLLM_GEN_FMHA
    checksums = get_artifact(f"{path}/checksums.txt", CheckSumHash.TRTLLM_GEN_FMHA)
    meta = get_meta_hash(checksums)
    if not get_artifact(f"{path}/include/flashInferMetaInfo.h", meta):
        raise RuntimeError(
            "Missing signed FMHA metadata in the FlashInfer distribution"
        )
    spec = gen_jit_spec(
        "ergo_fmha_konly_077_v1",
        [root / "trtllm_fmha_kernel_launcher.cu", root / "fmhaReduction.cu"],
        extra_include_paths=[
            env.FLASHINFER_CSRC_DIR,
            env.FLASHINFER_CUBIN_DIR / path / "include",
        ],
        extra_cuda_cflags=[
            f'-DTLLM_GEN_FMHA_CUBIN_PATH=\\"{path}\\"',
            f'-DTLLM_GEN_FMHA_METAINFO_HASH=\\"{meta}\\"',
        ],
    )
    op = spec.build_and_load()
    for library in spec.get_library_paths():
        setup_cubin_loader(library)
    return op


def decode(
    *,
    query,
    kv_cache,
    workspace_buffer,
    block_tables,
    seq_lens,
    max_seq_len,
    bmm1_scale,
    bmm2_scale,
    window_left,
    out=None,
    out_dtype=None,
    sinks=None,
    backend="auto",
    q_len_per_req=1,
    max_q_len=None,
    cum_seq_lens_q=None,
    multi_ctas_kv_counter_buffer=None,
    skip_softmax_threshold_scale_factor=None,
    kv_cache_sf=None,
    mask=None,
    bf16q_fp8kv_transform_mode="k_only",
    split_sm_count=None,
):
    """Use a caller-local split budget for both the counter buffer and the launch."""
    if split_sm_count is not None and (
        type(split_sm_count) is not int or split_sm_count <= 0
    ):
        raise ValueError("split_sm_count must be a positive integer")
    import torch
    from flashinfer.decode import (
        _get_trtllm_gen_bmm1_scale_arg,
        _resolve_trtllm_gen_multi_ctas_kv_counter_buffer,
        device_support_pdl,
        get_device_sm_count,
    )

    k, v = kv_cache if isinstance(kv_cache, (tuple, list)) else kv_cache.unbind(dim=1)
    if (
        backend not in ("auto", "trtllm-gen")
        or query.dtype != torch.bfloat16
        or (k.dtype, bf16q_fp8kv_transform_mode)
        not in ((torch.float8_e4m3fn, "k_only"), (torch.bfloat16, None))
        or k.dtype != v.dtype
        or out_dtype not in (None, torch.bfloat16)
        or kv_cache_sf is not None
        or mask is not None
    ):
        raise ValueError(
            "Expected dense causal BF16 Q/output and K-only FP8 E4M3 or native BF16 K/V"
        )
    if out is None:
        out = torch.empty_like(query)
    if (
        out.dtype != query.dtype
        or out.shape != query.shape
        or out.device != query.device
    ):
        raise ValueError("Unexpected output shape, device or precision")
    if q_len_per_req is None:
        if max_q_len is None or cum_seq_lens_q is None:
            raise ValueError("Ragged queries require lengths and an upper bound")
        batch = cum_seq_lens_q.size(0) - 1
    else:
        max_q_len = q_len_per_req
        batch = query.size(0) // q_len_per_req
    sms = (
        get_device_sm_count(query.device) if split_sm_count is None else split_sm_count
    )
    scale = _get_trtllm_gen_bmm1_scale_arg(bmm1_scale, None, query.device)
    counter = _resolve_trtllm_gen_multi_ctas_kv_counter_buffer(
        multi_ctas_kv_counter_buffer, batch, query.size(1), sms, query.device
    )
    # FlashInfer 0.7.7 paged decode ABI. Mode 1 transforms K only. No output
    # quantization, sparse mask, log-sum-exp output, or FP16 softmax override.
    if k.dtype == torch.bfloat16:
        # Ordinary BF16 draft attention uses the upstream kernel and no transform.
        from flashinfer.decode import get_trtllm_gen_fmha_module

        module, transform = get_trtllm_gen_fmha_module(), 0
    else:
        module, transform = _module(), 1
    module.trtllm_paged_attention_decode(
        out,
        None,
        query,
        k,
        v,
        workspace_buffer,
        counter,
        block_tables,
        seq_lens,
        max_q_len,
        max_seq_len,
        scale,
        bmm2_scale,
        -1.0,
        -1,
        0,
        batch,
        window_left,
        0,
        sms,
        device_support_pdl(query.device),
        workspace_buffer.numel() * workspace_buffer.element_size(),
        sinks,
        cum_seq_lens_q,
        None,
        None,
        skip_softmax_threshold_scale_factor,
        True,
        None,
        1.0,
        0,
        0,
        False,
        None,
        transform,
        None,
    )
    return out
