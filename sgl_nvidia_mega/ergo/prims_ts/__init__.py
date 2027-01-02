# Copyright (c) 2026 by FlashInfer team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Modified for Ergo: explicit plan policy and early PDL release, with an
# optional one-split SWA length check after the acquire. Unchanged helpers
# and the runtime launch ABI come from FlashInfer 0.7.7.
# Source: https://github.com/flashinfer-ai/flashinfer/blob/v0.7.7/flashinfer/attention/prims_ts/variants/decode/__init__.py
# SHA256: efecdc97ca9c8b213aa56df104d34abb053a5d6511d2e946fa12cb5a07a90112

from collections.abc import Sequence
from dataclasses import replace
from typing import Literal, Optional, Union

import torch
from flashinfer.api_logging import flashinfer_experimental_api
from flashinfer.attention.prims_ts.common.attention_args import (
    resolve_kv_dtypes,
    validate_layout,
    validate_lse_mode,
    validate_mask,
    validate_page_size,
    validate_positive_int,
)
from flashinfer.attention.prims_ts.common.scales import (
    GlobalScale,
    normalize_scale,
    scale_types,
)
from flashinfer.attention.prims_ts.common.tensors import (
    attention_dtype_key,
    resolve_cuda_device,
    validate_runtime_device,
)
from flashinfer.attention.prims_ts.common.workspace import (
    validate_workspace_buffer,
)
from flashinfer.attention.prims_ts.variants.decode import (
    BatchDecodePagedTSWrapper as _FlashInferWrapper,
)
from flashinfer.attention.prims_ts.variants.decode.launch import (
    bind_decode_workspace,
    decode_scratch_shapes,
    make_decode_compile_spec,
    make_decode_workspace_layout,
    normalize_plan_seq_lens_kv,
)
from flashinfer.attention.prims_ts.variants.decode.plan import DecodePlanState
from flashinfer.attention.prims_ts.variants.decode.validation import (
    resolve_q_mode,
    validate_decode_query_head_extent,
    validate_dtype_pair,
    validate_head_dim,
    validate_head_geometry,
    validate_max_kv_len,
    validate_packed_q_plan_values,
    validate_qo_indptr,
    validate_seq_len_q,
    validate_storage_page_size,
    validate_window_left,
)

from .launch import (
    DecodePolicy as DecodePolicy,
)
from .launch import (
    get_compiled_decode,
    resolve_decode_launch_spec,
    resolve_decode_workspace_layout,
)
from .launch import (
    kernel_digest as kernel_digest,
)


def get_prims_ts_batch_decode_workspace_size(
    batch_size: int,
    num_qo_heads: int,
    num_kv_heads: int,
    head_dim: int,
    page_size: int,
    max_kv_len: int,
    *,
    decode_policy: DecodePolicy,
    seq_len_q: int = 1,
    qo_indptr: Optional[torch.Tensor] = None,
    max_q_len: Optional[int] = None,
    q_dtype: torch.dtype = torch.float16,
    k_dtype: Optional[torch.dtype] = None,
    v_dtype: Optional[torch.dtype] = None,
    kv_dtype: Optional[torch.dtype] = None,
    out_dtype: Optional[torch.dtype] = None,
    mask_type: Literal["dense", "causal"] = "dense",
    window_left: int = -1,
    kv_layout: Literal["HND", "NHD"] = "HND",
    storage_page_size: Optional[int] = None,
    device: Optional[Union[int, str, torch.device]] = None,
    split_kv: bool = True,
    use_attention_sinks: bool = False,
    validate: bool = True,
) -> int:
    """Return caller-workspace bytes for one automatic FMHA policy.

    The arguments resolve the same policy and scratch layout as
    :func:`batch_decode_with_paged_kv_cache`, without compiling attention kernels.
    Allocate at least the returned number of bytes as a contiguous
    ``torch.int8`` or ``torch.uint8`` CUDA tensor and zero it before its first
    FMHA launch. Re-zero a reused buffer whenever any workspace-layout input,
    including ``batch_size``, changes because the internal section offsets can
    move even when the compiled callable is reused. Alternatively, plans for one
    device may share one buffer of at least the largest size returned for them:
    zero the whole buffer once, bind the same full tensor to every plan (not
    slices), and plan and launch them on one stream. PrimTS may use any byte
    of the passed buffer: its zero-at-rest control state sits at the buffer
    end, and launches leave it zero. Fixed-Q launches use ``seq_len_q``.
    Packed-Q launches provide ``qo_indptr`` and the explicit static
    ``max_q_len`` bound used for workspace geometry and JIT policy.
    ``max_kv_len`` must be no larger than ``2,147,483,392`` so the padded
    256-token K/V tile endpoint remains representable as signed Int32.
    ``storage_page_size`` defaults to the semantic ``page_size``. A larger
    physical page is supported only for semantic page size four and activates
    encoded ``(physical page, subpage)`` locators.
    By default, this sizing helper validates that every cumulative-offset delta
    is positive and no larger than the bound. If ``device`` is omitted, it is
    inferred from ``qo_indptr`` for a packed launch. ``k_dtype`` defaults to ``q_dtype`` and
    ``v_dtype`` to ``k_dtype``; pass ``v_dtype=torch.float8_e4m3fn`` with
    BF16 Q/K to size the QK-BF16/PV-FP8 launch. ``kv_dtype`` is a
    compatibility alias for both K and V and must agree with explicit dtypes.

    ``split_kv`` permits automatic split fanout when True (default), or forces
    nonsplit execution when False. It is independent of Q layout and must
    match the value supplied to attention planning/launch.
    ``use_attention_sinks`` must also match planning because it can affect
    the selected policy and scratch layout.

    ``validate=False`` skips repeated input/device validation and packed-Q
    offset readbacks. The caller must ensure supported hardware, valid geometry,
    dtypes and metadata, and a static Q bound covering every request. Alias and
    device resolution are retained, as is the shared automatic-policy cache;
    a cold policy lookup may still query device properties or compile a hardware
    occupancy probe. Warm up outside CUDA graph capture.
    """

    if not isinstance(validate, bool):
        raise TypeError("validate must be a bool")
    if validate:
        batch_size = validate_positive_int(batch_size, "batch_size")
    packed_query, resolved_seq_len_q = resolve_q_mode(
        seq_len_q=seq_len_q,
        qo_indptr=qo_indptr,
        max_q_len=max_q_len,
        require_packed_max=True,
        validate=validate,
    )
    assert resolved_seq_len_q is not None
    seq_len_q = resolved_seq_len_q
    if validate:
        validate_head_geometry(num_qo_heads, num_kv_heads)
        validate_decode_query_head_extent(
            batch_size=batch_size,
            num_qo_heads=num_qo_heads,
            max_q_len=seq_len_q,
        )
        head_dim = validate_head_dim(head_dim)
        page_size = validate_page_size(page_size)
        storage_page_size = validate_storage_page_size(
            page_size,
            page_size if storage_page_size is None else storage_page_size,
        )
        max_kv_len = validate_max_kv_len(max_kv_len, "max_kv_len")
        validate_layout(kv_layout)
        validate_mask(mask_type)
        window_left = validate_window_left(window_left, mask_type)
    elif storage_page_size is None:
        storage_page_size = page_size
    k_dtype, v_dtype = resolve_kv_dtypes(q_dtype, k_dtype, v_dtype, kv_dtype)
    if out_dtype is None:
        out_dtype = q_dtype
    if validate:
        validate_dtype_pair(q_dtype, k_dtype, v_dtype, out_dtype)
    inferred_device = (
        qo_indptr.device
        if device is None and isinstance(qo_indptr, torch.Tensor)
        else device
    )
    resolved_device, _ = resolve_cuda_device(inferred_device)
    if validate and qo_indptr is not None:
        validate_qo_indptr(
            qo_indptr,
            expected_device=resolved_device,
            batch_size=batch_size,
        )
        validate_packed_q_plan_values(
            qo_indptr,
            max_q_len=seq_len_q,
        )

    return resolve_decode_workspace_layout(
        decode_policy,
        batch_size,
        num_qo_heads,
        num_kv_heads,
        head_dim,
        page_size,
        max_kv_len,
        seq_len_q,
        q_dtype,
        k_dtype,
        v_dtype,
        out_dtype,
        kv_layout,
        mask_type,
        packed_query,
        window_left,
        storage_page_size,
        resolved_device,
        split_kv=split_kv,
        use_attention_sinks=use_attention_sinks,
        validate=validate,
    ).total_bytes


class BatchDecodePagedTSWrapper(_FlashInferWrapper):
    @flashinfer_experimental_api
    def plan(
        self,
        device: Union[int, str, torch.device],
        batch_size: int,
        num_qo_heads: int,
        num_kv_heads: int,
        head_dim: int,
        page_size: int,
        max_kv_len: int,
        *,
        decode_policy: DecodePolicy,
        max_q_len: int | None = None,
        packed_query: bool = False,
        q_dtype: torch.dtype = torch.float16,
        k_dtype: Optional[torch.dtype] = None,
        v_dtype: Optional[torch.dtype] = None,
        kv_dtype: Optional[torch.dtype] = None,
        out_dtype: Optional[torch.dtype] = None,
        mask_type: Literal["dense", "causal"] = "dense",
        lse_mode: Literal["none", "base2"] = "none",
        use_attention_sinks: bool = False,
        window_left: int = -1,
        seq_lens_kv: Optional[Union[Sequence[int], torch.Tensor]] = None,
        workspace_buffer: Optional[torch.Tensor] = None,
        storage_page_size: Optional[int] = None,
        split_kv: bool = True,
        validate: bool = True,
        initialize_workspace: bool = True,
        softmax_scale: Optional[GlobalScale] = None,
        output_scale: GlobalScale = 1.0,
    ) -> None:
        """Select/cache a bounded paged-decode execution and bind reusable scratch.

        batch_size is exact. max_q_len is the fixed query length, or an
        explicit per-request bound for packed queries. Live K/V lengths remain
        within max_kv_len. Exact Q/KV bounds remain runtime operands when topology is unchanged. seq_lens_kv optionally supplies host lengths copied into
        plan-owned CUDA storage; otherwise every run supplies its own lengths.
        Kernel selection and compilation/loading finish here, before capture.
        Replanning replaces state and invalidates its prior captured graphs.
        Scratch is sized for the selected policy and problem geometry. Caller
        scratch may be passed without a size query. Planning initializes control
        storage unless initialize_workspace=False transfers that to the caller.
        Active split counts are automatic runtime operands for main/reduction
        kernels; users never supply the count.

        ``softmax_scale`` and ``output_scale`` independently accept host floats
        or contiguous CUDA FP32 tensors of shape ``()`` or ``(1,)``. Their types select
        the compiled signature; run() inherits these defaults. Device values
        must be finite and positive and may change in place during graph replay.
        Softmax scales use natural, not base-2, units.
        """

        if packed_query and max_q_len is None:
            raise ValueError("packed Q requires max_q_len in plan()")
        if max_q_len is None:
            max_q_len = 1
        k_dtype, v_dtype = resolve_kv_dtypes(q_dtype, k_dtype, v_dtype, kv_dtype)
        if out_dtype is None:
            out_dtype = q_dtype
        seq_len_q = max_q_len
        storage_page_size = (
            page_size if storage_page_size is None else storage_page_size
        )
        lse_mode = validate_lse_mode(lse_mode)
        if not isinstance(use_attention_sinks, bool):
            raise TypeError("use_attention_sinks must be a bool")
        if not isinstance(validate, bool):
            raise TypeError("validate must be a bool")
        if not isinstance(initialize_workspace, bool):
            raise TypeError("initialize_workspace must be a bool")
        if validate:
            if not isinstance(packed_query, bool):
                raise TypeError("packed_query must be a bool")
            batch_size = validate_positive_int(batch_size, "batch_size")
            head_dim = validate_head_dim(head_dim)
            page_size = validate_page_size(page_size)
            storage_page_size = validate_storage_page_size(page_size, storage_page_size)
            max_kv_len = validate_max_kv_len(max_kv_len, "max_kv_len")
            seq_len_q = validate_seq_len_q(max_q_len)
            validate_head_geometry(num_qo_heads, num_kv_heads)
            validate_decode_query_head_extent(
                batch_size=batch_size,
                num_qo_heads=num_qo_heads,
                max_q_len=seq_len_q,
            )
            validate_mask(mask_type)
            window_left = validate_window_left(window_left, mask_type)

            validate_dtype_pair(
                q_dtype,
                k_dtype,
                v_dtype,
                out_dtype,
            )

            planned_seq_lens = normalize_plan_seq_lens_kv(
                seq_lens_kv,
                batch_size=batch_size,
                max_kv_len=max_kv_len,
            )
            if (
                planned_seq_lens is not None
                and mask_type == "causal"
                and not packed_query
            ):
                for request_idx, kv_len in enumerate(planned_seq_lens):
                    if kv_len > 0 and seq_len_q > kv_len:
                        raise ValueError(
                            "causal decode requires every per-request Q length to be "
                            "no greater than its K/V length; request "
                            f"{request_idx} has Q={seq_len_q} and K/V={kv_len}"
                        )

        else:
            planned_seq_lens = normalize_plan_seq_lens_kv(
                seq_lens_kv, batch_size=batch_size, max_kv_len=max_kv_len
            )

        device, device_index = resolve_cuda_device(device)
        if validate:
            validate_runtime_device(device)
        softmax_scale = normalize_scale(
            head_dim**-0.5 if softmax_scale is None else softmax_scale,
            "softmax_scale",
            device,
        )
        output_scale = normalize_scale(output_scale, "output_scale", device)

        policy_args = (
            device_index,
            batch_size,
            num_qo_heads,
            num_kv_heads,
            head_dim,
            page_size,
            max_kv_len,
            seq_len_q,
            attention_dtype_key(q_dtype),
            attention_dtype_key(k_dtype),
            attention_dtype_key(v_dtype),
            attention_dtype_key(out_dtype),
            self.kv_layout,
            mask_type,
            packed_query,
            window_left,
            storage_page_size,
        )
        spec = resolve_decode_launch_spec(
            decode_policy,
            *policy_args,
            split_kv=split_kv,
            use_attention_sinks=use_attention_sinks,
        )
        kv_prefix_mode: Literal["dynamic", "planned_full"] = "dynamic"
        kv_lengths_mode: Literal["dynamic", "planned_uniform_max"] = "dynamic"
        cfg = spec.config
        # Reuse declared uniform bounds. Single-Q GMEM keeps its runtime page window.
        uniform_kv = (
            not packed_query
            and not cfg.use_sliding_window_causal
            # Keep FP8 Keeps multi-Q arithmetic identical to standalone calls,
            # whose KV bounds are runtime metadata rather than static lengths.
            and not (
                cfg.use_keeps_mma_ab
                and cfg.use_fp8_qkv
                and head_dim == 128
                and seq_len_q > 1
                and cfg.o_dtype_bytes == 2
            )
            and planned_seq_lens is not None
            and all(length == max_kv_len for length in planned_seq_lens)
            and ((max_kv_len + cfg.tile_size_kv - 1) // cfg.tile_size_kv)
            % cfg.num_insts_kv
            == 0
        )
        fixed_uniform_kv = uniform_kv and (
            cfg.use_cluster_smem_reduction or not cfg.has_single_q_cta
        )
        if uniform_kv:
            from flashinfer.attention.prims_ts.variants.decode.kernel.selection import (
                compute_runtime_active_splits_kv,
            )

            q_step = cfg.q_tokens_per_cta if cfg.uses_nontrivial_grouped_q_layout else 1
            if cfg.use_split_kv and all(
                compute_runtime_active_splits_kv(
                    valid_k=(max_kv_len - seq_len_q + min(q_base + q_step, seq_len_q))
                    if mask_type == "causal"
                    else max_kv_len,
                    tile_size_kv=cfg.tile_size_kv,
                    num_insts_kv=cfg.num_insts_kv,
                    configured_splits_kv=spec.requested_splits,
                )
                == spec.requested_splits
                for q_base in range(0, seq_len_q, q_step)
            ):
                kv_prefix_mode = "planned_full"
                fixed_uniform_kv = True
            if fixed_uniform_kv:
                kv_lengths_mode = "planned_uniform_max"
            if fixed_uniform_kv and spec.requested_splits == cfg.splits_kv:
                # The live bound equals this declared topology; partial activity
                # is still derived from the owned lengths, as before runtime buckets.
                # Static kernels use the capacity-strided layout; same bytes
                # since requested == capacity.
                static_cfg = replace(cfg, runtime_split_kv=False)
                spec = replace(
                    spec,
                    config=static_cfg,
                    scratch_shapes=decode_scratch_shapes(
                        static_cfg,
                        batch_size=batch_size,
                        num_qo_heads=num_qo_heads,
                        num_kv_heads=num_kv_heads,
                        head_dim=head_dim,
                        seq_len_q=seq_len_q,
                    ),
                )
        compile_spec = make_decode_compile_spec(
            spec,
            device_index=device_index,
            num_qo_heads=num_qo_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            page_size=page_size,
            q_dtype_key=attention_dtype_key(q_dtype),
            k_dtype_key=attention_dtype_key(k_dtype),
            v_dtype_key=attention_dtype_key(v_dtype),
            out_dtype_key=attention_dtype_key(out_dtype),
            packed_query=packed_query,
            kv_prefix_mode=kv_prefix_mode,
            kv_lengths_mode=kv_lengths_mode,
            lse_mode=lse_mode,
            scale_types=scale_types(softmax_scale, output_scale),
            runtime_kv_lengths=not fixed_uniform_kv
            and (cfg.runtime_split_kv or not cfg.use_split_kv),
            # Fixed-Q run inputs must match the planned Q length.
            runtime_q_lengths=packed_query,
        )
        compiled_main, compiled_reducer = get_compiled_decode(
            decode_policy, compile_spec
        )
        policy = spec.policy + (
            ("kv_prefix_mode", compile_spec.kv_prefix_mode),
            ("kv_lengths_mode", compile_spec.kv_lengths_mode),
            ("split_kv_allowed", split_kv),
        )
        workspace_layout = make_decode_workspace_layout(
            spec.scratch_shapes,
            out_dtype,
            use_separate_reduction_kernel=(spec.config.use_separate_reduction_kernel),
            use_split_kv=spec.config.use_split_kv,
            scratch_reserve=spec.scratch_reserve,
        )
        if workspace_buffer is None:
            initialize_workspace = True
            workspace_buffer = torch.empty(
                workspace_layout.total_bytes,
                device=device,
                dtype=torch.int8,
            )
        elif validate:
            validate_workspace_buffer(
                workspace_buffer,
                device=device,
                required_bytes=workspace_layout.total_bytes,
            )
        workspace = bind_decode_workspace(workspace_buffer, workspace_layout)
        if initialize_workspace:
            workspace.split_kv_counter.zero_()
            workspace.cu_seqlens_q.zero_()
            workspace.attention_sinks.zero_()
        # Materialize from the normalized tuple so the plan never aliases
        # caller-owned host or device storage.
        planned_seq_lens_kv_device = (
            None
            if planned_seq_lens is None
            else torch.tensor(
                planned_seq_lens,
                dtype=torch.int32,
                device=device,
            )
        )

        candidate = DecodePlanState(
            softmax_scale=softmax_scale,
            output_scale=output_scale,
            device=device,
            device_index=device_index,
            batch_size=batch_size,
            seq_len_q=seq_len_q,
            packed_query=packed_query,
            num_qo_heads=num_qo_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            page_size=page_size,
            max_kv_len=max_kv_len,
            q_dtype=q_dtype,
            k_dtype=k_dtype,
            v_dtype=v_dtype,
            out_dtype=out_dtype,
            mask_type=mask_type,
            window_left=window_left,
            config=spec.config,
            workspace_buffer=workspace_buffer,
            workspace_layout=workspace_layout,
            workspace=workspace,
            compiled_main=compiled_main,
            compiled_reducer=compiled_reducer,
            kv_prefix_mode=compile_spec.kv_prefix_mode,
            kv_lengths_mode=compile_spec.kv_lengths_mode,
            lse_mode=lse_mode,
            planned_seq_lens_kv_host=planned_seq_lens,
            planned_seq_lens_kv_device=planned_seq_lens_kv_device,
            policy=policy,
            storage_page_size=storage_page_size,
            use_attention_sinks=use_attention_sinks,
            requested_splits=spec.requested_splits or int(spec.config.splits_kv),
            fixed_q_offsets=(
                None
                if packed_query
                else torch.arange(batch_size + 1, device=device, dtype=torch.int32)
                * seq_len_q
            ),
        )
        # This is the only wrapper mutation. Any failure above leaves the
        # previous complete plan revision usable.
        self.plan_state = candidate
