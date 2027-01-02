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
# Source: https://github.com/flashinfer-ai/flashinfer/blob/v0.7.7/flashinfer/attention/prims_ts/variants/decode/launch.py
# SHA256: 40553090cf120cb346a4605e7d1a2dd5199a3c98a6fdc6fb8b8d740f2c995d43

import functools
import hashlib
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Optional, Union

import torch
from flashinfer.attention.prims_ts.common.attention_args import validate_layout
from flashinfer.attention.prims_ts.common.scales import (
    fake_scale,
)
from flashinfer.attention.prims_ts.common.tensors import (
    attention_dtype_key,
    cutlass_dtype,
    resolve_cuda_device,
    validate_runtime_device,
)
from flashinfer.attention.prims_ts.compile_cache import build_and_load_attention_kernel
from flashinfer.attention.prims_ts.variants.block_sparse.common import (
    num_sparse_pattern_heads,
)
from flashinfer.attention.prims_ts.variants.decode.kernel.config import FmhaDecodeConfig
from flashinfer.attention.prims_ts.variants.decode.launch import (
    COMPILE_OPTIONS,
    DecodeCompileSpec,
    DecodeLaunchSpec,
    DecodeWorkspaceLayout,
    decode_launch_spec_from_config,
    decode_reducer_compile_spec,
    decode_scratch_shapes,
    make_decode_workspace_layout,
)
from flashinfer.attention.prims_ts.variants.decode.launch import (
    get_compiled_decode as compile_stock,
)
from flashinfer.attention.prims_ts.variants.decode.validation import (
    decode_output_shape,
    validate_decode_policy_kv_tile_size,
    validate_decode_query_head_extent,
    validate_head_geometry,
    validate_max_kv_len,
    validate_seq_len_q,
    validate_storage_page_size,
    validate_window_left,
)
from flashinfer.utils import get_device_sm_count

from .kernel import launch_decode_kernel
from .reduction import launch_separate_reduction as early_reduction


@dataclass(frozen=True)
class DecodePolicy:
    """Specializations for one plan, never installed on a shared module."""

    make_config: Callable
    early_release: bool = False
    reducer: Callable | None = None
    reducer_key: tuple = ()
    swa_postinit: bool = False

    def __post_init__(self):
        if (self.reducer is not None) != bool(self.reducer_key):
            raise ValueError("A custom reducer must have its own persistent cache key")
        if self.swa_postinit and not self.early_release:
            raise ValueError("SWA postinit requires early PDL release")


@dataclass
class _ErgoConfig(FmhaDecodeConfig):
    swa_postinit: bool = False
    early_launch_dependents: bool = False


@functools.cache
def kernel_digest():
    here = Path(__file__).parent
    h = hashlib.sha256()
    for name in ("kernel.py", "reduction.py", "launch.py"):
        h.update((here / name).read_bytes())
    return h.hexdigest()


def get_compiled_decode(
    policy: DecodePolicy,
    compile_spec: DecodeCompileSpec,
):
    """Compile and cache one batch-dynamic TS decode topology."""

    if not policy.early_release and policy.reducer is None:
        return compile_stock(compile_spec)
    device_index = compile_spec.device_index
    num_qo_heads = compile_spec.num_qo_heads
    num_kv_heads = compile_spec.num_kv_heads
    head_dim = compile_spec.head_dim
    q_dtype_key = compile_spec.q_dtype_key
    k_dtype_key = compile_spec.k_dtype_key
    v_dtype_key = compile_spec.v_dtype_key
    out_dtype_key = compile_spec.out_dtype_key
    # Both layouts retain the flattened tensor ABI; only the offset source differs.
    packed_query = True
    uniform_q = not compile_spec.packed_query
    max_active_clusters = compile_spec.max_active_clusters
    kv_prefix_mode = compile_spec.kv_prefix_mode
    kv_lengths_mode = compile_spec.kv_lengths_mode

    if kv_prefix_mode not in ("dynamic", "planned_full"):
        raise ValueError(f"unsupported KV-prefix compile mode {kv_prefix_mode!r}")
    if kv_lengths_mode not in ("dynamic", "planned_uniform_max"):
        raise ValueError(f"unsupported KV-length compile mode {kv_lengths_mode!r}")
    static_full_split_prefix = kv_prefix_mode == "planned_full"
    static_native_uniform_kv = kv_lengths_mode == "planned_uniform_max"

    import cutlass
    import cutlass.cute as cute
    from cuda.bindings import driver as cuda_drv
    from flashinfer.attention.prims_ts.variants.decode.kernel.device.direct_sparse_metadata import (
        DirectSparseMetadataView,
    )
    from flashinfer.attention.prims_ts.variants.decode.kernel.device.q_rows import (
        UniformQueryOffsets,
    )

    seq_len_q = cute.sym_int()
    direct_q1_spec = compile_spec.direct_q1_spec

    q_dtype = cutlass_dtype(q_dtype_key)
    k_dtype = cutlass_dtype(k_dtype_key)
    v_dtype = cutlass_dtype(v_dtype_key)
    out_dtype = cutlass_dtype(out_dtype_key)
    cfg = _ErgoConfig(
        **dict(compile_spec.config_items),
        swa_postinit=policy.swa_postinit,
        early_launch_dependents=policy.early_release,
    )
    if policy.swa_postinit and not (
        cfg.use_pdl and cfg.use_sliding_window_causal and not cfg.use_split_kv
    ):
        raise ValueError("Ergo SWA postinit requires a one-split PDL window")
    source_key = ("ergo_prims_ts_early", kernel_digest(), policy.early_release)
    k_storage_dtype = cutlass.Uint8 if k_dtype == cutlass.Float4E2M1FN else k_dtype
    v_storage_dtype = cutlass.Uint8 if v_dtype == cutlass.Float4E2M1FN else v_dtype
    storage_page_size = int(cfg.effective_storage_tokens_per_page)
    partial_dtype = out_dtype
    if cfg.use_separate_reduction_kernel and out_dtype in (
        cutlass.BFloat16,
        cutlass.Float8E4M3FN,
    ):
        partial_dtype = cutlass.BFloat16
    elif out_dtype == cutlass.Float8E4M3FN or not cfg.use_split_kv:
        partial_dtype = cutlass.Float16

    Int32 = cutlass.Int32
    Int64 = cutlass.Int64
    Float32 = cutlass.Float32

    @cute.jit
    def main_tensor_adapter(
        q: cute.Tensor,
        k_cache: cute.Tensor,
        v_cache: cute.Tensor,
        k_sf_cache: cute.Tensor,
        v_sf_cache: cute.Tensor,
        out: cute.Tensor,
        lse: cute.Tensor | None,
        seq_lens_kv: cute.Tensor,
        cu_seqlens_q: cute.Tensor,
        block_table: cute.Tensor,
        q_token_kv_block_sparse_page_memberships: cute.Tensor,
        partial_o: cute.Tensor,
        partial_stats: cute.Tensor,
        split_kv_counter: cute.Tensor,
        attention_sinks: cute.Tensor,
        num_physical_kv_pages: cutlass.Int64,
        k_page_stride: cutlass.Int64,
        k_head_stride: cutlass.Int64,
        k_token_stride: cutlass.Int64,
        v_page_stride: cutlass.Int64,
        v_head_stride: cutlass.Int64,
        v_token_stride: cutlass.Int64,
        k_sf_page_stride: cutlass.Int64,
        v_sf_page_stride: cutlass.Int64,
        k_sf_head_stride: cutlass.Int64,
        k_sf_token_stride: cutlass.Int64,
        v_sf_head_stride: cutlass.Int64,
        v_sf_token_stride: cutlass.Int64,
        softmax_scale: cutlass.Float32 | cute.Tensor,
        output_scale: cutlass.Float32 | cute.Tensor,
        requested_splits: cutlass.Int32,
        max_q_len: cutlass.Int32,
        direct_q1_inputs: tuple,
        runtime_max_kv_len: cutlass.Int32,
        stream: cuda_drv.CUstream,
        static_cfg: cutlass.Constexpr[FmhaDecodeConfig],
        static_num_qo_heads: cutlass.Constexpr[int],
        static_num_kv_heads: cutlass.Constexpr[int],
        static_head_dim: cutlass.Constexpr[int],
        static_max_active_clusters: cutlass.Constexpr[int],
        static_full_split_prefix: cutlass.Constexpr[bool],
        static_native_uniform_kv: cutlass.Constexpr[bool],
    ) -> None:
        """Adapt TVM-FFI tensors to the dense block-table pointer launcher."""

        pattern_heads = num_sparse_pattern_heads(
            static_num_kv_heads, static_cfg.shares_sparse_pattern
        )
        batch_size = Int32(cute.size(seq_lens_kv)) // Int32(pattern_heads)
        q_offsets_iter = cu_seqlens_q.iterator
        if cutlass.const_expr(uniform_q):
            q_offsets_iter = UniformQueryOffsets(Int32(q.shape[0]) // batch_size)
        total_q_tokens = Int32(q.shape[0])
        if cutlass.const_expr(not static_cfg.use_variable_seqlens_q):
            # Fixed-Q is a distinct specialization. Keep a uniform TVM-FFI
            # wrapper signature, but pass a real null pointer to the kernel so
            # fixed launches have no Q-offset metadata semantics.
            q_offsets_iter = cute.make_ptr(Int32, 0)
        else:
            total_q_tokens = Int32(q.shape[0])

        lengths_iter = seq_lens_kv.iterator
        pages_iter = block_table.iterator
        if cutlass.const_expr(direct_q1_spec is not None):
            lengths_iter = DirectSparseMetadataView(
                direct_q1_inputs,
                cu_seqlens_q,
                packed=static_cfg.use_variable_seqlens_q,
                model_len=direct_q1_inputs[4],
                page_size=storage_page_size,
                page_capacity=direct_q1_inputs[5],
                sparse_block_size=direct_q1_spec.kv_block_size,
                count_current_block_in_topk=direct_q1_spec.count_current_block_in_topk,
                fixed_query_len=direct_q1_inputs[6],
                fixed_query_layout=direct_q1_spec.fixed_query_layout,
                fragment_size=static_cfg.num_tokens_per_page,
                lengths=True,
            )
            pages_iter = DirectSparseMetadataView(
                direct_q1_inputs,
                cu_seqlens_q,
                packed=static_cfg.use_variable_seqlens_q,
                model_len=direct_q1_inputs[4],
                page_size=storage_page_size,
                page_capacity=direct_q1_inputs[5],
                sparse_block_size=direct_q1_spec.kv_block_size,
                count_current_block_in_topk=direct_q1_spec.count_current_block_in_topk,
                fixed_query_len=direct_q1_inputs[6],
                fixed_query_layout=direct_q1_spec.fixed_query_layout,
                fragment_size=static_cfg.num_tokens_per_page,
                lengths=False,
            )

        launch_decode_kernel(
            (
                batch_size,
                Int32(static_num_qo_heads),
                Int32(static_num_kv_heads),
                runtime_max_kv_len,
                Int32(static_head_dim),
            ),
            q.iterator,
            k_cache.iterator,
            v_cache.iterator,
            k_sf_cache.iterator,
            v_sf_cache.iterator,
            out.iterator,
            lengths_iter,
            q_offsets_iter,
            total_q_tokens,
            pages_iter,
            q_token_kv_block_sparse_page_memberships.iterator,
            partial_o.iterator,
            partial_stats.iterator,
            split_kv_counter.iterator,
            attention_sinks.iterator,
            softmax_scale.iterator if compile_spec.scale_types[0] else softmax_scale,
            output_scale.iterator if compile_spec.scale_types[1] else output_scale,
            Int32(0),
            Int32(static_max_active_clusters),
            stream,
            static_cfg,
            None,
            False,
            True,
            Int64(block_table.stride[0]),
            Int32(block_table.shape[1]),
            Int32(q_token_kv_block_sparse_page_memberships.stride[0]),
            num_physical_kv_pages,
            k_page_stride,
            k_head_stride,
            k_token_stride,
            v_page_stride,
            v_head_stride,
            v_token_stride,
            k_sf_page_stride,
            v_sf_page_stride,
            k_sf_head_stride,
            k_sf_token_stride,
            v_sf_head_stride,
            v_sf_token_stride,
            static_full_split_prefix,
            static_native_uniform_kv,
            lse_ptr=lse.iterator if lse is not None else None,
            requested_splits=requested_splits if static_cfg.runtime_split_kv else None,
            max_q_len=max_q_len,
            runtime_q_capacity_rows=(
                Int32(partial_o.shape[-2])
                if static_cfg.use_split_kv
                else max_q_len * Int32(static_num_qo_heads // static_num_kv_heads)
            ),
        )

    reduction_tensor_adapter = None
    if cfg.use_separate_reduction_kernel:
        launch_separate_reduction = policy.reducer or early_reduction

        @cute.jit
        def reduction_tensor_adapter(
            out: cute.Tensor,
            lse: cute.Tensor | None,
            seq_lens_kv: cute.Tensor,
            cu_seqlens_q: cute.Tensor,
            partial_o: cute.Tensor,
            partial_stats: cute.Tensor,
            attention_sinks: cute.Tensor,
            requested_splits: cutlass.Int32,
            max_q_len: cutlass.Int32,
            direct_q1_inputs: tuple,
            runtime_max_kv_len: cutlass.Int32,
            stream: cuda_drv.CUstream,
            static_cfg: cutlass.Constexpr[FmhaDecodeConfig],
            static_num_qo_heads: cutlass.Constexpr[int],
            static_num_kv_heads: cutlass.Constexpr[int],
            static_head_dim: cutlass.Constexpr[int],
            static_full_split_prefix: cutlass.Constexpr[bool],
        ) -> None:
            """Adapt TVM-FFI tensors to the raw standalone split reducer."""

            pattern_heads = num_sparse_pattern_heads(
                static_num_kv_heads, static_cfg.shares_sparse_pattern
            )
            batch_size = Int32(cute.size(seq_lens_kv)) // Int32(pattern_heads)
            q_offsets_iter = cu_seqlens_q.iterator
            if cutlass.const_expr(uniform_q):
                q_offsets_iter = UniformQueryOffsets(Int32(out.shape[0]) // batch_size)
            if cutlass.const_expr(not static_cfg.use_variable_seqlens_q):
                q_offsets_iter = cute.make_ptr(Int32, 0)

            lengths_iter = seq_lens_kv.iterator
            if cutlass.const_expr(direct_q1_spec is not None):
                lengths_iter = DirectSparseMetadataView(
                    direct_q1_inputs,
                    cu_seqlens_q,
                    packed=static_cfg.use_variable_seqlens_q,
                    model_len=direct_q1_inputs[4],
                    page_size=storage_page_size,
                    page_capacity=direct_q1_inputs[5],
                    sparse_block_size=direct_q1_spec.kv_block_size,
                    count_current_block_in_topk=direct_q1_spec.count_current_block_in_topk,
                    fixed_query_len=direct_q1_inputs[6],
                    fixed_query_layout=direct_q1_spec.fixed_query_layout,
                    fragment_size=static_cfg.num_tokens_per_page,
                    lengths=True,
                )
            launch_separate_reduction(
                (
                    batch_size,
                    Int32(static_num_qo_heads),
                    Int32(static_num_kv_heads),
                    runtime_max_kv_len,
                    Int32(static_head_dim),
                ),
                out.iterator,
                lengths_iter,
                q_offsets_iter,
                partial_o.iterator,
                partial_stats.iterator,
                attention_sinks.iterator,
                stream,
                static_cfg,
                static_full_split_prefix,
                lse_ptr=lse.iterator if lse is not None else None,
                requested_splits=requested_splits
                if static_cfg.runtime_split_kv
                else None,
                runtime_q_capacity_rows=Int32(partial_o.shape[-2]),
            )

    physical_pages = cute.sym_int()
    logical_pages = cute.sym_int()
    block_table_row_stride = cute.sym_int64(divisibility=1)
    membership_words = cute.sym_int()
    k_outer_stride = cute.sym_int64(divisibility=1)
    k_head_stride = cute.sym_int64(divisibility=1)
    k_token_stride = cute.sym_int64(divisibility=1)
    v_outer_stride = cute.sym_int64(divisibility=1)
    v_head_stride = cute.sym_int64(divisibility=1)
    v_token_stride = cute.sym_int64(divisibility=1)
    k_sf_outer_stride = cute.sym_int64(divisibility=1)
    k_sf_head_stride = cute.sym_int64(divisibility=1)
    k_sf_token_stride = cute.sym_int64(divisibility=1)
    v_sf_outer_stride = cute.sym_int64(divisibility=1)
    v_sf_head_stride = cute.sym_int64(divisibility=1)
    v_sf_token_stride = cute.sym_int64(divisibility=1)
    batch_size = cute.sym_int()
    total_q_tokens = cute.sym_int()
    runtime_num_q_offsets = cute.sym_int()
    q_shape = (
        (total_q_tokens, num_qo_heads, head_dim)
        if packed_query
        else (
            (batch_size, num_qo_heads, head_dim)
            if seq_len_q == 1
            else (batch_size, seq_len_q, num_qo_heads, head_dim)
        )
    )
    q_fake = cute.runtime.make_fake_compact_tensor(
        q_dtype,
        q_shape,
        stride_order=tuple(reversed(range(len(q_shape)))),
        assumed_align=16,
    )
    k_storage_head_dim = head_dim // 2 if k_dtype == cutlass.Float4E2M1FN else head_dim
    v_storage_head_dim = head_dim // 2 if v_dtype == cutlass.Float4E2M1FN else head_dim
    if cfg.use_nvfp4_interleaved_kv:
        k_storage_head_dim = v_storage_head_dim = cfg.nvfp4_interleaved_row_bytes
    k_fake = cute.runtime.make_fake_tensor(
        k_storage_dtype,
        (physical_pages, num_kv_heads, storage_page_size, k_storage_head_dim),
        stride=(
            k_outer_stride,
            k_head_stride,
            k_token_stride,
            1,
        ),
        assumed_align=16,
    )
    v_fake = cute.runtime.make_fake_tensor(
        v_storage_dtype,
        (physical_pages, num_kv_heads, storage_page_size, v_storage_head_dim),
        stride=(
            v_outer_stride,
            v_head_stride,
            v_token_stride,
            1,
        ),
        assumed_align=16,
    )
    out_shape = decode_output_shape(
        batch_size=batch_size,
        num_qo_heads=num_qo_heads,
        seq_len_q=seq_len_q,
        head_dim=head_dim,
        total_q_tokens=total_q_tokens if packed_query else None,
    )
    out_fake = cute.runtime.make_fake_compact_tensor(
        out_dtype,
        out_shape,
        stride_order=tuple(reversed(range(len(out_shape)))),
        assumed_align=16,
    )

    # Describe row-major symbolic storage; assumed_align is in bytes.
    def fake_compact(dtype, shape, assumed_align):
        return cute.runtime.make_fake_compact_tensor(
            dtype,
            shape,
            stride_order=tuple(reversed(range(len(shape)))),
            assumed_align=assumed_align,
        )

    lse_fake = (
        fake_compact(Float32, q_shape[:-1], 4) if cfg.lse_mode != "none" else None
    )
    pattern_heads = num_sparse_pattern_heads(num_kv_heads, cfg.shares_sparse_pattern)
    metadata_rows = batch_size * pattern_heads
    seq_lens_kv_fake = fake_compact(Int32, (metadata_rows,), 4)
    cu_seqlens_q_fake = fake_compact(
        Int32, (runtime_num_q_offsets,) if packed_query else (1,), 4
    )
    block_table_fake = cute.runtime.make_fake_tensor(
        Int32,
        (metadata_rows, logical_pages),
        stride=(block_table_row_stride, 1),
        assumed_align=4,
    )
    q_token_kv_block_sparse_page_memberships_fake = fake_compact(
        Int32, (metadata_rows, membership_words), 4
    )
    partial_o_shape, partial_stats_shape, counter_shape = decode_scratch_shapes(
        cfg,
        batch_size=batch_size,
        num_qo_heads=num_qo_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        seq_len_q=seq_len_q,
    )
    partial_o_fake = fake_compact(partial_dtype, partial_o_shape, 16)
    partial_stats_fake = fake_compact(Float32, partial_stats_shape, 16)
    counter_fake = fake_compact(Int32, counter_shape, 4)
    attention_sinks_fake = fake_compact(
        Float32, (num_qo_heads,) if cfg.use_attention_sinks else (1,), 4
    )
    if cfg.uses_nvfp4_scale_tensors:
        # QToken-route scale tensors may be strided HND views, like the packed
        # K/V (FmhaDecodeConfig.sf_tma_reshape_factor).
        sf_shape = (physical_pages, num_kv_heads, storage_page_size, head_dim // 16)
        k_sf_fake = cute.runtime.make_fake_tensor(
            cutlass.Float8E4M3FN,
            sf_shape,
            stride=(k_sf_outer_stride, k_sf_head_stride, k_sf_token_stride, 1),
            assumed_align=16,
        )
        v_sf_fake = cute.runtime.make_fake_tensor(
            cutlass.Float8E4M3FN,
            sf_shape,
            stride=(v_sf_outer_stride, v_sf_head_stride, v_sf_token_stride, 1),
            assumed_align=16,
        )
    else:
        k_sf_fake = fake_compact(cutlass.Uint8, (1,), 1)
        v_sf_fake = fake_compact(cutlass.Uint8, (1,), 1)
    stream_fake = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    direct_q1_fake: tuple = ()
    if direct_q1_spec is not None:
        rows = cute.sym_int()
        direct_q1_fake = (
            cute.runtime.make_fake_tensor(
                Int32,
                (
                    (rows, cute.sym_int())
                    if cfg.shares_sparse_pattern
                    else (rows, num_kv_heads, cute.sym_int())
                ),
                stride=(
                    (cute.sym_int64(), 1)
                    if cfg.shares_sparse_pattern
                    else (cute.sym_int64(), cute.sym_int64(), 1)
                ),
                assumed_align=4,
            ),
            cute.runtime.make_fake_tensor(
                Int32,
                (cute.sym_int(), cute.sym_int()),
                stride=(cute.sym_int64(), 1),
                assumed_align=4,
            ),
            (
                None
                if direct_q1_spec.fixed_query_layout
                else fake_compact(Int32, (rows,), 4)
            ),
            fake_compact(
                Int64 if direct_q1_spec.position_dtype_key == "int64" else Int32,
                (cute.sym_int(),) if direct_q1_spec.fixed_query_layout else (rows,),
                4,
            ),
            Int32(0),
            Int32(0),
            Int32(0),
        )

    with torch.cuda.device(device_index):
        compiled_main = build_and_load_attention_kernel(
            "decode",
            "main",
            compile_spec,
            COMPILE_OPTIONS,
            lambda: cute.compile(
                main_tensor_adapter,
                q_fake,
                k_fake,
                v_fake,
                k_sf_fake,
                v_sf_fake,
                out_fake,
                lse_fake,
                seq_lens_kv_fake,
                cu_seqlens_q_fake,
                block_table_fake,
                q_token_kv_block_sparse_page_memberships_fake,
                partial_o_fake,
                partial_stats_fake,
                counter_fake,
                attention_sinks_fake,
                *(Int64(1),) * 13,
                fake_scale(compile_spec.scale_types[0]),
                fake_scale(compile_spec.scale_types[1]),
                Int32(1),
                Int32(0),
                direct_q1_fake,
                Int32(0),
                stream_fake,
                cfg,
                num_qo_heads,
                num_kv_heads,
                head_dim,
                max_active_clusters,
                static_full_split_prefix,
                static_native_uniform_kv,
                options=COMPILE_OPTIONS,
            ),
            extra=(source_key, ("swa_postinit", policy.swa_postinit)),
        )
        compiled_reducer = None
        if cfg.use_separate_reduction_kernel:
            assert reduction_tensor_adapter is not None
            reducer_spec = decode_reducer_compile_spec(compile_spec)
            reducer_cfg = _ErgoConfig(
                **dict(reducer_spec.config_items),
                early_launch_dependents=policy.early_release,
            )
            compiled_reducer = build_and_load_attention_kernel(
                "decode",
                "reducer",
                reducer_spec,
                COMPILE_OPTIONS,
                lambda: cute.compile(
                    reduction_tensor_adapter,
                    out_fake,
                    lse_fake,
                    seq_lens_kv_fake,
                    cu_seqlens_q_fake,
                    partial_o_fake,
                    partial_stats_fake,
                    attention_sinks_fake,
                    Int32(1),
                    Int32(0),
                    direct_q1_fake,
                    Int32(0),
                    stream_fake,
                    reducer_cfg,
                    num_qo_heads,
                    num_kv_heads,
                    head_dim,
                    static_full_split_prefix,
                    options=COMPILE_OPTIONS,
                ),
                extra=(source_key, *policy.reducer_key),
            )

    return compiled_main, compiled_reducer


def resolve_decode_launch_spec(
    policy: DecodePolicy,
    device_index: int,
    batch_size: int,
    num_qo_heads: int,
    num_kv_heads: int,
    head_dim: int,
    page_size: int,
    max_kv_len: int,
    seq_len_q: int,
    q_dtype_key: str,
    k_dtype_key: str,
    v_dtype_key: str,
    out_dtype_key: str,
    kv_layout: str,
    mask_type: str,
    packed_query: bool,
    window_left: int,
    storage_page_size: Optional[int] = None,
    use_q_token_kv_block_sparse_route: bool = False,
    use_pdl: bool = False,
    split_kv: bool = True,
    share_pattern_across_kv_heads: bool = True,
    use_attention_sinks: bool = False,
) -> DecodeLaunchSpec:
    """Resolve automatic policy and workspace geometry without compiling."""

    seq_len_q = validate_seq_len_q(seq_len_q)
    validate_head_geometry(num_qo_heads, num_kv_heads)
    validate_decode_query_head_extent(
        batch_size=batch_size,
        num_qo_heads=num_qo_heads,
        max_q_len=seq_len_q,
    )
    max_kv_len = validate_max_kv_len(max_kv_len, "max_kv_len")
    window_left = validate_window_left(window_left, mask_type)
    storage_page_size = validate_storage_page_size(
        page_size,
        page_size if storage_page_size is None else storage_page_size,
    )

    from flashinfer.attention.prims_ts.variants.decode.kernel.config import (
        arch_config_args,
        get_max_active_clusters_for_cluster_size,
        make_q_tile_geometry,
    )
    from flashinfer.attention.prims_ts.variants.decode.kernel.device.constants import (
        MIN_LOOP_ITERS_PER_SPLIT,
    )

    make_decode_config = policy.make_config

    validate_layout(kv_layout)
    q_dtype = cutlass_dtype(q_dtype_key)
    k_dtype = cutlass_dtype(k_dtype_key)
    v_dtype = cutlass_dtype(v_dtype_key)
    out_dtype = cutlass_dtype(out_dtype_key)
    arch_args = arch_config_args(torch.cuda.get_device_capability(device_index))

    # Resolve a candidate against this request geometry and device policy.
    def make_config(
        args: object | None = None,
        *,
        split_kv_mode: str = "disabled",
        splits_kv: int = -1,
        max_splits_kv: int | None = None,
        min_loop_iters_per_split: int = MIN_LOOP_ITERS_PER_SPLIT,
    ) -> "FmhaDecodeConfig":
        return make_decode_config(
            headdim=head_dim,
            args=(arch_args, args),
            seq_len_q=seq_len_q,
            seq_len_kv=max_kv_len,
            batch_size=batch_size,
            num_heads_q=num_qo_heads,
            num_heads_kv=num_kv_heads,
            q_dtype=q_dtype,
            k_dtype=k_dtype,
            v_dtype=v_dtype,
            o_dtype=out_dtype,
            qkv_layout="pagedKv",
            num_tokens_per_page=page_size,
            storage_tokens_per_page=storage_page_size,
            split_kv_mode=split_kv_mode,
            splits_kv=splits_kv,
            max_splits_kv=max_splits_kv,
            min_loop_iters_per_split=min_loop_iters_per_split,
            mask_type=mask_type,
            sliding_window_causal=window_left >= 0,
            attention_window_size=window_left + 1 if window_left >= 0 else 0,
            auto_tuner=True,
            split_kv=split_kv,
            use_attention_sinks=use_attention_sinks,
        )

    # Count logical Q CTAs per KV head, before split-KV fanout.
    def q_ctas(config: "FmhaDecodeConfig") -> int:
        geometry = make_q_tile_geometry(
            rows_per_cta=config.tile_size_q,
            heads_q_per_kv=num_qo_heads // num_kv_heads,
            groups_tokens_heads_q=config.groups_tokens_heads_q,
        )
        return max(int(geometry.num_q_ctas(seq_len_q)), 1)

    # Check CTA or cluster occupancy for the complete nonpersistent grid.
    def fits_one_service_wave(config: "FmhaDecodeConfig", num_q_ctas: int) -> bool:
        logical_grid = batch_size * num_kv_heads * num_q_ctas
        if config.use_persistent_scheduler:
            return False
        if config.use_cluster_smem_reduction:
            cluster_capacity = get_max_active_clusters_for_cluster_size(
                int(config.splits_kv)
            )
            return cluster_capacity > 0 and logical_grid <= cluster_capacity
        split_fanout = int(config.splits_kv) if config.use_split_kv else 1
        return logical_grid * split_fanout <= max_active_clusters

    # Device capacity participates in automatic selection. Resolve it in the
    # target device context without introducing caller-visible policy knobs.
    with torch.cuda.device(device_index):
        max_active_clusters = get_max_active_clusters_for_cluster_size(1)
        if use_q_token_kv_block_sparse_route:
            # Imported here: the QToken package imports decode at module load.
            from flashinfer.attention.prims_ts.variants.q_token_kv_block_sparse_metadata.grouping import (
                resolve_decode_config,
            )

            cfg = resolve_decode_config(
                make_config,
                batch_size=batch_size,
                num_qo_heads=num_qo_heads,
                num_kv_heads=num_kv_heads,
                head_dim=head_dim,
                page_size=page_size,
                max_kv_len=max_kv_len,
                group_size=seq_len_q,
                q_dtype_key=q_dtype_key,
                k_dtype_key=k_dtype_key,
                v_dtype_key=v_dtype_key,
                out_dtype_key=out_dtype_key,
                mask_type=mask_type,
                packed_query=packed_query,
                window_left=window_left,
                max_active_clusters=max_active_clusters,
                use_pdl=use_pdl,
                split_kv=split_kv,
                share_pattern_across_kv_heads=share_pattern_across_kv_heads,
            )
        else:
            config_overrides = {"use_pdl": use_pdl}
            if packed_query:
                config_overrides["use_variable_seqlens_q"] = True
            cfg = make_config(config_overrides)

            # A grouped fixed-Q launch can leave most of the first service wave
            # idle. In that regime, evaluate the narrowest supported Swaps head
            # band. Keep it only when the extra head-band CTAs fit in the same
            # resident wave without reducing KV fanout or changing topology.
            if (
                seq_len_q == 1
                and not packed_query
                and cfg.groups_tokens_heads_q
                and not cfg.use_keeps_mma_ab
            ):
                grouped_q_ctas = q_ctas(cfg)
                head_band_geometry = make_q_tile_geometry(
                    rows_per_cta=8,
                    heads_q_per_kv=num_qo_heads // num_kv_heads,
                    groups_tokens_heads_q=False,
                )
                head_band_q_ctas = max(int(head_band_geometry.num_q_ctas(seq_len_q)), 1)
                head_band_cfg = None
                if head_band_q_ctas > grouped_q_ctas and fits_one_service_wave(
                    cfg, head_band_q_ctas
                ):
                    try:
                        head_band_cfg = make_config(
                            {
                                "groups_tokens_heads_q": False,
                                "tile_size_q": 8,
                                "use_pdl": use_pdl,
                            }
                        )
                    except ValueError:
                        head_band_cfg = None
                if head_band_cfg is not None:
                    same_launch_topology = all(
                        getattr(cfg, field) == getattr(head_band_cfg, field)
                        for field in (
                            "use_split_kv",
                            "splits_kv",
                            "max_splits_kv",
                            "use_cluster_smem_reduction",
                            "use_separate_reduction_kernel",
                            "use_persistent_scheduler",
                        )
                    )
                    if same_launch_topology and fits_one_service_wave(
                        head_band_cfg, q_ctas(head_band_cfg)
                    ):
                        cfg = head_band_cfg

            q_token_kv_block_sparse_scattered_fp8 = (
                page_size == 4
                and storage_page_size > page_size
                and q_dtype_key == "float8_e4m3fn"
            )
            unsafe_direct_swaps = not cfg.use_split_kv and not cfg.use_keeps_mma_ab
            unsafe_split_publisher = (
                cfg.use_split_kv and not cfg.use_separate_reduction_kernel
            )
            if q_token_kv_block_sparse_scattered_fp8 and (
                unsafe_direct_swaps or unsafe_split_publisher
            ):
                if not split_kv:
                    raise NotImplementedError(
                        "this FP8 encoded-subpage profile requires split-KV; "
                        "no qualified direct recipe is available with split_kv=False"
                    )
                # Direct, fused-GMEM, and cluster-SMEM publication are not
                # qualified with encoded subpage locators on the FP8 pipeline.
                safe_splits = int(cfg.splits_kv) if cfg.use_split_kv else 2
                safe_tile_size_q = max(int(cfg.tile_size_q), 16)
                cfg = make_config(
                    {
                        "groups_tokens_heads_q": cfg.groups_tokens_heads_q,
                        "tile_size_q": safe_tile_size_q,
                        "use_variable_seqlens_q": packed_query,
                        "use_pdl": use_pdl,
                    },
                    split_kv_mode="gmem_reduction_with_separate_kernel",
                    splits_kv=safe_splits,
                    max_splits_kv=safe_splits,
                )

    requested_splits = int(cfg.splits_kv)
    if cfg.use_split_kv and not use_q_token_kv_block_sparse_route:
        sm_count = get_device_sm_count(torch.device("cuda", device_index))
        requested_splits = min(requested_splits, sm_count)
        # GMEM capacity is a device bound, independent of the runtime fanout.
        # It only bounds the fanout: compact partials are strided by the
        # runtime fanout, so capacity does not size scratch.
        # Keep Q/batch fusion within CUDA's grid-Z limit; larger grids retain
        # the original exact-fanout launch. Cluster sizes remain resident topology.
        compact_grid = batch_size * q_ctas(cfg) <= 65535
        capacity = (
            requested_splits
            if cfg.use_cluster_smem_reduction or not compact_grid
            else sm_count
        )
        cfg = replace(
            cfg,
            splits_kv=capacity,
            max_splits_kv=capacity,
            runtime_split_kv=compact_grid,
        )
    validate_decode_policy_kv_tile_size(cfg)
    resolved = decode_launch_spec_from_config(
        cfg,
        batch_size=batch_size,
        num_qo_heads=num_qo_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        seq_len_q=seq_len_q,
        max_active_clusters=int(max_active_clusters),
        requested_splits=requested_splits if cfg.use_split_kv else None,
    )
    # Fused GMEM split plans publish through the counters, so they must fit the
    # shared reserve. Separate-reduction plans (e.g. FP8 page-4 encoded-subpage,
    # which always splits) never touch the counters and may exceed it.
    assert (
        use_q_token_kv_block_sparse_route
        or not cfg.use_split_kv
        or cfg.use_separate_reduction_kernel
        or resolved.scratch_reserve == 2 * int(max_active_clusters)
    ), "fused GMEM split counters exceed the shared workspace reserve"
    # Report the runtime fanout separately from the SM-bound workspace capacity.
    policy = dict(resolved.policy)
    policy["splits_kv"] = requested_splits
    return replace(
        resolved, policy=tuple(policy.items()), requested_splits=requested_splits
    )


def resolve_decode_workspace_layout(
    policy: DecodePolicy,
    batch_size: int,
    num_qo_heads: int,
    num_kv_heads: int,
    head_dim: int,
    page_size: int,
    max_kv_len: int,
    seq_len_q: int,
    q_dtype: torch.dtype,
    k_dtype: torch.dtype,
    v_dtype: torch.dtype,
    out_dtype: torch.dtype,
    kv_layout: str,
    mask_type: str,
    packed_query: bool,
    window_left: int,
    storage_page_size: int,
    device: Optional[Union[int, str, torch.device]],
    use_q_token_kv_block_sparse_route: bool = False,
    use_pdl: bool = False,
    split_kv: bool = True,
    share_pattern_across_kv_heads: bool = True,
    use_attention_sinks: bool = False,
    validate: bool = True,
) -> DecodeWorkspaceLayout:
    """Resolve the byte layout for one already-validated semantic key."""

    resolved_device, device_index = resolve_cuda_device(device)
    if validate:
        validate_runtime_device(resolved_device)
    spec = resolve_decode_launch_spec(
        policy,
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
        kv_layout,
        mask_type,
        packed_query,
        window_left,
        storage_page_size,
        use_q_token_kv_block_sparse_route,
        use_pdl,
        split_kv,
        share_pattern_across_kv_heads,
        use_attention_sinks,
    )
    return make_decode_workspace_layout(
        spec.scratch_shapes,
        out_dtype,
        use_separate_reduction_kernel=spec.config.use_separate_reduction_kernel,
        use_split_kv=spec.config.use_split_kv,
        scratch_reserve=spec.scratch_reserve,
    )
