# SPDX-License-Identifier: Apache-2.0
"""Byte parity for Ergo top-8, including masks changed between graph replays."""

import math

import pytest
import torch


def _exercise(gate_dispatch, rows, launch, stride, count_shape):
    from sglang.kernels.ops.moe.dsv4 import mega_moe_pre_dispatch
    from sglang.kernels.ops.moe.moe_fused_gate import moe_fused_gate

    capacity = 3840
    device = "cuda"
    # The first eight rows cover all BF16 payloads.
    x = (
        torch.arange(rows * 8192, dtype=torch.int32, device=device)
        .short()
        .view(torch.bfloat16)
        .reshape(rows, 8192)
    )
    scores = torch.randn(rows, 256, device=device)
    bias = torch.randn(256, device=device)
    count = (
        None
        if count_shape is None
        else torch.full(count_shape, rows, dtype=torch.int32, device=device)
    )

    def buffers():
        return (
            torch.empty((capacity, 8192), dtype=torch.int8, device=device),
            torch.empty((capacity, stride), dtype=torch.int32, device=device)[:, :64],
            torch.empty((capacity, 8), dtype=torch.int64, device=device),
            torch.empty((capacity, 8), dtype=torch.float32, device=device),
        )

    ref, out = buffers(), buffers()

    def candidate():
        gate_dispatch(x, scores, bias, *out, launch, 128, num_token_non_padded=count)

    candidate()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        candidate()

    for idx, bound in enumerate([rows, 0, 1, max(rows - 1, 0), 8 * launch]):
        if count is not None:
            count.fill_(bound)
        scores.normal_()
        bias.normal_()
        if idx >= 2:
            bias.zero_()
            scores.round_()
            if rows:
                scores[0].fill_(-torch.inf)
            if rows >= 2:
                scores[1].zero_()
            if rows >= 3:
                scores[2].fill_(torch.nan)
            if rows >= 4:
                scores[3, ::7].fill_(torch.inf)
        for tensor in (*ref, *out):
            tensor.view(torch.uint8).fill_(0x35)
        weights, ids = moe_fused_gate(
            scores,
            bias,
            topk=8,
            scoring_func="sigmoid",
            renormalize=True,
            routed_scaling_factor=math.sqrt(8),
            apply_routed_scaling_factor_on_output=True,
            num_token_non_padded=count,
        )
        mega_moe_pre_dispatch(x, ids, weights, *ref, quant_group_size=32)
        graph.replay()
        for actual, expected in zip(out, ref):
            a, b = actual.view(torch.uint8), expected.view(torch.uint8)
            assert torch.equal(a[:launch], b[:launch])
            assert torch.all(a[launch:] == 0x35)
        start = rows if count is None else min(rows, bound)
        assert torch.all(out[2][start:launch] == -1)
        assert torch.all(out[3][start:launch].view(torch.int32) == 0)


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3),
    reason="requires SM103",
)
@pytest.mark.parametrize(
    "rows,launch", [(0, 1), (1, 1), (5, 7), (8, 8), (16, 16), (17, 18), (36, 36)]
)
@pytest.mark.parametrize("stride,count_shape", [(64, None), (64, ()), (68, (1,))])
def test_ergo_gate_dispatch(rows, launch, stride, count_shape):
    from sgl_nvidia_mega.ergo.gate_dispatch import gate_dispatch

    with torch.cuda.stream(torch.cuda.Stream()):
        _exercise(gate_dispatch, rows, launch, stride, count_shape)
