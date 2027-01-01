# SPDX-License-Identifier: Apache-2.0
"""Bitwise checks for the two layouts of Ergo's flat BF16 router on GB300."""

import pytest
import torch
from sglang.kernels.ops.moe.ergo_router_gemv import (
    router_gemv,
    router_gemv_token_bucket,
)

from sgl_nvidia_mega.ergo.router_gemv import token_major_router

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3),
    reason="Ergo GB300 kernel test",
)


def run(x, w, token_major):
    if token_major:
        return token_major_router(x, w)
    return router_gemv(
        x,
        w,
        max_tokens=router_gemv_token_bucket(x.shape[0]),
        slices_per_cta=2,
        stage_weights=True,
    )


def test_ergo_router_flat_layouts():
    generator = torch.Generator(device="cuda").manual_seed(730)

    def sample(n):
        return torch.randn(
            (n, 8192), generator=generator, device="cuda", dtype=torch.bfloat16
        )

    w = sample(256)
    # Force ties, and exercise all partial tiles and the 64-row slice clamp.
    w[1].copy_(w[0])
    for m in range(1, 65):
        x = sample(m)
        expected = run(x, w, False)
        actual = run(x, w, True)
        assert torch.isfinite(expected).all()
        assert torch.equal(actual.view(torch.int32), expected.view(torch.int32)), m


@pytest.mark.parametrize("m", [1, 7, 14, 28, 42])
def test_ergo_router_replay(m):
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        x = torch.empty((m, 8192), device="cuda", dtype=torch.bfloat16)
        w = x.new_empty((256, 8192))
        for flag in (False, True):
            run(x.zero_(), w.zero_(), flag)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            actual = run(x, w, True)
        for _ in range(4):
            x.normal_()
            w.normal_()
            expected = run(x, w, False)
            graph.replay()
            assert torch.equal(actual.view(torch.int32), expected.view(torch.int32))


@pytest.mark.parametrize(
    "rows,hidden,experts",
    [(0, 8192, 256), (65, 8192, 256), (4, 4096, 256), (2, 8192, 128)],
)
def test_shape_guard(rows, hidden, experts):
    x = torch.empty(rows, hidden, dtype=torch.bfloat16, device="cuda")
    w = x.new_empty((experts, hidden))
    with pytest.raises(ValueError, match="Expected Ergo"):
        token_major_router(x, w)


@pytest.mark.parametrize("m", [1, 2, 8, 9, 14, 16, 21, 28, 32, 33, 64])
def test_ergo_model_router_selection(m, monkeypatch):
    from sglang.srt.models import ergo

    from sgl_nvidia_mega.ergo import router_gemv as plugin

    x = torch.randn((m, 8192), device="cuda", dtype=torch.bfloat16)
    w = torch.randn((256, 8192), device="cuda", dtype=torch.bfloat16)
    seen = []
    orig = plugin._module

    def record(capacity, slices_per_cta):
        seen.append((capacity, slices_per_cta))
        return orig(capacity, slices_per_cta)

    monkeypatch.setattr(plugin, "_module", record)
    monkeypatch.setattr(ergo, "_ROUTER_GEMV", True)
    monkeypatch.setattr(ergo, "_ROUTER_GEMV_STAGE_W", True)
    monkeypatch.setattr(ergo, "_ROUTER_GEMV_SLICES_PER_CTA", 2)
    monkeypatch.setattr(ergo, "_ROUTER_GEMV_TOKEN_MAJOR", False)
    ref = ergo._router_logits(x, w)
    assert not seen
    monkeypatch.setattr(ergo, "_ROUTER_GEMV_TOKEN_MAJOR", True)
    actual = ergo._router_logits(x, w)
    assert seen == [(router_gemv_token_bucket(m), 2 if m == 1 else 1)]
    assert torch.equal(actual.view(torch.int32), ref.view(torch.int32))
