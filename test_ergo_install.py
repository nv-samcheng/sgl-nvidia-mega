"""Run with the image Python outside the checkout. No GPU is required."""

import hashlib
import inspect
from importlib import metadata
from pathlib import Path

import deep_gemm
import sgl_nvidia_mega as mega
from sgl_nvidia_mega.ergo import fmha
from sgl_nvidia_mega.ergo.decode import policy, wide


def main():
    for dist, package, version in (
        ("sgl-nvidia-mega", mega, "0.1.0.dev0+ergo.2"),
        ("sgl-deep-gemm", deep_gemm, "0.2.9+ergo.1"),
    ):
        meta = metadata.distribution(dist)
        assert meta.version == package.__version__ == version
        assert meta.locate_file(package.__name__ + "/__init__.py").samefile(
            package.__file__
        )

    assert {"activation", "post_expert_norm_weight", "broadcast_y"} <= set(
        inspect.signature(deep_gemm.mega.fp8_fp4_mega_moe).parameters
    )
    assert sum(deep_gemm.mega.SMALL_M_FEATURES.values()) & 19 == 19
    root = Path(deep_gemm.__file__).parent
    for header in ("cutlass/cutlass.h", "cute/tensor.hpp", "deep_jit"):
        assert (root / "include" / header).exists(), header
    for name, expected in {
        "sm100_fp8_fp4_mega_moe": "c4da0235ef0ccb52b68a1560cb0ddc2a6ed9b30510a8f99d614740c0bf85863e",
        "ergo_grid_combine_local": "841db1225ea792fa092103ecf19200d78f78887abc2bb1293414f76c5536af6f",
        "ergo_wide_ep_group": "8e289962eb1a0bebaabfad19eeb06b0c74fed9829571f269a7689edb58005830",
    }.items():
        path = root / "include" / "deep_gemm" / "impls" / (name + ".cuh")
        assert hashlib.sha256(path.read_bytes()).hexdigest() == expected, name
    assert metadata.version("flashinfer-python") == "0.7.7"
    for source in (
        "fmhaKernels.cuh",
        "trtllm_fmha_kernel_launcher.cu",
        "fmhaReduction.cu",
    ):
        assert (Path(fmha.__file__).parent / source).is_file()
    assert not policy.active()
    assert "split_sm_count" in inspect.signature(fmha.decode).parameters
    with policy.plan_with(early=True):
        assert policy.active()
        with policy.plan_with(reducer=wide.make_launch(512, 2, True)):
            assert callable(policy.reducer.get())
        assert policy.reducer.get() is None
    assert not policy.active()
    print("Ergo installed sources, versions, native bindings and planner verified")


if __name__ == "__main__":
    main()
