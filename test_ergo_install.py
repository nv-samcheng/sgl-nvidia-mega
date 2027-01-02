"""Check both installed wheels with the serving Python, before launching ranks."""

import hashlib
import inspect
import json
from importlib import import_module, metadata
from pathlib import Path

import deep_gemm
import torch

import sgl_nvidia_mega


def main() -> None:
    packages = {}
    for dist, module, version in (
        ("sgl-nvidia-mega", sgl_nvidia_mega, "0.1.0.dev0+ergo.r6"),
        ("sgl-deep-gemm", deep_gemm, "0.2.9+ergo.2"),
    ):
        installed = metadata.distribution(dist)
        path = Path(module.__file__).resolve()
        if installed.version != version or module.__version__ != version:
            raise RuntimeError(f"{dist} must be {version}: {path}")
        if not path.samefile(installed.locate_file(f"{module.__name__}/__init__.py")):
            raise RuntimeError(f"{dist} is shadowed by {path}")
        packages[dist] = {"version": version, "path": str(path)}

    prims = Path(sgl_nvidia_mega.__file__).resolve().parent / "ergo" / "prims_ts"
    for source in (
        "__init__.py",
        "kernel.py",
        "launch.py",
        "reduction.py",
        "LICENSE",
        "NOTICE",
    ):
        if not (prims / source).is_file():
            raise FileNotFoundError(prims / source)
    if metadata.version("flashinfer-python") != "0.7.7":
        raise RuntimeError("Ergo Prims-TS requires FlashInfer 0.7.7")
    # The CPU builder may not have a CUDA driver for FlashInfer to import.
    digest = hashlib.sha256()
    for name in ("kernel.py", "reduction.py", "launch.py"):
        digest.update((prims / name).read_bytes())
    if torch.cuda.is_available():
        module = import_module("sgl_nvidia_mega.ergo.prims_ts")
        if module.kernel_digest() != digest.hexdigest():
            raise RuntimeError("Prims-TS JIT sources do not match the installation")

    root = Path(deep_gemm.__file__).resolve().parent
    native = root / "_C.so"
    if str(native) not in torch.ops.loaded_libraries:
        raise RuntimeError(f"Expected the installed native extension at {native}")
    for header in ("cutlass/cutlass.h", "cute/tensor.hpp", "deep_jit/utils/env.hpp"):
        if not (root / "include" / header).is_file():
            raise FileNotFoundError(header)
    api = inspect.signature(deep_gemm.mega.fp8_fp4_mega_moe)
    if (
        not {"activation", "post_expert_norm_weight", "broadcast_y"}
        <= api.parameters.keys()
    ):
        raise RuntimeError(f"Missing Ergo MegaMoE arguments: {api}")
    if sum(deep_gemm.mega.SMALL_M_FEATURES.values()) & 19 != 19:
        raise RuntimeError("Missing small-M features")

    policies = {
        name: deep_gemm.mega.configure_ergo_moe(name)
        for name in ("tp8-tuned", "wide-exact-v2", "stock")
    }
    print(
        json.dumps(
            {
                "packages": packages,
                "prims_ts": digest.hexdigest(),
                "native": str(native),
                "native_sha256": hashlib.sha256(native.read_bytes()).hexdigest(),
                "policies": policies,
                "torch": torch.__version__,
                "cuda": torch.version.cuda,
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
