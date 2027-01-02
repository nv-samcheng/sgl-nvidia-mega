# Ergo DeepGEMM for GB300

This directory builds `sgl-deep-gemm` independently of the root
`sgl-nvidia-mega` wheel. Both are needed. The DeepGEMM package is based on
[sgl-project/DeepGEMM v0.2.9](https://github.com/sgl-project/DeepGEMM/tree/d66c3ada7739c496c23638f93e0b3b3ec761adf0)
with the Ergo ReLU2 and post-expert normalization implementation. See `NOTICE`
and the included licenses. `fetch_headers.py` uses that revision's CUTLASS and
DeepJIT pins. The offline build checks the uncompressed archive digest and
includes the headers and their licenses in the native wheel.

From the repository root, on a networked host:

```sh
python3 -IB ergo_deepgemm/fetch_headers.py "$ARTIFACTS/headers.tar.gz"
```

Build from a clean source copy on the serving platform with the same compiler,
PyTorch and CUDA as the server. The GB300 environment uses CPython 3.12,
PyTorch 2.15.0+cu134, CUDA Toolkit 13.4.1, GCC 13 with C++20, `libdw-dev`,
`libelf-dev`, `setuptools>=77` and `wheel`. Use absolute paths for `ARTIFACTS`
and `WHEELS`. Do not inherit a `PYTHONPATH` pointing at a different DeepGEMM.

```sh
DG_BUILD_HEADERS="$ARTIFACTS/headers.tar.gz" python3 -IB -m pip wheel \
    --no-build-isolation --no-index --no-deps --no-cache-dir \
    --wheel-dir "$WHEELS" . ./ergo_deepgemm
"$SERVER_PYTHON" -IB -m pip install --no-index --no-deps --no-compile \
    "$WHEELS"/sgl_nvidia_mega-*.whl "$WHEELS"/sgl_deep_gemm-*.whl
"$SERVER_PYTHON" -IB test_ergo_install.py
```

`SERVER_PYTHON` must be an isolated interpreter with the serving dependencies,
without stale versions of either package. The check verifies the loaded
extension, package origins and all three native policy selectors without a GPU.
It does not validate numerical behavior.

SGLang calls `deep_gemm.mega.configure_ergo_moe(policy)` once per worker
before warmup. The selector returns the SHA256 of the shipped JIT header.
All participating ranks must select the same policy before capturing graphs.
The JIT source includes the selected header name in its cache key.

| Policy | Use | Header under `deep_gemm/include/deep_gemm/impls` |
| --- | --- | --- |
| `stock` (default) | Regular Ergo MegaMoE, including prefill | `sm100_fp8_fp4_mega_moe.cuh` |
| `tp8-tuned` | EP8 decode, small-M mask 19 through 96 rows per rank | `ergo_tp8_tuned.cuh` |
| `wide-exact-v2` | EP16 decode over two attention TP8 groups, mask 19 through 128 rows per rank | `ergo_wide_exact_v2.cuh` |

Wide EP scopes output broadcasts and readiness signals to each TP8 group.
The reference for a group is an EP8 worker with its own batch, not a stock
EP16 worker. All policies retain the same unordered FP32 atomic sum of
normalization partials. A repeat of that sum need not produce identical bits;
report deterministic intermediate comparisons separately from final outputs.
