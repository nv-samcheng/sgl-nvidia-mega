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
PyTorch 2.15.0+cu134, FlashInfer 0.7.7, CUDA Toolkit 13.4.1, GCC 13 with C++20, `libdw-dev`,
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
It also records the digest of the installed Prims-TS JIT sources. On a GPU it
verifies the imported kernel module's digest against those files. This does not
validate numerical behavior.

The static Prims-TS implementation in `sgl_nvidia_mega/ergo/prims_ts` uses
FlashInfer 0.7.7 launch and validation helpers. The runtime passes a
`DecodePolicy` to select early programmatic dependent launch (PDL), the
one-split sliding-window path and an optional reducer. The policy is local to
the plan; it does not change the FlashInfer module.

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

## Identical-input MegaMoE diagnostic

Use four GB300 nodes with four ranks each in one NVLink domain. Activate the
verified serving environment on every node and point `MEGA` at the clean
checkout. Use the target checkpoint in `MODEL` and an empty shared `OUTPUT`
directory. On each node, set `NODE_RANK` to 0 through 3 and use the same
rendezvous address `HEAD` and `PORT`:

```sh
NCCL_CUMEM_ENABLE=1 NCCL_MNNVL_ENABLE=1 python3 -IB -m torch.distributed.run \
    --nnodes=4 --nproc-per-node=4 --node-rank="$NODE_RANK" \
    --master-addr="$HEAD" --master-port="$PORT" --no-python \
    python3 -IB "$MEGA/test/kernels/ergo_moe_bits.py" \
    --model "$MODEL" --output "$OUTPUT"
```

The default uses reproducible seeded BF16 rows. To sample saved inputs instead,
add `--captures DIR` with `x01.bf16`, `x08.bf16`, and `x40.bf16` (raw BF16,
8192 columns). The seed is per case plus global rank. The four arms reuse the
same local inputs. The test exercises 1-129 rows/rank at layer 8 and boundary
sizes at layers 1 and 40, graph replay, local and broadcast outputs, hot
experts, zeros and padded routes. It uses 150 SMs, capacity 3840 and small-M
mask 19 per the table (16 rows for stock). It checks token-major routing
through 64 rows and the fused top-8 gate through 8. Larger router inputs are
constructed in chunks, not a test of the server's large-batch routing.

`summary.json` reports raw word differences, not approximate equality. The
`tp8` comparison is against stock EP8 on both halves of the allocation;
`ep16` compares the full set of rank-local outputs and intermediates against
stock EP16. `subgroup` compares each EP16 attention group's batch to standalone
EP8. Each broadcast must reproduce every intended sender's actual output bits.
The wide kernel must not touch the other group's output slots.

The diagnostic checks FP8 activation codes, scales, route IDs and weights,
BF16 FC2 values and gained payloads. A unit-gain launch exposes pre-gain FC2;
the independent CUDA reference reconstructs the 64 FP32 tile partials and a
fixed-order combine from those values. These are **reconstructed**, not
instrumented reads of the tile registers. Masked payloads are zeroed for
comparison; `input-*.json` records the live route counts and input digests.
The reference must also reproduce each actual BF16 result bit for bit from
that launch's recorded FP32 atomic totals. A separate summation error bound
checks numerical sanity, not equality. Reversing the fixed sum is a negative
control and must change at least one stock result.

`observed.*` counts report unordered atomic totals, final-output differences
and control sensitivity, including same-kernel repeats. They are not bitwise
passes. The test does not substitute the fixed sum in production. It covers
routed experts, not attention, shared experts, full-model logits, scheduling
or a complete deployment. Keep `cases.jsonl`, `rank-*.json`, `input-*.json`
and `summary.json` with the build receipts.
