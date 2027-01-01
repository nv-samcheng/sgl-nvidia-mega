# Amazon Ergo FP4 on GB300 NVL72

The [Ergo kernels](sgl_nvidia_mega/ergo) implement the small-batch attention
chain, routed experts and gate dispatch. The wheel includes complete
[DeepGEMM JIT headers](sgl_nvidia_mega/ergo/deepgemm) under the DeepGEMM
MIT license. Each file implements the same SM100 MegaMoE include path.

| Variant | Use |
| --- | --- |
| `wide-ep-group` | C190 decode, TP16/EP16 with two attention groups |
| `grid-combine-local` | C196 decode, TP8/EP8 |
| `split-hints-e320`, `grid-combine-e256` | Additional catalog experiments |

Use the image's base DeepGEMM for all other roles of the six selected points.
The InferenceX builder verifies the wheel, the image ABI header and the selected
source digest before assembling a new private package for the worker.

See the [six AgentX recipes and build commands](https://github.com/nv-samcheng/InferenceX/tree/agentx/ergo-fp4-runtime-review-0101/inferencex-e2e/benchmarks/multi_node/srt-slurm-recipes/ergo/sglang/gb300-fp4/agentx/runtime) for source pins,
GPU accounting, native validation and replay.
