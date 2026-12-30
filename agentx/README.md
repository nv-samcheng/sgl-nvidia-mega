# GLM-5.3-Flash on GB300

Use `agentx/glm53-flash-unified-20261230` in both this fork and [the SGLang fork](https://github.com/nv-samcheng/sglang/tree/agentx/glm53-flash-unified-20261230/agentx). The default package contains the C61 implementation. The source deltas here preserve the TP4, TP8 and TP16 concurrency-one kernels.

Run these commands from the directory containing both checkouts. Choose `c61`, `tp4-c1`, `tp8-c1` or `tp16-c1` before building the pair.

```bash
python3 sglang/agentx/prepare.py --mega sgl-nvidia-mega --verify
python3 sglang/agentx/prepare.py --mega sgl-nvidia-mega tp8-c1 --output ./ready/tp8-c1
```

Use both exported source trees from the same directory with the matching launch settings. The helper verifies the complete source tree at each step. Keep build caches separate across profiles.
