# SPDX-License-Identifier: Apache-2.0
"""Run the installed Ergo MegaMoE kernels on 16 GB300 ranks in one NVLink domain."""

import argparse
import ctypes
import hashlib
import json
import os
import socket
import subprocess
import tempfile
from collections import Counter
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

import deep_gemm as dg
import sglang
import torch
import torch.distributed as dist
from safetensors import safe_open
from sglang.kernels.ops.moe.dsv4 import mega_moe_pre_dispatch
from sglang.kernels.ops.moe.ergo_router_gemv import (
    router_gemv,
    router_gemv_token_bucket,
)
from sglang.kernels.ops.moe.moe_route_warp import moe_route_warp

import sgl_nvidia_mega
from sgl_nvidia_mega.ergo.gate_dispatch import gate_dispatch
from sgl_nvidia_mega.ergo.router_gemv import token_major_router

HIDDEN, INNER, EXPERTS, TOP, CAPACITY = 8192, 4096, 256, 8, 3840
MAX_ROWS = {"stock": 16, "tp8-tuned": 96, "wide-exact-v2": 128}
BOUNDARIES = (1, 4, 8, 16, 17, 32, 48, 64, 96, 97, 128, 129)
SENTINEL = 0x7FC1


class Oracle:
    def __init__(self, eps):
        self.eps = eps
        source = Path(__file__).with_name("ergo_moe_reference.cu")
        with tempfile.TemporaryDirectory() as tmp:
            lib = Path(tmp) / "oracle.so"
            subprocess.run(
                [
                    "nvcc",
                    "-O3",
                    "-std=c++17",
                    "-arch=sm_103a",
                    "--shared",
                    "-Xcompiler=-fPIC",
                    source,
                    "-o",
                    lib,
                ],
                check=True,
            )
            self.run = ctypes.CDLL(str(lib)).reference
        self.run.argtypes = [ctypes.c_void_p] * 8 + [ctypes.c_int, ctypes.c_float, ctypes.c_void_p]
        self.run.restype = ctypes.c_int

    def __call__(self, fc2, gain, ids, weights, totals):
        n = len(ids)
        payload = torch.empty_like(fc2)
        partials = torch.empty((n, TOP, 64), device="cuda", dtype=torch.float32)
        out = torch.empty((3, n, HIDDEN), device="cuda", dtype=torch.bfloat16)
        args = (fc2, gain, ids, weights, totals, payload, partials, out)
        if not all(t.is_contiguous() and t.is_cuda for t in args):
            raise ValueError("The oracle needs dense GPU tensors")
        if (
            fc2.shape != (n, TOP, HIDDEN)
            or ids.shape != (n, TOP)
            or weights.shape != ids.shape
            or totals.shape != ids.shape
        ):
            raise ValueError("Invalid FC2 payload or route metadata")
        rc = self.run(
            *(t.data_ptr() for t in args), n, self.eps, torch.cuda.current_stream().cuda_stream
        )
        if rc != 0:
            raise RuntimeError(f"Oracle CUDA error {rc}")
        return payload, partials, *out.unbind()


def load_layer(model, index, layer, ep8, ep16):
    def read(name, group=None):
        key = f"layers.{layer}.feed_forward.{name}"
        with safe_open(model / index[key], framework="pt") as f:
            if group is None:
                return f.get_tensor(key).cuda()
            count = EXPERTS // group.size()
            start = count * group.rank()
            return f.get_slice(key)[start : start + count].cuda()

    gain = read("expert_output_norm.scale").float().contiguous()
    if gain.shape != (EXPERTS, HIDDEN):
        raise ValueError(gain.shape)

    def weights(group):
        def pair(name, m, k):
            w = read(name, group).view(torch.int8)
            scales = read(name + "_scale", group)
            sf = dg.transform_sf_into_required_layout(
                (scales.int() << 23).view(torch.float32),
                mn=m,
                k=k,
                recipe=(1, 32),
                num_groups=EXPERTS // group.size(),
                disable_ue8m0_cast=False,
            )
            return w, sf

        return dg.transform_weights_for_mega_moe(
            pair("up_proj", INNER, HIDDEN),
            pair("down_proj", HIDDEN, INNER),
            activation="relu2",
            mma_type="fp8xfp4",
        )

    return SimpleNamespace(
        gain=gain,
        gate=read("gate_kernel").T.contiguous(),
        bias=read("router_bias").float(),
        weights={8: weights(ep8), 16: weights(ep16)},
    )


def inputs(layer, n, seed, captured, kind, factor, checks):
    rng = torch.Generator().manual_seed(seed)
    if captured is None:
        x = torch.randn(n, HIDDEN, generator=rng).bfloat16().cuda()
    else:
        x = captured[torch.randint(len(captured), (n,), generator=rng)].cuda()
    if kind == "zeros":
        x[::3].zero_()
        x[1::3, ::2] = -0.0
    logits = torch.cat(
        [
            router_gemv(
                t,
                layer.gate,
                max_tokens=router_gemv_token_bucket(len(t)),
                slices_per_cta=2,
                stage_weights=True,
            )
            for t in x.split(64)
        ]
    )
    if n <= 64:
        checks.compare("router.logits", logits, token_major_router(x, layer.gate))
    weights, ids = moe_route_warp(
        logits,
        layer.bias,
        TOP,
        scoring_func="sigmoid",
        renormalize=True,
        routed_scaling_factor=factor,
        apply_routed_scaling_factor_on_output=True,
    )
    if kind == "hot":
        ids[:] = torch.arange(TOP, device=x.device)
    elif kind == "padding":
        ids[::3, 1] = -1
        if dist.get_rank() >= 8:
            ids[n // 2 :] = -1
        weights[ids < 0] = 0
    if not ((ids >= -1) & (ids < EXPERTS)).all():
        raise RuntimeError("Invalid route IDs")
    return x, ids.int().contiguous(), weights.float().contiguous(), logits


def barrier():
    torch.cuda.synchronize()
    dist.barrier()


def words(t):
    return t.contiguous().view(
        {1: torch.uint8, 2: torch.int16, 4: torch.int32, 8: torch.int64}[t.element_size()]
    )


class Checks:
    def __init__(self):
        self.data = {}

    def compare(self, key, a, b):
        if a.shape != b.shape or a.dtype != b.dtype or key in self.data:
            raise ValueError((key, a.shape, b.shape, a.dtype, b.dtype))
        self.data[key] = (torch.count_nonzero(words(a) != words(b)), a.numel())

    def reduce(self):
        counts = torch.stack([v[0] for v in self.data.values()]).cpu()
        dist.all_reduce(counts)
        return {
            k: [int(count), self.data[k][1] * dist.get_world_size()]
            for k, count in zip(self.data, counts.tolist(), strict=True)
        }


class Kernel:
    def __init__(self, group, eps):
        self.group, self.eps = group, eps
        self.ep, self.rank = group.size(), group.rank()
        b = self.buf = dg.mega.SymmBuffer(
            group,
            EXPERTS,
            CAPACITY,
            TOP,
            HIDDEN,
            INNER,
            mma_type="fp8xfp4",
            activation="relu2",
            gather_output=True,
        )
        dg.destroy_localizer()
        if b.num_max_tokens_per_rank != CAPACITY:
            raise RuntimeError("Unexpected MegaMoE buffer alignment")
        # MegaMoEBuffer places BF16 combine slots immediately before input_x_scales,
        # and the FP32 totals at the end of the workspace just before input_token.
        base = b.buffer.data_ptr()
        end = b.x_scales.data_ptr() - base
        start = end - TOP * CAPACITY * HIDDEN * 2
        if start != b.l2_acts_sf.data_ptr() + b.l2_acts_sf.nbytes - base:
            raise RuntimeError("Unexpected FP8/FP4 combine layout")
        self.slots = b.buffer[start:end].view(torch.bfloat16).view(TOP, CAPACITY, HIDDEN)
        end = b.x.data_ptr() - base
        self.totals = (
            b.buffer[end - CAPACITY * TOP * 4 : end].view(torch.float32).view(CAPACITY, TOP)
        )

    def measure(self, name, policy, layer, batch, oracle, checks, graph=False, broadcast=True):
        x, ids, weights, logits = batch
        n = len(x)
        b = self.buf
        dg.mega.configure_ergo_moe(policy)
        os.environ["DG_MEGA_MOE_SMALL_M_MAX_TOKENS"] = str(MAX_ROWS[policy])
        pair = layer.weights[self.ep]
        gain = layer.gain.chunk(self.ep)[self.rank]
        y = b.gathered_y[: self.ep * n] if broadcast else torch.empty_like(x)
        mine = y[self.rank * n : (self.rank + 1) * n] if broadcast else y
        buffers = b.x, b.x_sf, b.topk_idx, b.topk_weights
        mask = ids < 0

        def launch(g):
            if policy != "stock" and n <= 8:
                gate_dispatch(x, logits, layer.bias, *buffers, n)
            else:
                mega_moe_pre_dispatch(x, ids, weights, *buffers, quant_group_size=32)
            dg.fp8_fp4_mega_moe(
                y,
                *pair,
                b,
                recipe=(1, 1, 32),
                activation="relu2",
                fast_math=True,
                post_expert_norm=True,
                post_expert_norm_weight=g,
                post_expert_norm_eps=self.eps,
                broadcast_y=broadcast,
            )

        def read_slots():
            slots = self.slots[:, :n].transpose(0, 1).contiguous()
            return slots.masked_fill(mask.unsqueeze(-1), 0)

        # A second invocation with unit gain exposes the otherwise unobservable
        # pre-gain BF16 values, without altering the installed kernel.
        barrier()
        launch(torch.ones_like(gain))
        barrier()
        fc2 = read_slots()
        replay = None
        if graph:
            replay = torch.cuda.CUDAGraph()
            with torch.cuda.graph(replay):
                launch(gain)

        def run(label):
            words(y).fill_(SENTINEL)
            barrier()
            if replay is None:
                launch(gain)
            else:
                replay.replay()
            barrier()
            actual = mine.clone()
            if not torch.isfinite(actual).all():
                raise RuntimeError(f"Non-finite {label} output")
            payload = read_slots()
            totals = self.totals[:n].clone()
            if broadcast:
                gathered = torch.empty_like(y)
                dist.all_gather_into_tensor(
                    gathered.view(torch.uint8), actual.view(torch.uint8), group=self.group
                )
                first = self.rank // 8 * 8 * n
                if policy == "wide-exact-v2":
                    other = y[8 * n - first : 16 * n - first]
                    checks.compare(
                        label + ".outside_group",
                        words(other),
                        torch.full_like(words(other), SENTINEL),
                    )
                    checks.compare(
                        label + ".broadcast",
                        y[first : first + 8 * n],
                        gathered[first : first + 8 * n],
                    )
                else:
                    checks.compare(label + ".broadcast", y, gathered)
            return actual, payload, totals

        actual, payload, totals = run(name)
        codes, scales, routes, route_weights = (t[:n].clone() for t in buffers)
        checks.compare(name + ".ids", routes, ids.long())
        checks.compare(name + ".weights", route_weights, weights)
        expected, partials, served, fixed, reverse = oracle(fc2, layer.gain, ids, weights, totals)
        checks.compare(name + ".gain", payload, expected)
        checks.compare(name + ".replay", actual, served)
        checks.compare("observed." + name + ".reverse", fixed, reverse)
        repeated, payload2, totals2 = run(name + ".repeat")
        checks.compare(name + ".repeat_payload", payload, payload2)
        checks.compare("observed." + name + ".aa_output", actual, repeated)
        checks.compare("observed." + name + ".aa_totals", totals, totals2)
        checks.compare(
            name + ".repeat_replay", repeated, oracle(fc2, layer.gain, ids, weights, totals2)[2]
        )

        # Separate numerical sanity check, not a bitwise acceptance tolerance:
        # any order of 64 nonnegative FP32 additions, including FTZ underflow.
        exact = partials.double().sum(dim=-1)
        bound = exact * (64 * 2**-24) + 64 * torch.finfo(torch.float32).tiny
        for observed in (totals, totals2):
            valid = ((observed - exact).abs() <= bound) | mask
            if not valid.all():
                raise RuntimeError(f"Invalid atomic totals in {name}")
        return dict(
            codes=codes.view(torch.uint8),
            scales=scales,
            fc2=fc2,
            payload=payload,
            partials=partials,
            fixed=fixed,
            totals=totals,
            output=actual,
        )


def compare(checks, key, reference, candidate):
    for field, value in reference.items():
        prefix = "observed." if field in {"totals", "output"} else ""
        checks.compare(prefix + key + "." + field, value, candidate[field])


def cases(layer):
    for n in range(1, 130) if layer == 8 else BOUNDARIES:
        yield n, "decode", n in BOUNDARIES, True
    for kind in ("zeros", "hot", "padding"):
        yield 32, kind, False, True
    for n in (8, 17, 128):
        yield n, "local", True, False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--captures", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=1212)
    args = parser.parse_args()
    os.environ.update(
        DG_MEGA_MOE_SIMT_PULL="1",
        DG_MEGA_MOE_SMALL_M="19",
        DG_USE_FP8_COMBINE="0",
        DG_MEGA_MOE_PHASE_TIMERS="0",
    )
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    torch.set_grad_enabled(False)
    dist.init_process_group("gloo", timeout=timedelta(minutes=5))
    rank = dist.get_rank()
    if dist.get_world_size() != 16 or torch.cuda.get_device_capability() != (10, 3):
        raise RuntimeError("Run with 16 GB300 ranks")
    if rank == 0:
        args.output.mkdir(parents=True, exist_ok=True)
        if any(args.output.iterdir()):
            raise ValueError(f"Use an empty evidence directory: {args.output}")
    dist.barrier()
    conf = json.loads((args.model / "config.json").read_text())
    dims = ("hidden_size", "moe_intermediate_size", "num_experts", "num_experts_per_tok")
    if tuple(conf[k] for k in dims) != (HIDDEN, INNER, EXPERTS, TOP):
        raise ValueError("Incompatible Ergo dimensions")
    index = json.loads((args.model / "model.safetensors.index.json").read_text())["weight_map"]
    eps = conf["rms_norm_eps"]
    oracle = Oracle(eps)
    dg.set_num_sms(150)
    ep16 = dist.new_group(list(range(16)), backend="nccl")
    groups = [dist.new_group(list(range(i, i + 8)), backend="nccl") for i in (0, 8)]
    ep8 = groups[rank // 8]
    short, wide = Kernel(ep8, eps), Kernel(ep16, eps)
    info = dict(
        rank=rank,
        host=socket.gethostname(),
        device=torch.cuda.get_device_name(),
        torch=torch.__version__,
        cuda=torch.version.cuda,
        deep_gemm=dg.__file__,
        native_sha256=hashlib.sha256(Path(dg.__file__).with_name("_C.so").read_bytes()).hexdigest(),
        sglang=sglang.__file__,
        mega=sgl_nvidia_mega.__file__,
        num_sms=dg.get_num_sms(),
        policies={p: dg.mega.configure_ergo_moe(p) for p in MAX_ROWS},
    )
    (args.output / f"rank-{rank}.json").write_text(json.dumps(info, indent=2))
    diffs, sizes = Counter(), Counter()
    digest = hashlib.sha256()
    live_routes = 0
    for number in (1, 8, 40):
        layer = load_layer(args.model, index, number, ep8, ep16)
        captured = None
        if args.captures:
            path = args.captures / f"x{number:02d}.bf16"
            captured = torch.from_file(
                str(path), size=path.stat().st_size // 2, dtype=torch.bfloat16
            ).view(-1, HIDDEN)
        for i, (n, kind, graph, broadcast) in enumerate(cases(number)):
            seed = args.seed + number * 100000 + 16 * i
            checks = Checks()
            batch = inputs(
                layer, n, seed + rank, captured, kind, conf["moe_routed_scaling_factor"], checks
            )
            for t in batch:
                digest.update(t.view(torch.uint8).cpu().numpy())
            live_routes += int((batch[1] >= 0).sum())
            params = layer, batch, oracle, checks, graph, broadcast
            a = short.measure("stock8", "stock", *params)
            b = short.measure("tuned8", "tp8-tuned", *params)
            c = wide.measure("stock16", "stock", *params)
            d = wide.measure("wide16", "wide-exact-v2", *params)
            compare(checks, "tp8", a, b)
            compare(checks, "ep16", c, d)
            compare(checks, "subgroup", a, d)
            results = checks.reduce()
            for k, (different, count) in results.items():
                diffs[k] += different
                sizes[k] += count
            if rank == 0:
                row = dict(
                    layer=number,
                    rows=n,
                    kind=kind,
                    graph=graph,
                    broadcast=broadcast,
                    seed_base=seed,
                    captured=captured is not None,
                    results=results,
                )
                with (args.output / "cases.jsonl").open("a") as stream:
                    print(json.dumps(row), file=stream)
                if n in BOUNDARIES:
                    print(f"layer={number} rows={n} {kind} graph={graph}", flush=True)
    (args.output / f"input-{rank}.json").write_text(
        json.dumps({"sha256": digest.hexdigest(), "live_routes": live_routes})
    )
    failures = {k: n for k, n in diffs.items() if n and not k.startswith("observed.")}
    if not diffs["observed.stock8.reverse"]:
        failures["insensitive_reverse_control"] = 1
    summary = dict(
        differences=diffs, words=sizes, failures=failures, max_rows=MAX_ROWS, epsilon=eps
    )
    if rank == 0:
        (args.output / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True))
    barrier()
    for kernel in (short, wide):
        kernel.buf.destroy()
    dist.destroy_process_group()
    if failures:
        raise RuntimeError(f"Deterministic word mismatches: {failures}")


if __name__ == "__main__":
    main()
