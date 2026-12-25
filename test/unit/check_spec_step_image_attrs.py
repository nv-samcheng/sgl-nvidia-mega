# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Static check (stdlib only, no torch, no GPU) of the SGLang names the speculative
step graph (``SGLANG_NVIDIA_MEGAKERNEL_SPEC_STEP_GRAPH=1``) reads at run time, against
an SGLang source tree (e.g. the GLM-5.3-Flash image's sglang 5c6826e).

    python3 test/unit/check_spec_step_image_attrs.py /path/to/sglang/python/sglang

For each class it collects what the source defines: class-body fields, methods and
properties, ``self.<name> = ...`` assignments (also in base classes named here), and
checks every (class, attribute) pair below. Functions are checked by parameter name.
Exit status 1 lists every missing name.
"""

from __future__ import annotations

import ast
import sys
from pathlib import Path

# (file, class, attributes the step graph reads on its instances)
CLASS_READS = [
    ("srt/sampling/sampling_batch_info.py", "SamplingBatchInfo", (
        "facts", "custom_logit_processors", "penalties", "logit_bias", "watermark",
        "sampling_mask_batch_indices", "grammars", "vocab_size", "temperatures",
        "top_ps", "top_ks", "min_ps", "sampling_seeds",
    )),
    ("srt/sampling/sampling_batch_info.py", "SamplingFacts", (
        "all_greedy", "need_top_k", "need_top_p", "need_min_p",
        "custom_logit_processor", "sanitize",
    )),
    ("srt/managers/schedule_batch.py", "ScheduleBatch", (
        "forward_mode", "seq_lens", "spec_info", "return_logprob",
        "return_hidden_states", "has_grammar", "reqs", "seq_lens_cpu", "seq_lens_sum",
        "hisparse_coordinator", "mamba_track_indices", "multimodal_inputs",
        "sampling_info", "is_extend_in_batch", "req_pool_indices", "orig_seq_lens",
        "input_ids", "out_cache_loc",
    )),
    ("srt/speculative/eagle_info.py", "EagleDraftInput", (
        "capture_hidden_mode", "future_dsa_topk_indices_available",
        "cuda_graph_compatible", "kv_indptr", "kv_indices", "window_kv_indptr",
        "window_kv_indices", "is_verify_input",
    )),
    ("srt/managers/utils.py", "GenerationBatchResult", (
        "next_token_ids", "accept_lens", "copy_done", "next_draft_input",
        "logits_output", "new_seq_lens", "extra_keep_alive_refs",
    )),
    ("srt/speculative/eagle_worker_v2.py", "EAGLEWorkerV2", (
        "draft_worker", "target_worker", "device", "speculative_num_steps",
        "plan_stream", "forward_batch_generation", "activate_step_by_batch",
        "init_cuda_graphs", "_hosts_draft", "server_args", "_simulated_acc_len_rng",
    )),
    ("srt/speculative/eagle_worker_v2.py", "EagleDraftWorker", (
        "draft_runner", "cuda_graph_runner", "cuda_graph_runner_for_draft_extend",
        "draft_attn_backend", "draft_extend_attn_backend",
    )),
    ("srt/model_executor/model_runner.py", "ModelRunner", (
        "shared_read_done_event", "forward_pass_id", "attn_backend",
        "decode_cuda_graph_runner", "device_timer", "canary_manager",
        "msprobe_debugger",
    )),
    ("srt/managers/tp_worker.py", "TpModelWorker", (
        "model_runner", "sampling_barrier", "random_seed",
    )),
    ("srt/model_executor/runner_backend/full_cuda_graph_backend.py",
     "FullCudaGraphBackend", ("_graphs", "_outputs", "capture_one", "replay", "cleanup")),
    ("srt/model_executor/runner_backend_utils/breakable_cuda_graph/breakable_cuda_graph.py",
     "BreakableCUDAGraph", ("_segments", "_break_fns", "replay")),
    ("srt/managers/scheduler_components/internal_state.py",
     "SchedulerInternalStateController", ("scheduler", "_add_speculative")),
    ("srt/managers/async_d2h_copy_worker.py", "HostCopyDone", ("query", "synchronize")),
    ("srt/sampling/host_verify_tree.py", "HostVerifyTree", ("from_device",)),
    ("srt/constrained/base_grammar_backend.py", "BaseGrammarObject",
     ("allocate_vocab_mask",)),
]

# (file, function or Class.method, parameter names the step graph passes or overrides)
FUNCTION_PARAMS = [
    ("srt/speculative/spec_utils.py", "generate_simulated_accept_index", (
        "accept_index", "predict", "num_correct_drafts", "candidates",
        "target_predict", "bs", "spec_steps", "simulate_acc_len",
        "simulate_acc_method", "simulate_acc_token_mode", "generator",
    )),
    ("srt/speculative/spec_utils.py", "sample_simulated_acc_len", (
        "simulate_acc_len", "simulate_acc_method", "max_len", "generator",
    )),
    ("srt/speculative/spec_utils.py", "prepare_mamba_track_for_verify", ("batch",)),
    ("srt/speculative/spec_utils.py", "simulated_acc_len_generator", ()),
    ("srt/speculative/eagle_worker_v2.py", "EAGLEWorkerV2.forward_batch_generation",
     ("batch", "on_publish", "pp_proxy_tensors")),
    ("srt/model_executor/runner_backend/full_cuda_graph_backend.py",
     "FullCudaGraphBackend.capture_one", ("shape_key",)),
    ("srt/model_executor/runner_backend/full_cuda_graph_backend.py",
     "FullCudaGraphBackend.replay", ("shape_key",)),
    ("srt/model_executor/runner_backend_utils/breakable_cuda_graph/breakable_cuda_graph.py",
     "BreakableCUDAGraphCapture.__init__",
     ("cuda_graph", "pool", "stream", "capture_error_mode")),
    ("srt/model_executor/runner_backend_utils/breakable_cuda_graph/breakable_cuda_graph.py",
     "eager_on_graph", ("fn", "output_factory")),
    ("srt/distributed/parallel_state.py", "graph_capture", ("stream",)),
    ("srt/sampling/host_verify_tree.py", "HostVerifyTree.from_device",
     ("cls", "retrieve_next_token", "retrieve_next_sibling", "draft_tokens")),
    ("srt/sampling/host_verify_tree.py", "HostVerifyTree.__init__",
     ("host", "done_event")),
    ("srt/sampling/grammar_mask.py", "build_verify_grammar_mask",
     ("grammars", "tree", "vocab_size", "device")),
    ("srt/sampling/grammar_mask.py", "_generate_token_bitmask", (
        "grammars", "retrieve_next_token_cpu", "retrieve_next_sibling_cpu",
        "draft_tokens_cpu", "vocab_size",
    )),
    ("srt/managers/scheduler_components/internal_state.py",
     "SchedulerInternalStateController._add_speculative", ("state",)),
]

# Names that must NOT be read (renamed in the image's tree), and where they used to live.
GONE = [
    ("srt/sampling/sampling_batch_info.py", "SamplingBatchInfo", (
        "has_custom_logit_processor", "is_all_greedy", "need_top_k_sampling",
        "need_top_p_sampling", "need_min_p_sampling", "grammar_mask",
    )),
]


def _class_names(tree: ast.Module, cls_name: str, root: Path, seen=None) -> set:
    seen = seen if seen is not None else set()
    names = set()
    for node in ast.walk(tree):
        if not (isinstance(node, ast.ClassDef) and node.name == cls_name):
            continue
        for item in node.body:
            if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                names.add(item.name)
            elif isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name):
                names.add(item.target.id)
            elif isinstance(item, ast.Assign):
                names.update(t.id for t in item.targets if isinstance(t, ast.Name))
        for sub in ast.walk(node):
            targets = []
            if isinstance(sub, ast.Assign):
                targets = sub.targets
            elif isinstance(sub, (ast.AnnAssign, ast.AugAssign)):
                targets = [sub.target]
            for t in targets:
                for el in ast.walk(t):
                    if (
                        isinstance(el, ast.Attribute)
                        and isinstance(el.value, ast.Name)
                        and el.value.id == "self"
                    ):
                        names.add(el.attr)
        # Base classes defined anywhere in the tree (first match by name).
        for base in node.bases:
            base_name = base.id if isinstance(base, ast.Name) else getattr(base, "attr", None)
            if base_name and base_name not in seen:
                seen.add(base_name)
                for path in _index(root).get(base_name, ()):
                    names |= _class_names(_parse(path), base_name, root, seen)
    return names


_PARSED = {}
_INDEX = {}


def _parse(path: Path) -> ast.Module:
    if path not in _PARSED:
        _PARSED[path] = ast.parse(path.read_text())
    return _PARSED[path]


def _index(root: Path) -> dict:
    if not _INDEX:
        for path in root.rglob("*.py"):
            try:
                text = path.read_text()
            except (OSError, UnicodeDecodeError):
                continue
            for line in text.splitlines():
                if line.startswith("class "):
                    name = line[6:].split("(")[0].split(":")[0].strip()
                    _INDEX.setdefault(name, []).append(path)
    return _INDEX


def _function(tree: ast.Module, qualname: str):
    parts = qualname.split(".")
    scope = tree.body
    node = None
    for part in parts:
        node = next(
            (
                n
                for n in scope
                if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
                and n.name == part
            ),
            None,
        )
        if node is None:
            return None
        scope = node.body
    return node


def main(root: Path) -> int:
    missing = []
    for rel, cls, attrs in CLASS_READS:
        names = _class_names(_parse(root / rel), cls, root)
        if not names:
            missing.append(f"{rel}: class {cls} not found")
            continue
        missing += [f"{rel}: {cls}.{a}" for a in attrs if a not in names]
    for rel, cls, attrs in GONE:
        names = _class_names(_parse(root / rel), cls, root)
        present = [a for a in attrs if a in names]
        if present:
            print(f"note: {cls} defines {present} again; the runner reads the facts")
    for rel, qualname, params in FUNCTION_PARAMS:
        fn = _function(_parse(root / rel), qualname)
        if fn is None:
            missing.append(f"{rel}: function {qualname} not found")
            continue
        args = fn.args
        have = {a.arg for a in args.posonlyargs + args.args + args.kwonlyargs}
        missing += [f"{rel}: {qualname}({p})" for p in params if p not in have]
    for line in missing:
        print("MISSING", line)
    print(f"{len(missing)} missing" if missing else "all spec-step reads present")
    return 1 if missing else 0


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1]).resolve()))
