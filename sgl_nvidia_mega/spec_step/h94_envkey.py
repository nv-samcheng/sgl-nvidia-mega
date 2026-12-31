# SPDX-License-Identifier: Apache-2.0
"""H94: key SGLang's on-disk compile caches by the optimization switches in effect (default on;
``SGLANG_NVIDIA_MEGAKERNEL_SWITCH_KEYED_CACHE=0`` turns it off).

Why. Two servers started one after the other in the same container with different switch sets
(int-18i with SGLANG_OPT_NEXTN_DRAFT_HOP* and SGLANG_NVIDIA_MEGA_ARMHC_PARALLEL_TAIL on, then the same build with them
off) crash the second server with ``CUDA error: an illegal instruction`` in its serving warmup.
The order reproduces 2 of 2 (v2, v3e); the swapped order and private caches pass (v3c, v3d). A
bisect of the cache directories (v3wA/B/C) shows that wiping ``~/.cache/sglang`` alone prevents
it, while wiping FlashInfer/CuTe/TVM or .nv/deep_gemm/H89 caches does not. Some entry under that
root (SGLang JIT, CuTe AOT, inductor/triton, torch-compile or this package's NVRTC/extension
caches) is keyed without a switch that changes what it compiles.

What. Before anything resolves a cache path (plugin load, in every process; children inherit
the environment), point ``SGLANG_CACHE_DIR`` and ``SGLANG_JIT_CACHE_DIR`` at an ``env-<hash>``
subdirectory of where they would be, the hash taken over every ``SGLANG_OPT_*``,
``SGLANG_NVIDIA_MEGA*``, ``K31DRAFT_*`` and ``MUSE_VR_*`` variable. The same switch set finds its
own warm cache again; a different set starts cold. Speculative-acceptance simulation
(``SGLANG_SIMULATE_ACC_*``), this module's own switch and the H94 diagnostics are left out, so a
real/sim pair on one build stays warm. Nothing compiled or run changes, only where caches live.
"""

from __future__ import annotations

import hashlib
import os

ENV = "SGLANG_NVIDIA_MEGAKERNEL_SWITCH_KEYED_CACHE"
_APPLIED = "SGLANG_NVIDIA_MEGAKERNEL_SWITCH_KEYED_CACHE_TAG"  # starts with ENV, so _EXCLUDED_PREFIXES keeps it out of the hash
PREFIXES = ("SGLANG_OPT_", "SGLANG_NVIDIA_MEGA", "K31DRAFT_", "MUSE_VR_", "SGLANG_GLM53_FLASH_PROFILE")
_EXCLUDED_PREFIXES = (ENV, "SGLANG_OPT_STEP_GRAPH_FAULT_DIAG", "SGLANG_OPT_STEP_GRAPH_FAULT_CANARIES", "SGLANG_OPT_STEP_GRAPH_FAULT_CHECK",
                      "SGLANG_OPT_STEP_GRAPH_FAULT_PERIOD", "SGLANG_OPT_STEP_GRAPH_FAULT_RECAPTURE", "SGLANG_OPT_STEP_GRAPH_FAULT_SYNC",
                      "SGLANG_OPT_STEP_GRAPH_FAULT_MEMHIST", "SGLANG_OPT_STEP_GRAPH_FAULT_HIST", "SGLANG_OPT_STEP_GRAPH_FAULT_SNAP", "SGLANG_OPT_STEP_GRAPH_FAULT_SCAN")


def enabled() -> bool:
    return os.environ.get(ENV, "1").strip() not in ("", "0")


def switch_hash(environ=None) -> str:
    environ = os.environ if environ is None else environ
    items = sorted(
        (k, v)
        for k, v in environ.items()
        if k.startswith(PREFIXES) and not k.startswith(_EXCLUDED_PREFIXES)
    )
    return hashlib.sha256(repr(items).encode()).hexdigest()[:16]


def apply() -> str | None:
    """Idempotent: the first process (the launcher) keys the paths, its children inherit them."""
    from sgl_nvidia_mega import agentx

    agentx.check_profile()
    inherited = os.environ.get(_APPLIED)
    # A worker can inherit a launcher cache tag. Never accept a tag that was
    # minted for a different kernel family, even if the cache roots are shared.
    prefix = f"env-{agentx.PROFILE}-" if agentx.EXPLICIT else "env-"
    if inherited and inherited.startswith(prefix):
        return inherited
    tag = f"{prefix}{switch_hash()}"
    base = os.environ.get("SGLANG_CACHE_DIR") or os.path.expanduser("~/.cache/sglang")
    os.environ["SGLANG_CACHE_DIR"] = os.path.join(base, tag)
    jit = os.environ.get("SGLANG_JIT_CACHE_DIR") or os.path.expanduser("~/.cache/sglang/jit")
    os.environ["SGLANG_JIT_CACHE_DIR"] = os.path.join(jit, tag)
    os.environ[_APPLIED] = tag
    return tag
