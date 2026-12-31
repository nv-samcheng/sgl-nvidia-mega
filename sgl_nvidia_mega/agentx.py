# SPDX-License-Identifier: Apache-2.0
"""One GLM-5.3-Flash kernel family per SGLang worker, fixed before imports.

ServerArgs checks the selected topology and PD role. The preset alone is
ambiguous for TP16 and for the TP4 decode workers in C61.
"""

from __future__ import annotations

import os
import sys

PROFILE_ENV = "SGLANG_GLM53_FLASH_PROFILE"
EXPLICIT = PROFILE_ENV in os.environ
PROFILE = os.environ.get(PROFILE_ENV, "c61")
_TP = {"c61": 0, "tp4-c1": 4, "tp8-c1": 8, "tp16-c1": 16}
if PROFILE not in _TP:
    raise ValueError(f"Invalid {PROFILE_ENV}={PROFILE!r}, expected one of {tuple(_TP)}")

# Zero retains the original PD-capable kernels for both prefill and decode.
C1_TP = _TP[PROFILE]
C1 = C1_TP != 0
TP4_C1 = C1_TP == 4
TP8_C1 = C1_TP == 8
TP16_C1 = C1_TP == 16
MULTI_NODE_C1 = TP8_C1 or TP16_C1
CUDA_FLAG = f"-DGLM53_C1_TP={C1_TP}"

_seen: set[str] = set()
if EXPLICIT and hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_seen.clear)


def check_profile() -> None:
    if os.environ.get(PROFILE_ENV) != (PROFILE if EXPLICIT else None):
        raise RuntimeError(
            f"Set {PROFILE_ENV} before importing Mega, then restart the worker"
        )


def log_dispatch_once(event: str, source: str, **details) -> None:
    """Record the first successful host dispatch, including during graph capture."""
    if not EXPLICIT or event in _seen:
        return
    _seen.add(event)
    # First graph capture can happen after profiling starts. Keep timed
    # diagnostics to initialization and use the existing replay counters.
    if "SGLANG_SIMULATE_ACC_LEN" in os.environ and event not in (
        "plugin_registered",
        "target_build",
        "draft_build",
    ):
        return
    extra = " ".join(f"{key}={value}" for key, value in details.items())
    print(
        f"[agentx-mega] event={event} profile={PROFILE} pid={os.getpid()} "
        f"file={source} {extra}",
        file=sys.stderr,
        flush=True,
    )
