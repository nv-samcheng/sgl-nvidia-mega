# SPDX-License-Identifier: Apache-2.0
"""CPU checks for independent GLM-5.3-Flash worker processes."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SELECTOR = "SGLANG_GLM53_FLASH_PROFILE"


def worker(profile, code):
    env = {k: v for k, v in os.environ.items() if not k.startswith("SGLANG_")}
    if profile is not None:
        env[SELECTOR] = profile
    return subprocess.run(
        [sys.executable, "-c", code],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
    )


@pytest.mark.parametrize("profile", ["", "tp16", "TP8-C1", "gb300-tp8-c1", "c61 "])
def test_malformed_selector(profile):
    proc = worker(profile, "from sgl_nvidia_mega import agentx")
    assert proc.returncode and SELECTOR in proc.stderr


def test_dispatch_and_cache_isolation():
    entries = []
    for name, tp in [
        (None, 0),
        ("c61", 0),
        ("tp4-c1", 4),
        ("tp8-c1", 8),
        ("tp16-c1", 16),
    ]:
        proc = worker(
            name,
            """
import json, os, runpy, sys, types
from sgl_nvidia_mega import agentx
from sgl_nvidia_mega.common import cute_cache
from sgl_nvidia_mega.spec_step import h94_envkey

# Host-only import of the planners. No CUDA operation is needed.
sys.modules["torch"] = types.ModuleType("torch")
from sgl_nvidia_mega.common import jit
from sgl_nvidia_mega.glm5_next.sm103 import gemm_plan

os.environ["SGLANG_NVIDIA_MEGA_LM_HEAD_TGV_VERIFY"] = "1"
plan = runpy.run_path(gemm_plan.__file__)
flags = [agentx.TP4_C1, agentx.TP8_C1, agentx.TP16_C1]
assert sum(flags) == int(agentx.C1)
assert agentx.MULTI_NODE_C1 == (agentx.TP8_C1 or agentx.TP16_C1)
tag = h94_envkey.apply()
assert tag == h94_envkey.apply()
agentx.log_dispatch_once("test", "unit")
agentx.log_dispatch_once("test", "unit")
print(json.dumps([
    agentx.PROFILE, agentx.CUDA_FLAG,
    [plan["tgv_tactic"](m, 38720, 4096) for m in (6, 18, 24, 30)],
    tag, os.environ["SGLANG_JIT_CACHE_DIR"], str(jit.cache_dir()),
    cute_cache.digest(cute_cache._switches())
]))
os.environ[agentx.PROFILE_ENV] = "tp4-c1" if not agentx.C1 else "c61"
try:
    agentx.check_profile()
except RuntimeError:
    pass
else:
    raise AssertionError("late profile change accepted")
""",
        )
        assert proc.returncode == 0, proc.stderr
        assert proc.stderr.count("[agentx-mega]") == int(name is not None)
        profile, flag, tactics, *keys = json.loads(proc.stdout)
        assert profile == (name or "c61")
        assert flag == f"-DGLM53_C1_TP={tp}"
        assert tactics == ([1] * 4 if tp else [1, 13, 26, 26])
        entries.append(keys)
    for keys in zip(*entries):
        assert len(set(keys)) == len(entries)
