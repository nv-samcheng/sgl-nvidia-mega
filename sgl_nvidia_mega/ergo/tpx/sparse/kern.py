"""Build and launch the sparse W2 kernels."""
import ctypes
import fcntl
import functools
import hashlib
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import torch

P, I32, I64, F32 = ctypes.c_void_p, ctypes.c_int, ctypes.c_longlong, ctypes.c_float
SRC = Path(__file__).resolve().parent / "csrc"
KC, NC, KS, ROWS = 4096, 1024, 96, 512
CAPK = 68 * KS
MAXS = 512


class Ctx(ctypes.Structure):
    _fields_ = [("xbox", P), ("xstride", I64), ("speer", P * 8)] + [(n, P) for n in ("qbox", "qmc", "omc", "stage")] + [
        (n, I32) for n in ("rank", "cap", "ocap", "pad")]

class FArgs(ctypes.Structure):
    _fields_ = [(n, P) for n in ("nsl", "lim", "hdr", "idx", "act", "cs", "nfb")]


class CArgs(ctypes.Structure):
    _fields_ = [(n, P) for n in ("y", "perm", "ids", "w", "gain", "sw")] + [("eps", F32), ("eeps", F32), ("m", I32), ("raw", I32)]


class WArgs(ctypes.Structure):
    _fields_ = [(n, P) for n in ("W", "S", "rs", "hdr", "nsl", "eid", "lim", "idx", "act", "cs", "y")]


def _build():
    flags = ["-O3", "-std=c++17", "-gencode=arch=compute_103a,code=sm_103a", "-shared", "-Xcompiler", "-fPIC"]
    h = hashlib.sha256(" ".join(flags).encode())
    for f in ("k1.cu", "k1.cuh", "front.cuh", "w2.cuh"):
        h.update((SRC / f).read_bytes())
    root = os.path.join(tempfile.gettempdir(), f"tpx-build-{os.getuid()}")
    d = os.path.join(root, "ergo_tpx_sparse")
    os.makedirs(d, exist_ok=True)
    lib = os.path.join(d, f"k1-{h.hexdigest()[:16]}.so")
    with open(lib + ".lock", "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        if not os.path.exists(lib):
            nvcc = shutil.which("nvcc") or os.path.join(os.environ.get("CUDA_HOME", "/usr/local/cuda"), "bin/nvcc")
            tmp = f"{lib}.{os.getpid()}.tmp"
            r = subprocess.run([nvcc, *flags, f"-I{SRC}", str(SRC / "k1.cu"), "-o", tmp], capture_output=True, text=True)
            if r.returncode:
                raise RuntimeError(f"sparse W2: building k1 failed: {r.stderr[-4000:]}")
            os.replace(tmp, lib)
    return ctypes.CDLL(lib)


def ck(rc):
    if rc:
        raise RuntimeError(f"sparse W2 launch failed: cuda error {rc}")


@functools.cache
def lib():
    L = _build()
    L.k1_front.argtypes = [P, P, I32, P]
    L.k1_w2.argtypes = L.k2_w2.argtypes = [P, I32, P]
    L.k1_ssend.argtypes = [P, P, I32, P]
    L.k1_comb.argtypes = L.k2_comb.argtypes = [P, P, I32, P]
    assert [L.k1_info(i) for i in range(6)] == [ctypes.sizeof(t) for t in (Ctx, FArgs, CArgs, WArgs)] + [CAPK, MAXS]
    ck(L.k1_init())
    return L


def stream():
    return torch._C._cuda_getCurrentRawStream(torch.cuda.current_device())


class Scratch:
    def __init__(self, nslots, dev):
        assert nslots <= MAXS
        z = lambda *s, dt=torch.int32: torch.zeros(*s, dtype=dt, device=dev)
        self.n = nslots
        self.h, self.i = z(MAXS, 4), z(nslots, CAPK, dt=torch.int16)
        self.a, self.c = z(nslots, CAPK * 8, dt=torch.uint8), z(nslots, 8, dt=torch.float32)
        self.ov = z(8)  # [1] running fallback count, [2] force fallback, [4:6] host mirror
        self.y = z(nslots * 8, NC, dt=torch.float32)

    def fargs(self, nsl, lim):
        return FArgs(nsl, lim, *[t.data_ptr() for t in (self.h, self.i, self.a, self.c, self.ov)])

    def wargs(self, wts, nsl, eid, lim):
        W, S, RS = wts
        return WArgs(W.data_ptr(), S.data_ptr(), RS.data_ptr(), self.h.data_ptr(), nsl, eid, lim,
                     *[t.data_ptr() for t in (self.i, self.a, self.c, self.y)])
