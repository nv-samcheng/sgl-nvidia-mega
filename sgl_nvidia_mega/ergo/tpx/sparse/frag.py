"""Producer-encoded fragments for the sparse W2 chain.

The FC1 epilogue encodes each rank's 512 channels of an 8-token tile into a compact list of live
channels and multicasts it; the W2 kernel reads the eight fragments of a tile straight from the
mailbox. This replaces k1's front kernel. Weights, the FP32 output buffer and the combine kernels
are k1's.
"""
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

from . import fsplice

P, I32, I64, F32 = ctypes.c_void_p, ctypes.c_int, ctypes.c_longlong, ctypes.c_float
HERE = Path(__file__).resolve().parent
SRC = HERE / "fsrc"
ANCHOR = int(os.environ.get("SGLANG_OPT_ERGO_SPARSE_W2_FRAG_ANCHOR", "127"))
FW_GO = 16  # release the combine kernel early
# FCLR: where the previous call's mailbox buffer is re-armed.
# 0 idle warp of the FC1 kernel, 1 W2 epilogue warps, 2 W2 tail, 3 W2 resolver warps
CLR_FLAGS = {0: 0, 1: 2, 2: 4, 3: 8}


class EParams(ctypes.Structure):
    _fields_ = [("mc", P), ("sstride", I64), ("loc", P), ("nfb", P), ("frag", I32), ("anchor", I32)]


class PArgs(ctypes.Structure):
    _fields_ = [("d", P), ("s", P), ("dstride", I64), ("sstride", I64)] + [(n, P) for n in ("nsl", "lim", "ring")] + [("p", EParams)]


class WArgs(ctypes.Structure):
    _fields_ = [(n, P) for n in ("W", "S", "rs", "box")] + [("sstride", I64)] + [
        (n, P) for n in ("ring", "nsl", "eid", "lim", "y", "prof")] + [("cscale", F32), ("shift", I32), ("flags", I32), ("nsmax", I32)]


def ck(rc):
    if rc:
        raise RuntimeError(f"sparse W2 (frag) launch failed: cuda error {rc}")


def stream():
    return torch._C._cuda_getCurrentRawStream(torch.cuda.current_device())


def _outdir():
    d = os.path.join(tempfile.gettempdir(), f"tpx-build-{os.getuid()}", "ergo_tpx_frag")
    os.makedirs(d, exist_ok=True)
    return d


def _build(name, main, files, incs, defs):
    flags = ["-O3", "-std=c++17", "-gencode=arch=compute_103a,code=sm_103a", "-shared", "-Xcompiler", "-fPIC"]
    flags += [f"-D{k}={v}" for k, v in sorted(defs.items())]
    h = hashlib.sha256(" ".join(flags).encode() + main.encode())
    for f in files:
        h.update(Path(f).read_bytes())
    d = _outdir()
    lib = os.path.join(d, f"{name}-{h.hexdigest()[:16]}.so")
    with open(lib + ".lock", "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        if not os.path.exists(lib):
            nvcc = shutil.which("nvcc") or os.path.join(os.environ.get("CUDA_HOME", "/usr/local/cuda"), "bin/nvcc")
            cu, tmp = f"{lib}.{os.getpid()}.cu", f"{lib}.{os.getpid()}.tmp"
            Path(cu).write_text(main)
            r = subprocess.run([nvcc, *flags, *[f"-I{i}" for i in incs], cu, "-o", tmp], capture_output=True, text=True)
            if r.returncode:
                raise RuntimeError(f"sparse W2: building {name} failed: {r.stderr[-4000:]}")
            os.replace(tmp, lib)
    return ctypes.CDLL(lib)


def lib(**defs):
    return _lib(tuple(sorted(defs.items())))


@functools.cache
def _lib(defs):
    files = [SRC / f for f in ("fbase.cuh", "ffmt.cuh", "fenc.cuh", "fw2.cuh")]
    L = _build("fk", (SRC / "fk.cu").read_text(), files, [SRC], dict(defs))
    L.fk_enc.argtypes = [P, I32, I32, P]
    L.fk_w2.argtypes = [P, I32, P]
    L.fk_clear.argtypes = [P, I64, P, P, I32, P]
    assert [L.fk_info(i) for i in range(3)] == [ctypes.sizeof(t) for t in (EParams, PArgs, WArgs)]
    L.esmem, L.fcap, L.hdrb, L.maxs, L.tickoff, L.ringoff, L.nring = (L.fk_info(i) for i in range(3, 10))
    ck(L.fk_init())
    return L


def stage_bytes(L, nslots):
    return L.hdrb + nslots * 8 * L.fcap * 16


def params(L, mc, loc, sstride, frag, nfb, anchor=ANCHOR, n=0):
    """int64 tensor passed as `destinations` to the fragment FC1 kernel: EParams, ring state, one ticket per tile."""
    p = EParams(mc, sstride, loc, nfb.data_ptr(), frag, anchor)
    t = torch.zeros(max(n, (L.tickoff + 4 * L.maxs) // 8), dtype=torch.int64)
    t.view(torch.uint8)[:ctypes.sizeof(p)] = torch.frombuffer(bytearray(bytes(p)), dtype=torch.uint8)
    return t.to(nfb.device)


def install(rm, L, **defs):
    """Splice the encoder into the patched routed_moe module and compile both FC1 variants."""
    ptx = fsplice.compile_ptx(str(SRC / "fepi.cu"), _outdir(), [f"{k}={v}" for k, v in sorted(defs.items())])
    rm.FRAG_EPI = (*fsplice.splice(ptx, "fk_epi", "fke"), L.esmem, *fsplice.splice(ptx, "fk_clr", "fkc"))
    rm.compiled_frag()


class Frag:
    """Per-chain state. `ch` is the k1 Chain; construction is collective."""

    def __init__(self, ch, group):
        import torch.distributed._symmetric_memory as symm_mem

        rt = self.rt = ch.rt
        self.ch = ch
        self.L = lib()
        assert ch.nslots <= self.L.maxs
        install(rt.rm, self.L)
        self.ss = stage_bytes(self.L, ch.nslots)
        self.box = symm_mem.empty((self.L.nring * self.ss // 4,), dtype=torch.int32, device=rt.device)
        self.h = symm_mem.rendezvous(self.box, group)
        if not self.h.multicast_ptr:
            raise RuntimeError("sparse W2 (frag) needs NVLink multicast memory")
        self.box.fill_(-1)
        self.prm = params(self.L, int(self.h.multicast_ptr), self.box.data_ptr(), self.ss, rt.rank, ch.sc.ov, n=ch.nslots * 8 + 8)
        self.ring = self.prm.data_ptr() + self.L.ringoff

    def wargs(self, wts):
        ch = self.ch
        W, S, RS = wts
        return WArgs(W.data_ptr(), S.data_ptr(), RS.data_ptr(), self.box.data_ptr(), self.ss, self.ring, ch.nsl, ch.eid, ch.lim,
                     ch.sc.y.data_ptr(), None, 2.0 ** (ANCHOR - 127), 0, 0, ch.nslots)

    def experts(self, layer, q, sf, slot, counters, ctas, grid, clr, go):
        """Every call must be followed by a combine that synchronizes all ranks (see ffmt.cuh).
        Launched without PDL, so the combine kernel may read the routing metadata before its own wait."""
        self.rt.rm.routed_moe_frag(q, sf, *layer.fc1w, slot, layer.layer.job, counters, self.prm, self.rt.stage, self.ch.inter, ctas,
                                   1 if clr == 0 else 0)
        wa = layer.fwa
        wa.flags = (FW_GO if go else 0) | CLR_FLAGS[clr]
        wa.nsmax = self.rt.rm.max_ctas(q.shape[0], 8)
        ck(self.L.fk_w2(layer.fwref, grid, stream()))

