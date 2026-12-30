"""H151: device code ranges of loaded CUDA kernels, for an L2 prefetch of a cold kernel's SASS (bit-exact by
construction: nothing is computed or written; only where the SM's instruction fetches are served from changes).

The code VA comes from the CUDA Sanitizer public API (sanitizerGetFunctionPcAndSize), which only knows modules
loaded after sanitizerSubscribe. So init() must run before the target module loads (CUDA lazy loading loads a
module at its first kernel launch). A small C shim (gcc, node-local /tmp, built per process) subscribes to the
resource domain and keeps a copy of every loaded cubin that contains PATTERN; ranges() parses the cubins' ELF
symbol tables and asks the sanitizer for each matching function's PC and size."""
from __future__ import annotations
import ctypes, hashlib, os, struct, subprocess, tempfile, threading
CS = os.environ.get("SGLANG_TOPK_CODE_PREFETCH_SANITIZER_DIR", "/usr/local/cuda/compute-sanitizer")
CUDA_INC = os.environ.get("SGLANG_TOPK_CODE_PREFETCH_CUDA_INC", "/usr/local/cuda/include")
SHIM = r'''
#include <cuda.h>
#include <sanitizer.h>
#include <string.h>
#include <stdlib.h>
#define MAXM 64
static CUmodule mods[MAXM]; static char* cubins[MAXM]; static size_t sizes[MAXM]; static int nm = 0, nseen = 0;
static char pat[256]; static size_t patn = 0;
static Sanitizer_SubscriberHandle sh;
static void SANITIZERAPI cb(void* ud, Sanitizer_CallbackDomain d, Sanitizer_CallbackId id, const void* data) {
  if (d != SANITIZER_CB_DOMAIN_RESOURCE || id != SANITIZER_CBID_RESOURCE_MODULE_LOADED) return;
  const Sanitizer_ResourceModuleData* m = (const Sanitizer_ResourceModuleData*)data;
  nseen++;
  if (nm >= MAXM || !m->pCubin || !m->cubinSize) return;
  if (patn && !memmem(m->pCubin, m->cubinSize, pat, patn)) return;
  char* c = (char*)malloc(m->cubinSize); if (!c) return;
  memcpy(c, m->pCubin, m->cubinSize); mods[nm] = m->module; sizes[nm] = m->cubinSize; cubins[nm] = c; nm++;
}
int h151_init(const char* p) {
  strncpy(pat, p, 255); patn = strlen(pat);
  if (sanitizerSubscribe(&sh, (Sanitizer_CallbackFunc)cb, 0) != SANITIZER_SUCCESS) return -1;
  if (sanitizerEnableDomain(1, sh, SANITIZER_CB_DOMAIN_RESOURCE) != SANITIZER_SUCCESS) return -2;
  return 0;
}
int h151_nmod(void) { return nm; }
int h151_nseen(void) { return nseen; }
const char* h151_cubin(int i, size_t* sz) { *sz = sizes[i]; return cubins[i]; }
int h151_pc(int i, const char* name, unsigned long long* pc, unsigned long long* size) {
  uint64_t p = 0, s = 0; int r = (int)sanitizerGetFunctionPcAndSize(mods[i], name, &p, &s);
  if (r != SANITIZER_SUCCESS || !p) {
    /* CUDA lazy loading: the module is loaded but this function is not until its first launch or a
       cuModuleGetFunction; load it (no launch, no state change) and ask again. */
    CUfunction f; int g = (int)cuModuleGetFunction(&f, mods[i], name);
    p = 0; s = 0; r = (int)sanitizerGetFunctionPcAndSize(mods[i], name, &p, &s);
    if (r == SANITIZER_SUCCESS && !p) r = 1000 + g;
  }
  *pc = p; *size = s; return r;
}
int h151_stop(void) {
  int r = (int)sanitizerUnsubscribe(sh);
  for (int i = 0; i < nm; i++) { free(cubins[i]); cubins[i] = 0; }
  nm = 0;
  return r;
}
'''
_lib = None
_stopped = False
_lock = threading.Lock()


def _build() -> ctypes.CDLL:
    h = hashlib.sha1((SHIM + CS).encode()).hexdigest()[:12]
    d = os.path.join(tempfile.gettempdir(), f"h151_{os.getuid()}")
    os.makedirs(d, exist_ok=True)
    so = os.path.join(d, f"h151_sanit_{h}.so")
    if not os.path.exists(so):
        src = os.path.join(d, f"h151_sanit_{h}.c")
        with open(src, "w") as f:
            f.write(SHIM)
        tmp = so + f".{os.getpid()}"
        subprocess.check_call(["gcc", "-O2", "-shared", "-fPIC", "-o", tmp, src, f"-I{CS}/include", f"-I{CUDA_INC}",
                               f"-L{CS}", "-lsanitizer-public", "-lcuda", f"-Wl,-rpath,{CS}"])
        os.replace(tmp, so)
    lib = ctypes.CDLL(so)
    lib.h151_init.argtypes = [ctypes.c_char_p]
    lib.h151_cubin.restype = ctypes.c_void_p
    lib.h151_cubin.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_size_t)]
    lib.h151_pc.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.POINTER(ctypes.c_ulonglong),
                            ctypes.POINTER(ctypes.c_ulonglong)]
    return lib


def init(pattern: str = "topk_small_batch_cluster_kernel") -> int:
    """Subscribe (once per process). Must precede the first launch of a kernel of the target module."""
    global _lib
    with _lock:
        if _lib is not None:
            return 0
        lib = _build()
        rc = lib.h151_init(pattern.encode())
        _lib = lib
        return rc


def _elf_funcs(buf: bytes):
    """(name) of every STT_FUNC symbol of a 64-bit little-endian ELF (cubin)."""
    if buf[:4] != b"\x7fELF":
        return []
    shoff, = struct.unpack_from("<Q", buf, 0x28)
    shentsize, shnum = struct.unpack_from("<HH", buf, 0x3A)
    secs = [struct.unpack_from("<IIQQQQIIQQ", buf, shoff + i * shentsize) for i in range(shnum)]
    out = []
    for s in secs:
        if s[1] != 2:  # SHT_SYMTAB
            continue
        strtab = secs[s[6]]
        off, size, ent = s[4], s[5], s[9] or 24
        for j in range(size // ent):
            nm, info, _o, _sh, _v, _sz = struct.unpack_from("<IBBHQQ", buf, off + j * ent)
            if info & 0xF != 2:  # STT_FUNC
                continue
            e = buf.index(b"\0", strtab[4] + nm)
            out.append(buf[strtab[4] + nm:e].decode(errors="replace"))
    return out


_cands: dict = {}
_last_err: list = []


def ranges(must: list[str], must_not: list[str] | None = None):
    """[(name, pc, size)] of loaded functions whose mangled name contains every string of ``must``.
    Each cubin's symbol table is parsed once (cheap retries while waiting for the module)."""
    if _lib is None or _stopped:
        return []
    res = []
    _last_err.clear()
    for i in range(_lib.h151_nmod()):
        names = _cands.get(i)
        if names is None:
            sz = ctypes.c_size_t(0)
            p = _lib.h151_cubin(i, ctypes.byref(sz))
            names = _cands[i] = _elf_funcs(ctypes.string_at(p, sz.value))
        for name in names:
            if all(m in name for m in must) and not any(m in name for m in (must_not or [])):
                pc, size = ctypes.c_ulonglong(0), ctypes.c_ulonglong(0)
                rc = _lib.h151_pc(i, name.encode(), ctypes.byref(pc), ctypes.byref(size))
                if rc == 0 and pc.value:
                    res.append((name, pc.value, size.value))
                else:
                    _last_err.append((name[:120], rc))
    return res


def candidates(sub: str):
    """Names (truncated) of copied-cubin functions containing ``sub``: diagnostics."""
    return [n[:160] for names in _cands.values() for n in names if sub in n]


def last_errors():
    return list(_last_err)


def stop() -> int:
    """Unsubscribe from the sanitizer and free the cubin copies: no sanitizer callback stays live afterwards."""
    global _stopped
    with _lock:
        if _lib is None or _stopped:
            return 0
        _stopped = True
        return _lib.h151_stop()


def stopped() -> bool:
    return _stopped


def stats():
    return (0, 0) if _lib is None else (_lib.h151_nseen(), _lib.h151_nmod())
