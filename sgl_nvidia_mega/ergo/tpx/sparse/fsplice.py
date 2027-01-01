"""Compile a CUDA device function to PTX and turn its body into an inline-asm block."""
import hashlib, os, re, shutil, subprocess


def compile_ptx(src, outdir, defs=(), arch="sm_103a"):
    d = os.path.dirname(os.path.abspath(src))
    code = open(src, "rb").read() + b"".join(open(os.path.join(d, h), "rb").read() for h in ("fenc.cuh", "ffmt.cuh"))
    key = hashlib.sha256(code + repr((list(defs), arch)).encode()).hexdigest()[:16]
    out = os.path.join(outdir, f"fepi-{key}.ptx")
    if not os.path.exists(out):
        tmp = f"{out}.{os.getpid()}"
        nvcc = shutil.which("nvcc") or os.path.join(os.environ.get("CUDA_HOME", "/usr/local/cuda"), "bin/nvcc")
        r = subprocess.run([nvcc, "-ptx", "-rdc=true", "-O3", "-std=c++17", f"-arch={arch}", "-I" + d, src, "-o", tmp] + [f"-D{x}" for x in defs],
                           capture_output=True, text=True)
        if r.returncode:
            raise RuntimeError(r.stderr[-4000:])
        os.replace(tmp, out)
    return open(out).read()


def splice(ptx, fn, tag="fk"):
    """-> (asm text with $0.. operands, constraints)"""
    for bad in (".global", ".shared", ".const"):
        assert not re.search(r"^\s*(\.visible\s+|\.extern\s+)?" + re.escape(bad), ptx, re.M), f"module-scope {bad} in ptx"
    m = re.search(r"\.func\s+" + fn + r"\s*\((.*?)\)\s*\{", ptx, re.S)
    assert m, fn
    params = re.findall(r"\.param\s+\.(\w+)\s+(\w+)", m.group(1))
    i, depth = m.end(), 1
    j = i
    while depth:
        depth += {"{": 1, "}": -1}.get(ptx[j], 0); j += 1
    body = ptx[i:j - 1]
    assert "call" not in re.sub(r"//.*", "", body), "calls in body"
    assert ".local" not in body, "local memory in body"
    pidx = {n: (k, t) for k, (t, n) in enumerate(params)}
    cons = ",".join("l" if t.endswith("64") else "r" for t, _ in params)

    def ld(mm):
        ty, reg, name = mm.group(1), mm.group(2), mm.group(3)
        k, t = pidx[name]
        if t.endswith('64'): return f"mov.b64 {reg}, @{k}@;"
        if reg.startswith('%rd'): return f"cvt.u64.u32 {reg}, @{k}@;"
        return f"mov.b32 {reg}, @{k}@;"
    body = re.sub(r"ld\.param\.(\w+)\s+(%\w+),\s*\[(\w+)\];", ld, body)
    assert "ld.param" not in body, body[:500]
    body = re.sub(r"//[^\n]*", "", body)
    body = re.sub(r"\.pragma[^;]*;", "", body)
    body = re.sub(r"\.loc[^\n]*", "", body)
    body = body.replace("$", f"{tag}_")
    body = re.sub(r"\bret;", f"bra {tag}_END;", body)
    # rename local registers so they cannot shadow the caller's operand registers
    names = set(re.findall(r"\.reg\s+\.\w+\s+%(\w+?)(?:<\d+>)?;", body))
    assert names and len(names) == len(re.findall(r"\.reg", body)), names
    body = re.sub(r"%(" + "|".join(sorted(names, key=len, reverse=True)) + r")(?=\d|<)", lambda m: f"%{tag}{m.group(1)}", body)
    body = re.sub(r"@(\d+)@", r"$\1", body)
    return "{\n" + body + f"\n{tag}_END:\n}}\n", cons + ",~{memory}"
