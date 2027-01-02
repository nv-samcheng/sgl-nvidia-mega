import gzip
import hashlib
import io
import os
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext

ROOT = Path(__file__).resolve().parent
HEADERS_SHA256 = "66c7ff8fd74bd16002064bcbcae6f53c5df8430257393508dd38af8c058bfbc3"


class NativeBuild(build_ext):
    def get_ext_filename(self, name):
        return name.replace(".", "/") + ".so"

    def build_extension(self, ext):
        target = Path(self.get_ext_fullpath(ext.name)).resolve()
        target.parent.mkdir(parents=True, exist_ok=True)
        workspace = Path(self.build_temp).resolve()
        workspace.mkdir(parents=True, exist_ok=True)
        for folder in ("csrc", "deep_gemm"):
            shutil.copytree(ROOT / folder, workspace / folder, dirs_exist_ok=True)
        if not os.environ.get("DG_BUILD_HEADERS"):
            raise RuntimeError("Set DG_BUILD_HEADERS to the archive from fetch_headers.py")
        headers = gzip.decompress(Path(os.environ["DG_BUILD_HEADERS"]).read_bytes())
        if hashlib.sha256(headers).hexdigest() != HEADERS_SHA256:
            raise ValueError("CUTLASS/DeepJIT archive mismatch: rerun fetch_headers.py")
        with tarfile.open(fileobj=io.BytesIO(headers)) as archive:
            archive.extractall(workspace / "third-party", filter="data")
        for key in ("cutlass", "deep_jit"):
            dest = workspace / "third-party" / key
            shutil.copytree(dest / "include", target.parent / "include", dirs_exist_ok=True)
            for license_file in dest.glob("LICENSE*"):
                shutil.copyfile(license_file, target.parent / f"{key}-{license_file.name}")

        subprocess.check_call(
            [sys.executable, str(ROOT / "build_ext.py"), str(workspace), str(target)]
        )


setup(
    ext_modules=[Extension("deep_gemm._C", sources=[])],
    cmdclass={"build_ext": NativeBuild},
)
