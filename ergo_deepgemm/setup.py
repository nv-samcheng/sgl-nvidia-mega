from pathlib import Path
import shutil
import subprocess
import sys

from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext

ROOT = Path(__file__).resolve().parent
HEADERS = {
    "cutlass": (
        "NVIDIA/cutlass",
        "2c85f497547eb441f0fe80bfb0fb2e6f9add1719",
        ("cute", "cutlass"),
    ),
    "deep_jit": (
        "deepseek-ai/DeepJIT",
        "3732a3b9a0a2e5126396908a362ba5abdf043b2f",
        ("deep_jit",),
    ),
}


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
        for key, (repo, revision, names) in HEADERS.items():
            dest = workspace / "third-party" / key
            dest.mkdir(parents=True, exist_ok=True)

            def git(*args):
                return subprocess.check_output(
                    ["git", *args], cwd=dest, text=True
                ).strip()

            git("init", "-q")
            git("fetch", "--depth=1", f"https://github.com/{repo}.git", revision)
            git("checkout", "--detach", revision)
            if git("rev-parse", "HEAD") != revision or git("status", "--porcelain"):
                raise RuntimeError(f"Dirty or mismatched {key} checkout")
            for name in names:
                shutil.copytree(
                    dest / "include" / name,
                    target.parent / "include" / name,
                    dirs_exist_ok=True,
                )
            for license_file in dest.glob("LICENSE*"):
                if license_file.is_file():
                    shutil.copyfile(
                        license_file, target.parent / f"{key}-{license_file.name}"
                    )

        subprocess.check_call(
            [sys.executable, str(ROOT / "build_ext.py"), str(workspace), str(target)]
        )


setup(
    ext_modules=[Extension("deep_gemm._C", sources=[])],
    cmdclass={"build_ext": NativeBuild},
)
