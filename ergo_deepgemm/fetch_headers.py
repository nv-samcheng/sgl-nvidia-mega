"""Prepare the pinned DeepGEMM headers for an offline wheel build."""

import argparse
import gzip
import hashlib
import io
import subprocess
import tarfile
import tempfile
from pathlib import Path

SOURCES = (
    (
        "cutlass",
        "NVIDIA/cutlass",
        "2c85f497547eb441f0fe80bfb0fb2e6f9add1719",
        ("include/cute", "include/cutlass", "LICENSE.txt"),
    ),
    (
        "deep_jit",
        "deepseek-ai/DeepJIT",
        "3732a3b9a0a2e5126396908a362ba5abdf043b2f",
        ("include/deep_jit", "LICENSE"),
    ),
)


def fetch_headers(output: Path) -> None:
    data = io.BytesIO()
    with tarfile.open(fileobj=data, mode="w") as bundle:
        for name, repo, revision, paths in SOURCES:
            print(f"{repo} {revision}", flush=True)
            with tempfile.TemporaryDirectory() as tmp:
                git = ["git", "-C", tmp]
                subprocess.run([*git, "init", "-q", "--bare"], check=True)
                subprocess.run(
                    [*git, "fetch", "--depth=1", f"https://github.com/{repo}.git", revision],
                    check=True,
                )
                archive = subprocess.check_output(
                    [*git, "archive", "--format=tar", revision, *paths]
                )
            # Normalize ownership and timestamps so the uncompressed digest
            # depends only on the pinned header and license bytes.
            with tarfile.open(fileobj=io.BytesIO(archive)) as src:
                for member in src:
                    if member.isfile():
                        entry = tarfile.TarInfo(f"{name}/{member.name}")
                        entry.size = member.size
                        bundle.addfile(entry, src.extractfile(member))
    with output.open("xb") as stream:
        stream.write(gzip.compress(data.getvalue(), mtime=0))
    print(f"Uncompressed SHA256: {hashlib.sha256(data.getvalue()).hexdigest()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    fetch_headers(parser.parse_args().output)
