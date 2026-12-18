"""Launch the official runtime with its own CUDA wheel libraries, not host CUDA.

The pinned TE 2.12 wheel searches cuda_cudart rather than cuda_runtime when
no system toolkit exists. Providing the wheel root and loader paths avoids
that fallback without modifying upstream code or installing a host toolkit.
"""
from __future__ import annotations

import os
import platform
import sys
import sysconfig
from pathlib import Path


def runtime_environment(base: dict[str, str], purelib: str, machine: str) -> dict[str, str]:
    env = dict(base)
    if machine != "x86_64":
        return env
    root = Path(purelib) / "nvidia"
    runtime = root / "cuda_runtime"
    if not (runtime / "lib" / "libcudart.so.12").is_file():
        raise RuntimeError("Cosmos cu128 runtime is missing; rerun the Cosmos setup stage.")
    env["CUDA_HOME"] = str(root)
    env["LD_LIBRARY_PATH"] = ":".join(str(path) for path in sorted(root.glob("*/lib")))
    env["NVTE_CUDA_INCLUDE_DIR"] = str(runtime / "include")
    return env


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit("Usage: python environment/cosmos_entry.py <python arguments>")
    environment = runtime_environment(os.environ, sysconfig.get_path("purelib"), platform.machine())
    os.execve(sys.executable, [sys.executable, *sys.argv[1:]], environment)
