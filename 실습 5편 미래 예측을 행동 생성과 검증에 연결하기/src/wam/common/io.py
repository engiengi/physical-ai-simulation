
# Direct-file execution and editable installs share one project root.
from pathlib import Path as _WamPath
import sys as _wam_sys
_wam_root = next(p for p in _WamPath(__file__).resolve().parents if (p / "pyproject.toml").is_file() and (p / "configs").is_dir())
_wam_sys.path.insert(0, str(_wam_root / "src"))
import hashlib
import json
import platform
import subprocess
from importlib.metadata import version, PackageNotFoundError
from pathlib import Path

import numpy as np

ROOT = _wam_root


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def jsonable(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [jsonable(v) for v in value]
    return value


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(jsonable(value), ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def command_output(args, cwd=None):
    try:
        p = subprocess.run(args, cwd=cwd, capture_output=True, text=True, timeout=15)
        return {"returncode": p.returncode, "stdout": p.stdout.strip(), "stderr": p.stderr.strip()}
    except (OSError, subprocess.TimeoutExpired) as e:
        return {"error": str(e)}


def environment():
    packages = {}
    for name in ("numpy", "torch", "websockets", "msgpack", "opencv-python-headless", "scipy"):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = None
    gpu = command_output(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"])
    gpu["probe_status"] = "available" if gpu.get("returncode") == 0 else "unavailable_in_this_process"
    gpu["diagnostic_note"] = ("Read-only GPU query succeeded" if gpu.get("returncode") == 0 else
                              "Cannot infer driver failure: compare outside sandbox/container and check device permissions")
    return {"host": platform.node(), "platform": platform.platform(), "machine": platform.machine(),
            "python": platform.python_version(), "packages": packages,
            "gpu": gpu,
            "git": command_output(["git", "rev-parse", "HEAD"], ROOT),
            "server_gpu_peak_memory_mb": None}
