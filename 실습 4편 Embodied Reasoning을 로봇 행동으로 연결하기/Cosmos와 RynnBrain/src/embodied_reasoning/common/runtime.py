from __future__ import annotations

import importlib.metadata
import json
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from embodied_reasoning.common.io import read_json


def _command_output(command: list[str]) -> str | None:
    try:
        return subprocess.run(command, check=True, capture_output=True, text=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def git_revision(path: str | Path) -> str | None:
    return _command_output(["git", "-C", str(path), "rev-parse", "HEAD"])


def gpu_inventory() -> list[dict[str, str]]:
    output = _command_output(
        [
            "nvidia-smi",
            "--query-gpu=index,name,driver_version,memory.total,memory.used",
            "--format=csv,noheader,nounits",
        ]
    )
    if not output:
        return []
    keys = ["index", "name", "driver_version", "memory_total_mb", "memory_used_mb"]
    return [dict(zip(keys, (part.strip() for part in line.split(",")))) for line in output.splitlines()]


def peak_cuda_memory_mb() -> float | None:
    try:
        import torch

        if torch.cuda.is_available():
            return torch.cuda.max_memory_allocated() / (1024 * 1024)
    except ImportError:
        pass
    return None


def check_torch_cuda(*, require_bf16: bool = False) -> dict[str, Any]:
    """Check the active Python runtime, not just driver-level GPU visibility."""
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("PyTorch is not installed in the active environment") from exc
    if not torch.cuda.is_available():
        raise RuntimeError("PyTorch cannot use CUDA in the active environment")
    bf16 = torch.cuda.is_bf16_supported()
    if require_bf16 and not bf16:
        raise RuntimeError("BF16 is not supported by this PyTorch/GPU environment")
    # Allocate and calculate once: nvidia-smi alone can pass with incompatible wheels.
    dtype = torch.bfloat16 if require_bf16 else torch.float32
    sample = torch.ones((2, 2), device="cuda", dtype=dtype)
    (sample @ sample).sum().item()
    torch.cuda.synchronize()
    return {"cuda_runtime": torch.version.cuda, "bf16_supported": bf16,
            "device": torch.cuda.get_device_name(0), "allocation_and_matmul": "passed"}


def runtime_snapshot(project_root: str | Path) -> dict[str, Any]:
    packages: dict[str, str | None] = {}
    for name in ("torch", "transformers", "opencv-python-headless", "numpy", "PyYAML", "huggingface-hub"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    return {
        "captured_at_utc": datetime.now(timezone.utc).isoformat(),
        "python": sys.version,
        "executable": sys.executable,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "hostname": platform.node(),
        "cpu_count": os.cpu_count(),
        "gpu_inventory": gpu_inventory(),
        "packages": packages,
        "git_revision": git_revision(project_root),
        "ffmpeg": _command_output(["ffmpeg", "-version"]),
        "environment": {
            key: os.environ.get(key)
            for key in ("CUDA_VISIBLE_DEVICES", "HF_HOME", "TRANSFORMERS_CACHE", "PYTORCH_CUDA_ALLOC_CONF")
        },
    }


def write_jsonl_event(path: str | Path, event: str, **fields: Any) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    record = {"timestamp_utc": datetime.now(timezone.utc).isoformat(), "event": event, **fields}
    with destination.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record, ensure_ascii=False) + "\n")


def downloaded_revision(project_root: str | Path, name: str, fallback: str | None = None) -> str | None:
    manifest = Path(project_root) / "outputs" / "downloads" / "download_manifest.json"
    if not manifest.exists():
        return fallback
    for artifact in reversed(read_json(manifest).get("artifacts", [])):
        if artifact.get("name") == name and artifact.get("resolved_revision"):
            return str(artifact["resolved_revision"])
    return fallback


def huggingface_token_available() -> bool:
    if os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN"):
        return True
    try:
        from huggingface_hub import get_token

        if get_token():
            return True
    except (ImportError, OSError):
        pass
    candidates = (
        Path.home() / ".cache" / "huggingface" / "token",
        Path.home() / ".huggingface" / "token",
    )
    return any(path.is_file() and bool(path.read_text(encoding="utf-8").strip()) for path in candidates)


def require_huggingface_auth(model_id: str) -> None:
    if not huggingface_token_available():
        raise RuntimeError(
            f"Hugging Face authentication is required for gated model {model_id}. "
            "Request model access, run 'hf auth login', and retry."
        )
