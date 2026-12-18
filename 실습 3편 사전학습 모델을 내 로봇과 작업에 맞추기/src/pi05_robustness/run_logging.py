from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import platform
import shlex
import subprocess
import sys
import traceback
import uuid
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, TextIO

from pi05_robustness.config import ROOT


def _jsonable(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_jsonable(item) for item in value]
    if hasattr(value, "tolist"):
        return value.tolist()
    if hasattr(value, "__dict__"):
        return _jsonable(vars(value))
    return repr(value)


def _git_revision(path: Path) -> str | None:
    try:
        return subprocess.run(
            ["git", "-C", str(path), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _gpu_inventory() -> list[dict[str, str]]:
    try:
        output = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=index,name,driver_version,memory.total",
                "--format=csv,noheader,nounits",
            ],
            check=True,
            capture_output=True,
            text=True,
        ).stdout
    except (OSError, subprocess.CalledProcessError):
        return []
    fields = ("index", "name", "driver_version", "memory_total_mb")
    inventory = []
    for line in output.splitlines():
        values = [item.strip() for item in line.split(",")]
        if len(values) == len(fields):
            inventory.append(dict(zip(fields, values)))
    return inventory


class _Tee:
    def __init__(self, original: TextIO, log_file: TextIO):
        self.original = original
        self.log_file = log_file

    def write(self, text: str) -> int:
        self.original.write(text)
        # Python logging handlers retain the stream that existed when they
        # were first configured. Across sequential nested experiment loggers
        # that stream may refer to an already completed run.
        if not self.log_file.closed:
            self.log_file.write(text)
            self.log_file.flush()
        return len(text)

    def flush(self) -> None:
        self.original.flush()
        if not self.log_file.closed:
            self.log_file.flush()

    def isatty(self) -> bool:
        return self.original.isatty()

    def fileno(self) -> int:
        return self.original.fileno()


class RunLogger:
    """Per-run console capture plus machine-readable JSONL experiment events."""

    def __init__(
        self,
        stage: str,
        *,
        config_paths: list[str | Path] | None = None,
        context: dict[str, Any] | None = None,
        root: str | Path | None = None,
    ):
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
        self.run_id = f"{timestamp}_{os.getpid()}_{uuid.uuid4().hex[:8]}"
        self.stage = stage
        logs_root = Path(root) if root is not None else ROOT / "outputs/logs"
        self.run_dir = logs_root / stage / self.run_id
        self.run_dir.mkdir(parents=True, exist_ok=False)
        self.events_path = self.run_dir / "events.jsonl"
        self.console_path = self.run_dir / "console.log"
        self.metadata_path = self.run_dir / "metadata.json"
        self._events = self.events_path.open("a", encoding="utf-8")
        self._console = self.console_path.open("a", encoding="utf-8")
        self._stdout = None
        self._stderr = None
        self._config_paths = [Path(path).resolve() for path in config_paths or []]
        self.context = context or {}
        self._start_monotonic = time.monotonic()
        self._write_metadata()
        latest = self.run_dir.parent / "latest.txt"
        latest.write_text(str(self.run_dir), encoding="utf-8")

    def _write_metadata(self) -> None:
        packages = {}
        for package in ("torch", "lerobot", "mujoco", "robosuite", "numpy", "pandas"):
            try:
                packages[package] = importlib.metadata.version(package)
            except importlib.metadata.PackageNotFoundError:
                packages[package] = None
        configs = []
        snapshot_dir = self.run_dir / "configs"
        snapshot_dir.mkdir()
        for path in self._config_paths:
            if not path.exists():
                configs.append({"path": str(path), "exists": False})
                continue
            content = path.read_bytes()
            destination = snapshot_dir / path.name
            destination.write_bytes(content)
            configs.append(
                {
                    "path": str(path),
                    "snapshot": str(destination),
                    "sha256": hashlib.sha256(content).hexdigest(),
                }
            )
        metadata = {
            "schema_version": 1,
            "run_id": self.run_id,
            "stage": self.stage,
            "started_at_utc": datetime.now(timezone.utc).isoformat(),
            "command": shlex.join(sys.argv),
            "argv": sys.argv,
            "cwd": str(Path.cwd()),
            "python": sys.version,
            "platform": platform.platform(),
            "machine": platform.machine(),
            "hostname": platform.node(),
            "cpu_count": os.cpu_count(),
            "gpu_inventory": _gpu_inventory(),
            "pid": os.getpid(),
            "environment": {
                key: os.environ.get(key)
                for key in (
                    "CUDA_VISIBLE_DEVICES",
                    "MUJOCO_GL",
                    "DISPLAY",
                    "WAYLAND_DISPLAY",
                    "HF_HOME",
                    "HF_LEROBOT_HOME",
                )
            },
            "packages": packages,
            "git": {
                "workspace": _git_revision(ROOT),
                "lerobot": _git_revision(ROOT / "external/lerobot"),
                "libero_plus": _git_revision(ROOT / "external/LIBERO-plus"),
            },
            "configs": configs,
            "context": _jsonable(self.context),
        }
        self.metadata_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")

    def event(self, event: str, **fields: Any) -> None:
        record = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "run_id": self.run_id,
            "stage": self.stage,
            "event": event,
            **_jsonable(fields),
        }
        self._events.write(json.dumps(record, ensure_ascii=False) + "\n")
        self._events.flush()

    def artifact(self, path: str | Path, *, kind: str, **fields: Any) -> None:
        path = Path(path)
        self.event(
            "artifact",
            path=str(path),
            kind=kind,
            exists=path.exists(),
            size_bytes=path.stat().st_size if path.exists() and path.is_file() else None,
            **fields,
        )

    def run_subprocess(self, command: list[str], *, cwd: str | Path | None = None) -> int:
        self.event("subprocess_started", command=command, cwd=str(cwd) if cwd else None)
        print(f"$ {shlex.join(command)}", flush=True)
        process = subprocess.Popen(
            command,
            cwd=cwd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert process.stdout is not None
        for line_number, line in enumerate(process.stdout, start=1):
            print(line, end="", flush=True)
            self.event("subprocess_output", line_number=line_number, line=line.rstrip("\n"))
        return_code = process.wait()
        self.event("subprocess_completed", return_code=return_code)
        if return_code != 0:
            raise subprocess.CalledProcessError(return_code, command)
        return return_code

    def __enter__(self):
        self._stdout, self._stderr = sys.stdout, sys.stderr
        sys.stdout = _Tee(sys.stdout, self._console)
        sys.stderr = _Tee(sys.stderr, self._console)
        self.event("run_started", context=self.context)
        print(f"[run] stage={self.stage} run_id={self.run_id}")
        print(f"[run] logs={self.run_dir}")
        return self

    def __exit__(self, exc_type, exc_value, exc_tb):
        if exc_type is None:
            self.event(
                "run_completed",
                status="success",
                duration_seconds=time.monotonic() - self._start_monotonic,
            )
            print(f"[run] completed run_id={self.run_id}")
        else:
            trace = "".join(traceback.format_exception(exc_type, exc_value, exc_tb))
            self.event(
                "run_failed",
                status="failed",
                error=repr(exc_value),
                traceback=trace,
                duration_seconds=time.monotonic() - self._start_monotonic,
            )
            print(trace, file=sys.stderr)
        sys.stdout, sys.stderr = self._stdout, self._stderr
        self._events.close()
        self._console.close()
        return False
