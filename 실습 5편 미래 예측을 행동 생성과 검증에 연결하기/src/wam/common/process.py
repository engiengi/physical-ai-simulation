
# Direct-file execution and editable installs share one project root.
from pathlib import Path as _WamPath
import sys as _wam_sys
_wam_root = next(p for p in _WamPath(__file__).resolve().parents if (p / "pyproject.toml").is_file() and (p / "configs").is_dir())
_wam_sys.path.insert(0, str(_wam_root / "src"))
"""Run a declared upstream command and preserve its stdout, status and provenance."""
import os
import subprocess
import time
from pathlib import Path
from wam.common.io import write_json


def verify_upstream(name):
    from wam.common.io import ROOT, read_json
    expected = read_json(ROOT / "configs/locks/upstream.lock.json")[name]["commit"]
    actual = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT / "external" / name, text=True).strip()
    if actual != expected:
        raise ValueError(f"{name} source revision mismatch: revalidate before running")
    return actual


def run_logged(command, cwd, folder, env_overrides=None):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    report = {"command": list(map(str, command)), "cwd": str(cwd),
              "environment_overrides": env_overrides or {}, "status": "running"}
    write_json(folder / "command.json", report)
    started = time.perf_counter()
    try:
        with (folder / "console.log").open("w") as log:
            with subprocess.Popen(command, cwd=cwd, env={**os.environ, **(env_overrides or {}), "PYTHONUNBUFFERED": "1"},
                                  stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) as process:
                try:
                    for line in process.stdout:
                        print(line, end="", flush=True)
                        log.write(line)
                        log.flush()
                    code = process.wait()
                except BaseException:
                    process.terminate()
                    raise
        report["returncode"] = code
        if code:
            raise subprocess.CalledProcessError(code, command)
        report["status"] = "completed"
    except BaseException as exc:
        report.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        report["wall_seconds"] = time.perf_counter() - started
        write_json(folder / "command.json", report)
    return report
