
# Direct-file execution and editable installs share one project root.
from pathlib import Path as _WamPath
import sys as _wam_sys
_wam_root = next(p for p in _WamPath(__file__).resolve().parents if (p / "pyproject.toml").is_file() and (p / "configs").is_dir())
_wam_sys.path.insert(0, str(_wam_root / "src"))
"""Dedicated D4 cloud server with continuously mirrored native predictions.

No cloud provisioning/deletion. Stop via outputs/runs/D4_runtime/STOP_SERVER or SIGTERM.
The workstation simulator and cloud server stay in different Python environments.
"""
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = _wam_root


def main():
    os.chdir(ROOT)
    # Fresh cloud images may have only a driver, with no nvcc on PATH.
    # DeepSpeed imports inspect the toolkit even for this inference-only path.
    toolkit = Path(os.environ.get("CUDA_HOME", "/usr/local/cuda-12.9"))
    if not (toolkit / "bin/nvcc").is_file():
        raise RuntimeError("Run bash scripts/install_dreamzero_toolkit.sh first, or set a valid CUDA_HOME")
    os.environ["CUDA_HOME"] = str(toolkit)
    os.environ["PATH"] = str(toolkit / "bin") + os.pathsep + os.environ["PATH"]
    logs = ROOT / "outputs/runs/D4_runtime"
    logs.mkdir(parents=True, exist_ok=True)
    stop_file = logs / "STOP_SERVER"
    if stop_file.exists():
        raise RuntimeError("Existing stop marker: use/review a fresh dedicated server run")
    stopped = False
    def stop(signum, frame):
        nonlocal stopped
        stopped = True
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    subprocess.run([sys.executable, "src/wam/setup/capture_runtime.py", "--output", str(logs),
                    "--upstream", "external/dreamzero"], check=True)
    shutil.copy2(ROOT / "checkpoints/DreamZero-DROID/lab_download_manifest.json", logs / "checkpoint.json")
    mirrored = {}
    def mirror():
        for directory in sorted((ROOT / "checkpoints").glob("real_world_eval_gen_*/DreamZero-DROID")):
            for src in directory.rglob("*.mp4"):
                stat = (src.stat().st_size, src.stat().st_mtime_ns)
                if not stat[0] or mirrored.get(str(src)) == stat:
                    continue
                dst = ROOT / "outputs/runs/_servers/dreamzero_d4" / directory.parent.name / src.relative_to(directory)
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst)
                mirrored[str(src)] = stat
    server = gpu = None
    with (logs / "server_console.log").open("w") as console, (logs / "gpu_samples.csv").open("w") as samples:
        try:
            gpu = subprocess.Popen(["nvidia-smi", "--query-gpu=timestamp,index,memory.used,utilization.gpu",
                                    "--format=csv", "-l", "2"], stdout=samples, stderr=subprocess.STDOUT)
            server = subprocess.Popen([sys.executable, "src/wam/workflows/serve.py", "dreamzero", "--gpus", "1", "--port", "5000", "--execute"],
                                      stdout=console, stderr=subprocess.STDOUT, start_new_session=True,
                                      env={**os.environ, "PYTHONUNBUFFERED": "1"})
            (logs / "server_process.json").write_text(json.dumps({"pid": server.pid, "pgid": server.pid,
                "started_at_utc": datetime.now(timezone.utc).isoformat(), "role": "D4-only policy server"}, indent=2)+"\n")
            while server.poll() is None and not stopped and not stop_file.exists():
                mirror()
                time.sleep(5)
            if server.poll() is not None and server.returncode:
                raise RuntimeError(f"Dedicated server failed with exit code {server.returncode}")
        finally:
            if server and server.poll() is None:
                os.killpg(server.pid, signal.SIGINT)
                try:
                    server.wait(timeout=45)
                except subprocess.TimeoutExpired:
                    os.killpg(server.pid, signal.SIGTERM)
                    server.wait(timeout=30)
            if gpu and gpu.poll() is None:
                gpu.terminate()
                gpu.wait(timeout=10)
            mirror()
            subprocess.run([sys.executable, "src/wam/setup/capture_dreamzero_auxiliary.py", "--output",
                            str(logs / "auxiliary_models.json")], check=True)
    print("Dedicated server stopped; back up outputs and stop the shared instance when finished.", flush=True)


if __name__ == "__main__":
    main()
