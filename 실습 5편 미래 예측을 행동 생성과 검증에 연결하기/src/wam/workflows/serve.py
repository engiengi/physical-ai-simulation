
# Direct-file execution and editable installs share one project root.
from pathlib import Path as _WamPath
import sys as _wam_sys
_wam_root = next(p for p in _WamPath(__file__).resolve().parents if (p / "pyproject.toml").is_file() and (p / "configs").is_dir())
_wam_sys.path.insert(0, str(_wam_root / "src"))
import argparse
import os
import shlex
import subprocess
import sys
from pathlib import Path

from wam.common.io import ROOT, read_json, write_json


def main():
    os.environ["PATH"] = str(Path(sys.executable).parent) + os.pathsep + os.environ["PATH"]
    os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", str(ROOT / ".cache/torchinductor"))
    os.environ.setdefault("TRITON_CACHE_DIR", str(ROOT / ".cache/triton"))
    p = argparse.ArgumentParser(description="Print/run official GPU server command from any machine")
    p.add_argument("model", choices=["dreamzero", "tau0_vam", "tau0_simulator", "openwam"])
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--port", type=int)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--gpus", type=int, default=1)
    p.add_argument("--artifacts", type=Path)
    p.add_argument("--execute", action="store_true")
    a, extra = p.parse_known_args()
    upstream = "tau0" if a.model.startswith("tau0") else a.model
    repo = ROOT / "external" / upstream
    if a.model.startswith("tau0"):
        cfg = ROOT / "configs/generated" / f"{a.model}.yaml"
        args = [sys.executable, str(ROOT / "src/wam/models/tau0_server.py"), "--mode",
                "vam" if a.model == "tau0_vam" else "simulator", "--artifacts",
                str((a.artifacts or ROOT / "outputs/runs/_servers" / a.model).resolve()),
                "--config", str(cfg), "--host", a.host,
                "--port", str(a.port or (8001 if a.model == "tau0_vam" else 8002))]
    elif a.model == "dreamzero":
        if a.gpus not in (1, 2):
            p.error("DreamZero supports one or two inference ranks; the course uses one H200")
        args = [sys.executable, "-m", "torch.distributed.run", "--standalone", f"--nproc_per_node={a.gpus}",
                "socket_test_optimized_AR.py", "--port", str(a.port or 5000), "--enable-dit-cache",
                "--model-path", str((a.checkpoint or ROOT / "checkpoints/DreamZero-DROID").resolve())]
    else:
        ckpt = (a.checkpoint or ROOT / "checkpoints/OpenWAM-Alpha-Sim-LIBERO").resolve()
        args = [sys.executable, str(ROOT / "src/wam/models/openwam_export.py"), "--artifacts",
                str((a.artifacts or ROOT / "outputs/runs/_servers/openwam").resolve()),
                "--ckpt-dir", str(ckpt), "--host", a.host, "--port", str(a.port or 8848),
                "--compile-enabled", "false", "--inference-mode", "sync"]
    args += extra
    print(f"cd {shlex.quote(str(repo))}\n{shlex.join(args)}")
    if a.execute:
        expected = read_json(ROOT / "configs/locks/upstream.lock.json")[upstream]["commit"]
        actual = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()
        if actual != expected:
            raise RuntimeError("Upstream revision mismatch; revalidate adapters before deployment")
        import time
        log_dir = ROOT / "outputs/runs/_server_logs" / f"{a.model}_{time.time_ns()}"
        write_json(log_dir / "command.json", {"args": args, "cwd": str(repo), "upstream_commit": actual})
        print(f"Server console: {log_dir / 'console.log'}", flush=True)
        with (log_dir / "console.log").open("w") as log:
            with subprocess.Popen(args, cwd=repo, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                  text=True, env={**os.environ, "PYTHONUNBUFFERED": "1"}) as process:
                try:
                    for line in process.stdout:
                        print(line, end="", flush=True)
                        log.write(line)
                        log.flush()
                    code = process.wait()
                    if code:
                        raise subprocess.CalledProcessError(code, args)
                except KeyboardInterrupt:
                    process.terminate()
                    raise


if __name__ == "__main__":
    main()
