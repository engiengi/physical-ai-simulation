
from pathlib import Path as _RunPath
import sys as _run_sys
_run_sys.path.insert(0, str(next(p for p in _RunPath(__file__).resolve().parents if (p / "course_runs.py").is_file())))
from course_runs import new_output, latest_output


# Direct-file execution and editable installs share one project root.
from pathlib import Path as _WamPath
import sys as _wam_sys
_wam_root = next(p for p in _WamPath(__file__).resolve().parents if (p / "pyproject.toml").is_file() and (p / "configs").is_dir())
_wam_sys.path.insert(0, str(_wam_root / "src"))
"""Launch a recorded DreamZero closed-loop evaluation in the separate sim-evals environment."""
import argparse
import os
import sys
from pathlib import Path
from wam.common.io import ROOT, write_json
from wam.common.process import run_logged


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scenes", nargs="+", type=int, choices=[1, 2, 3], default=[1, 2, 3])
    p.add_argument("--episodes", type=int, default=10)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--host", default="localhost")
    p.add_argument("--port", type=int, default=6000)
    p.add_argument("--sim-root", type=Path, default=ROOT / "external/sim_evals")
    p.add_argument("--sim-python", default=os.environ.get("DREAMZERO_SIM_PYTHON", sys.executable))
    p.add_argument("--artifact-root", type=Path, help="Client-visible server prediction directory")
    p.add_argument("--max-steps", type=int, help="Optional short protocol pilot; omit for full official episode")
    p.add_argument("--episode-seconds", type=float, help="Extended diagnostic rollout duration; task, policy and initial scene remain unchanged")
    p.add_argument("--stop-file", type=Path)
    p.add_argument("--action-steps", type=int, default=8, choices=range(1,25), help="Actions executed before a fresh observation (1..24)")
    p.add_argument("--request-timeout", type=float, default=600)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--execute", action="store_true")
    p.add_argument("--livestream", action="store_true")
    p.add_argument("--record-video", action="store_true")
    a = p.parse_args()
    if a.execute and a.livestream:
        from wam.common.live_practice import require_stream_host
        require_stream_host(p)
    if a.episodes < 1 or len(set(a.scenes)) != len(a.scenes):
        p.error("Positive episodes and distinct scenes required")
    if (a.max_steps is not None and a.max_steps < 1) or a.request_timeout <= 0:
        p.error("Positive max-steps/request-timeout required")
    if a.episode_seconds is not None and not (0 < a.episode_seconds <= 300):
        p.error("episode-seconds must be in (0, 300]")
    output = a.output.resolve()
    output = new_output(output)
    if a.execute:
        from wam.common.process import verify_upstream
        from wam.common.io import read_json
        import subprocess
        verify_upstream("dreamzero")
        expected = read_json(ROOT / "configs/locks/dreamzero_sim.lock.json")["sim_evals"]["commit"]
        actual = subprocess.check_output(["git", "-C", str(a.sim_root), "rev-parse", "HEAD"], text=True).strip()
        if actual != expected:
            raise ValueError("sim-evals source revision mismatch")
    for scene in a.scenes:
        folder = output / f"scene_{scene}"
        command = [a.sim_python, str(ROOT / "src/wam/models/dreamzero_sim_worker.py"), "--scene", str(scene),
                   "--episodes", str(a.episodes), "--seed", str(a.seed), "--host", a.host, "--port", str(a.port),
                   "--output", str(folder)]
        if a.livestream: command += ["--livestream"]
        if a.record_video: command += ["--record-video"]
        if a.artifact_root:
            command += ["--artifact-root", str(a.artifact_root.resolve())]
        if a.max_steps is not None:
            command += ["--max-steps", str(a.max_steps)]
        if a.episode_seconds is not None:
            command += ["--episode-seconds", str(a.episode_seconds)]
        if a.stop_file:
            command += ["--stop-file", str(a.stop_file.resolve())]
        command += ["--request-timeout", str(a.request_timeout), "--action-steps", str(a.action_steps)]
        write_json(folder / "plan.json", {"command": command, "cwd": str(a.sim_root.resolve()),
                   "status": "planned", "note": "Current official sim-evals has timeout only; success needs an explicit environment evaluator or manual evidence"})
        if a.execute:
            run_logged(command, a.sim_root.resolve(), folder)
            # Kit shutdown can return process code 0 even after a Python error.
            # Require the explicit completed summary and all requested episodes.
            if (folder / "worker_error.json").exists():
                raise RuntimeError(read_json(folder / "worker_error.json")["error"])
            summary = read_json(folder / "scene_summary.json")
            if len(summary) != a.episodes or any(r["status"] != "completed" for r in summary):
                raise RuntimeError("Simulator process exited without completed rollout evidence")
    print(output)


if __name__ == "__main__":
    main()
