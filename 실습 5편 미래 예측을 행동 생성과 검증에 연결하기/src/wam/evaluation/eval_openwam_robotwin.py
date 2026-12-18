
from pathlib import Path as _RunPath
import sys as _run_sys
_run_sys.path.insert(0, str(next(p for p in _RunPath(__file__).resolve().parents if (p / "course_runs.py").is_file())))
from course_runs import new_output, latest_output


# Direct-file execution and editable installs share one project root.
from pathlib import Path as _WamPath
import sys as _wam_sys
_wam_root = next(p for p in _WamPath(__file__).resolve().parents if (p / "pyproject.toml").is_file() and (p / "configs").is_dir())
_wam_sys.path.insert(0, str(_wam_root / "src"))
"""Official RoboTwin rollout wrapper; success counts come from rollout log, not offline outputs."""
import argparse
import os
import re
import time
import yaml
from pathlib import Path
from wam.common.io import ROOT, read_json, sha256, write_json
from wam.common.process import run_logged
from wam.common.websocket_client import PolicyClient
from wam.evaluation.compare_openwam import ATTENTION_MODES, validate_mode


def parse_success_log(text, expected_trials):
    text = re.sub(r"\x1b\[[0-9;]*m", "", text)
    counts = re.findall(r"Success rate:\s*(\d+)\s*/\s*(\d+)", text)
    if not counts:
        raise ValueError("No measured RoboTwin success counters found")
    success, trials = map(int, counts[-1])
    if trials != expected_trials or not 0 <= success <= trials:
        raise ValueError("Incomplete or invalid rollout count; refusing reported success rate")
    records = re.findall(r"Success rate:\s*(\d+)\s*/\s*(\d+)[^\n]*current seed:\s*(\d+)", text)
    episodes = []
    previous = 0
    for total, trial, seed in records:
        total, trial, seed = int(total), int(trial), int(seed)
        if trial != len(episodes)+1 or total-previous not in (0, 1):
            raise ValueError("Non-contiguous episode counters")
        episodes.append({"episode": trial-1, "seed": seed, "success": bool(total-previous)})
        previous = total
    return {"successes": success, "trials": trials, "success_rate": success/trials,
            "episodes": episodes,
            "source": "console.log final Success rate numerator/denominator",
            "note": "Upstream _result.txt divides by 100 even when ROBOTWIN_TEST_NUM is capped; it is not used here"}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--attention-mode", choices=ATTENTION_MODES, required=True)
    p.add_argument("--tasks", nargs="+", required=True)
    p.add_argument("--task-config", choices=["demo_clean", "demo_randomized"], default="demo_clean")
    p.add_argument("--episodes", type=int, default=20)
    p.add_argument("--seed", type=int, choices=[0], default=0, help="Official single_eval.sh fixes seed=0")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8848)
    p.add_argument("--server-wait", type=float, default=300, help="Bounded server startup wait in seconds")
    p.add_argument("--fixed-instructions", type=Path, help="Replay the baseline's instruction for each actual scene seed")
    p.add_argument("--gpu", default="0")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--reserved-output", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--execute", action="store_true")
    p.add_argument("--record-inputs", action="store_true",
                   help="Preserve the actual three-camera observations and state/action at each rollout step")
    p.add_argument("--live", action="store_true")
    p.add_argument("--record-video", action="store_true")
    a = p.parse_args()
    if a.episodes < 1 or not 1 <= a.port <= 65535 or any(not re.fullmatch(r"[A-Za-z0-9_]+", t) for t in a.tasks):
        p.error("Positive episodes, valid port and simple task names required")
    if len(set(a.tasks)) != len(a.tasks):
        p.error("Duplicate tasks")
    output = a.output.resolve()
    if a.reserved_output:
        claim = output.with_name('.' + output.name + '.reserved')
        if not claim.is_file():
            raise ValueError("Missing output reservation: " + str(output))
        output.mkdir()  # Refuse to reuse a result, even with a stale claim.
    else:
        output = new_output(output)
    rows = []
    if a.execute:
        from wam.common.process import verify_upstream
        verify_upstream("openwam")
        ckpt, _ = validate_mode(a.attention_mode, {"checkpoint": a.checkpoint, "benchmark": "robotwin"})
        if not os.environ.get("ROBOTWIN_PATH") or not os.environ.get("ROBOTWIN_PYTHON"):
            p.error("Set ROBOTWIN_PATH and ROBOTWIN_PYTHON for the separate simulator environment")
        deadline = time.monotonic() + a.server_wait
        while True:
            try:
                with PolicyClient(f"ws://{a.host}:{a.port}", "openwam") as client:
                    metadata = client.metadata
                break
            except Exception:
                if time.monotonic() >= deadline:
                    raise
                time.sleep(2)
        if metadata.get("lab_checkpoint_config_sha256") != sha256(ckpt / "config.yaml"):
            raise ValueError("Server checkpoint identity mismatch; launch with src/wam/workflows/serve.py openwam")
        write_json(output / "server_metadata.json", metadata)
    for task in a.tasks:
        folder = output / task
        command = ["bash", "benchmarks/robotwin/single_eval.sh", task, a.task_config, a.attention_mode,
                   a.gpu, str(a.port), a.host]
        env = {"ROBOTWIN_TEST_NUM": str(a.episodes), "ROBOTWIN_RUNTIME_ROOT": str(folder / "runtime")}
        if os.environ.get("ROBOTWIN_DENOISER"):
            env["ROBOTWIN_DENOISER"] = os.environ["ROBOTWIN_DENOISER"]
        if os.environ.get("ROBOTWIN_CAMERA_SHADER"):
            env["ROBOTWIN_CAMERA_SHADER"] = os.environ["ROBOTWIN_CAMERA_SHADER"]
        if a.fixed_instructions:
            read_json(a.fixed_instructions)
            env["ROBOTWIN_FIXED_INSTRUCTIONS"] = str(a.fixed_instructions.resolve())
        if a.record_inputs:
            folder.mkdir(parents=True, exist_ok=True)
            template = ROOT / "external/openwam/benchmarks/robotwin/policy_config.yml"
            policy = yaml.safe_load(template.read_text())
            policy.update(debug=True, debug_dir=str(folder / "input_frames"))
            policy_path = folder / "recording_policy.yml"
            policy_path.write_text(yaml.safe_dump(policy, sort_keys=False))
            env["POLICY_CONFIG_PATH"] = str(policy_path)
        if a.live:
            if not os.environ.get("DISPLAY"): raise ValueError("Start the course desktop and load its env")
            folder.mkdir(parents=True, exist_ok=True)
            policy = yaml.safe_load((ROOT / "external/openwam/benchmarks/robotwin/policy_config.yml").read_text())
            policy.update(host=a.host, port=a.port, debug=bool(a.record_inputs), debug_dir=str(folder / "input_frames"))
            policy_path=folder / "live_policy.yml"
            policy_path.write_text(yaml.safe_dump(policy))
            command=[os.environ.get("ROBOTWIN_PYTHON","python"), str(ROOT / "src/wam/evaluation/robotwin_live.py"),
                "--config",str(policy_path),"--overrides","--task_name",task,"--task_config",a.task_config,
                "--ckpt_setting",a.attention_mode,"--seed","0","--policy_name","openwam2robotwin_interface"]
            env["WAM_RECORD_VIDEO"]="1" if a.record_video else "0"
        row = {"task": task, "attention_mode": a.attention_mode, "task_config": a.task_config,
               "seed": a.seed, "requested_trials": a.episodes, "checkpoint": str(a.checkpoint.resolve()),
               "command": command, "environment": env, "status": "planned", "success_rate": None}
        if a.execute:
            row["server_contract"] = metadata
        write_json(folder / "plan.json", row)
        if a.execute:
            try:
                run_logged(command, ROOT / "external/openwam", folder, env)
                row.update(parse_success_log((folder / "console.log").read_text(), a.episodes), status="completed")
            except Exception as exc:
                row.update(status="failed", error=str(exc))
                write_json(folder / "rollout_summary.json", row)
                raise
        write_json(folder / "rollout_summary.json", row)
        rows.append(row)
    write_json(output / "robotwin_summary.json", rows)
    import csv
    with (output / "results.csv").open("w", newline="") as f:
        keys = ["task", "attention_mode", "seed", "task_config", "requested_trials", "status", "success_rate"]
        writer = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    print(output / "robotwin_summary.json")


if __name__ == "__main__":
    main()
