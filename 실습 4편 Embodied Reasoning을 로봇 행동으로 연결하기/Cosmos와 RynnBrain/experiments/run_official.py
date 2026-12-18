from __future__ import annotations

from pathlib import Path as _RunPath
import sys as _run_sys
_run_sys.path.insert(0, str(next(p for p in _RunPath(__file__).resolve().parents if (p / "course_runs.py").is_file())))
from course_runs import new_output, latest_output


import argparse
import hashlib
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from embodied_reasoning.common.config import load_yaml, project_path  # noqa: E402
from embodied_reasoning.common.io import write_json  # noqa: E402


def execute(command: list[str], log: Path) -> dict[str, str | int | list[str]]:
    vision=Path(command[command.index("--vision")+1])
    prompt=command[command.index("--prompt")+1]
    write_json(log.parent/"input_selection.json",dict(vision=str(vision),vision_sha256=hashlib.sha256(vision.read_bytes()).hexdigest(),
               prompt=prompt,prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest()))
    print("Running:", command[command.index("--task") + 1])
    process = subprocess.run(command, cwd=PROJECT_ROOT, capture_output=True, text=True)
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_text(process.stdout + process.stderr, encoding="utf-8")
    record: dict[str, str | int | list[str]] = {
        "task": command[command.index("--task") + 1],
        "command": command,
        "return_code": process.returncode,
        "log": str(log.resolve()),
    }
    return record


def selected(examples: list[dict], tasks: set[str]) -> list[dict]:
    return [example for example in examples if not tasks or example["task"] in tasks]


def write_summary(output: Path, records: list[dict], examples: dict) -> Path:
    experiment_ids = [str(record["experiment_id"]) for record in records]
    run_name = "_".join(experiment_ids) if experiment_ids else "no_matching_cases"
    destination = output / "run_summaries" / f"{run_name}.json"
    write_json(
        destination,
        {
            "schema_version": 2,
            "cosmos_reference_model": examples["notes"]["cosmos_reference_model"],
            "cosmos_target_model": examples["notes"]["cosmos_target_model"],
            "runs": records,
        },
    )
    return destination


def main() -> None:
    parser = argparse.ArgumentParser(description="Run pinned official Cosmos and RynnBrain examples.")
    parser.add_argument("--models", nargs="+", choices=["cosmos", "rynnbrain"], default=["cosmos", "rynnbrain"])
    parser.add_argument("--tasks", nargs="*", default=[])
    parser.add_argument("--continue-on-error", action="store_true")
    parser.add_argument("--prompts", default="configs/prompts_official.yaml")
    parser.add_argument("--media-root", default="data/official", help="Root with the same relative media paths as official_examples.yaml")
    parser.add_argument("--output-root", default="outputs/experiments")
    args = parser.parse_args()

    models = load_yaml("configs/models.yaml")
    examples = load_yaml("configs/official_examples.yaml")
    prompts = load_yaml(args.prompts)
    base = PROJECT_ROOT / args.media_root
    output = new_output(PROJECT_ROOT / args.output_root)
    cosmos_script = PROJECT_ROOT / "scripts" / "10_run_cosmos.py"
    rynn_script = PROJECT_ROOT / "scripts" / "11_run_rynnbrain.py"
    tasks = set(args.tasks)
    records = []

    if "cosmos" in args.models:
        for case in selected(examples["cosmos"], tasks):
            case_output = output / f"{case['experiment_id']}_{case['task']}"
            command = [
                sys.executable,
                str(cosmos_script),
                "--task",
                case["task"],
                "--vision",
                str(base / case["media"]),
                "--instruction",
                "official Cosmos3 Reasoner Prompt Guide example",
                "--prompt",
                prompts["cosmos"][case["prompt_key"]],
                "--parse-mode",
                case["parse_mode"],
                "--video-fps",
                str(models["cosmos"]["official_video_fps"]),
                "--output-dir",
                str(case_output),
            ]
            record = execute(command, case_output / "launcher.log")
            records.append({"model": "cosmos", **case, **record})
            if record["return_code"] and not args.continue_on_error:
                write_summary(output, records, examples)
                raise SystemExit(int(record["return_code"]))

    if "rynnbrain" in args.models:
        rynn_python = str(project_path(models["rynnbrain"]["python"]))
        for case in selected(examples["rynnbrain"], tasks):
            case_output = output / f"{case['experiment_id']}_{case['task']}"
            command = [
                rynn_python,
                str(rynn_script),
                "--task",
                case["task"],
                "--vision",
                str(base / case["media"]),
                "--instruction",
                "official RynnBrain 1.1 Cookbook example",
                "--prompt",
                prompts["rynnbrain"][case["prompt_key"]],
                "--output-dir",
                str(case_output),
            ]
            record = execute(command, case_output / "launcher.log")
            records.append({"model": "rynnbrain", **case, **record})
            if record["return_code"] and not args.continue_on_error:
                write_summary(output, records, examples)
                raise SystemExit(int(record["return_code"]))

    summary_path = write_summary(output, records, examples)
    failures = sum(int(record["return_code"]) != 0 for record in records)
    print(f"Completed {len(records)} official cases; failures={failures}; summary={summary_path}")
    if failures or not records:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
