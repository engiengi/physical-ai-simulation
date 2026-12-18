
from pathlib import Path as _RunPath
import sys as _run_sys
_run_sys.path.insert(0, str(next(p for p in _RunPath(__file__).resolve().parents if (p / "course_runs.py").is_file())))
from course_runs import new_output, latest_output


# Direct-file execution and editable installs share one project root.
from pathlib import Path as _WamPath
import sys as _wam_sys
_wam_root = next(p for p in _WamPath(__file__).resolve().parents if (p / "pyproject.toml").is_file() and (p / "configs").is_dir())
_wam_sys.path.insert(0, str(_wam_root / "src"))
import csv
import json
from pathlib import Path
from wam.common.io import read_json, write_json


def summarize_attention(root, output, modes):
    rows = [row for path in Path(root).rglob("robotwin_summary.json") for row in read_json(path)
            if row.get("status") == "completed" and row.get("attention_mode") in modes]
    grouped = {mode: {} for mode in modes}
    protocols = set()
    for row in rows:
        mode, task = row["attention_mode"], row["task"]
        if task in grouped[mode]:
            raise ValueError(f"Duplicate mode/task result: {mode}/{task}")
        contract = row.get("server_contract", {}).get("lab_runtime_inference")
        if contract is None:
            raise ValueError("Missing server inference configuration; cannot verify fair comparison")
        optimization = row.get("server_contract", {}).get("lab_runtime_optimization")
        renderer = [row.get("environment", {}).get("ROBOTWIN_DENOISER", "oidn"),
                    row.get("environment", {}).get("ROBOTWIN_CAMERA_SHADER", "rt")]
        protocols.add(json.dumps([row["task_config"], row["seed"], row["requested_trials"], contract, optimization, renderer], sort_keys=True))
        grouped[mode][task] = row
    task_sets = [set(tasks) for tasks in grouped.values()]
    if not task_sets or not task_sets[0] or any(tasks != task_sets[0] for tasks in task_sets) or len(protocols) != 1:
        raise ValueError("Need matching completed tasks, seed, trials, task config and inference settings across modes")
    tasks = sorted(task_sets[0])
    for task in tasks:
        seed_lists = [tuple(e["seed"] for e in grouped[m][task].get("episodes", [])) for m in modes]
        if (not seed_lists[0] or any(s != seed_lists[0] for s in seed_lists) or
                len(seed_lists[0]) != grouped[modes[0]][task]["requested_trials"]):
            raise ValueError(f"Actual episode seeds differ or are incomplete for {task}")
    table = []
    for mode, records in grouped.items():
        values = {task: records[task]["success_rate"] for task in tasks}
        table.append({"attention_mode": mode, **values, "Avg": sum(values.values()) / len(values)})
    output = Path(output)
    output = new_output(output)
    with (output / "attention_success.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["attention_mode", *tasks, "Avg"])
        writer.writeheader()
        writer.writerows(table)
    write_json(output / "attention_success.json", table)
    return table
