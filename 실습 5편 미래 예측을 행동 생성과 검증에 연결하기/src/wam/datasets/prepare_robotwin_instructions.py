
# Direct-file execution and editable installs share one project root.
from pathlib import Path as _WamPath
import sys as _wam_sys
_wam_root = next(p for p in _WamPath(__file__).resolve().parents if (p / "pyproject.toml").is_file() and (p / "configs").is_dir())
_wam_sys.path.insert(0, str(_wam_root / "src"))
"""Freeze the actual baseline's sampled instruction for each accepted scene seed."""
import argparse
import shutil
from pathlib import Path
from wam.common.io import read_json, write_json, sha256


def prepare(baseline, output):
    baseline = Path(baseline)
    rows = read_json(baseline / "robotwin_summary.json")
    prefix = "A video recorded from a robot's point of view executing the following instruction: "
    tasks = {}
    for row in rows:
        if row["status"] != "completed" or len(row["episodes"]) != row["trials"]:
            raise ValueError("Completed baseline with actual episode seeds required")
        tasks[row["task"]] = {}
        for ep in row["episodes"]:
            steps = sorted((baseline / row["task"] / "input_frames" / f"ep{ep['episode']:04d}").glob("step_*/meta.json"))
            if not steps:
                raise ValueError("Missing actual prompt")
            prompt = read_json(steps[0])["prompt"]
            if not prompt.startswith(prefix):
                raise ValueError("Unexpected official prompt wrapper")
            source_copy = Path(output).parent / "instruction_sources" / f"{row['task']}_seed_{ep['seed']}.json"
            source_copy.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(steps[0], source_copy)
            tasks[row["task"]][str(ep["seed"])] = {
                "instruction": prompt[len(prefix):], "actual_wrapped_prompt": prompt,
                "baseline_source": str(steps[0]), "archived_source": str(source_copy),
                "source_sha256": sha256(steps[0])}
    write_json(output, {"tasks": tasks, "purpose": "Only freeze language; do not alter physics or success conditions"})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--baseline", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    prepare(a.baseline, a.output)
