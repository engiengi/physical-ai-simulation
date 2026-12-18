
from pathlib import Path as _RunPath
import sys as _run_sys
_run_sys.path.insert(0, str(next(p for p in _RunPath(__file__).resolve().parents if (p / "course_runs.py").is_file())))
from course_runs import new_output, latest_output


# Direct-file execution and editable installs share one project root.
from pathlib import Path as _WamPath
import sys as _wam_sys
_wam_root = next(p for p in _WamPath(__file__).resolve().parents if (p / "pyproject.toml").is_file() and (p / "configs").is_dir())
_wam_sys.path.insert(0, str(_wam_root / "src"))
"""Compare separately deployed checkpoints; never relabel one model as three trained architectures."""
import argparse
from pathlib import Path

import yaml

from wam.common.io import ROOT, read_json, write_json, sha256
from wam.common.runner import run
from wam.common.visualization import coupling_page

ATTENTION_MODES = ("isolated", "action_sees_video", "video_sees_action", "mutual")
ALIASES = {"video_to_action": "action_sees_video", "action_to_video": "video_sees_action", "joint": "mutual"}
MODES = {**{mode: mode for mode in ATTENTION_MODES}, **ALIASES}


def validate_mode(mode, spec):
    checkpoint = Path(spec["checkpoint"]).resolve()
    cfg = yaml.safe_load((checkpoint / "config.yaml").read_text())
    arch = cfg["model"]["architecture"]
    actual = arch.get("attention_mask_mode")
    if actual != MODES[mode]:
        raise ValueError(f"{mode}: checkpoint has {actual}, expected {MODES[mode]}; training-compatible checkpoint required")
    if arch.get("framework") not in ("single_system", "dual_system", "tri_system"):
        raise ValueError("Unsupported architecture")
    return checkpoint, cfg.get("dataloader", {}).get("name", spec.get("benchmark"))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=ROOT / "configs/models/openwam_comparison.yaml")
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--observation", type=Path)
    source.add_argument("--rollout-root", type=Path, help="Aggregate measured RoboTwin rollouts, not offline inference")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--modes", nargs="+", choices=list(MODES), default=list(ATTENTION_MODES))
    p.add_argument("--execute", action="store_true")
    a = p.parse_args()
    a.modes = [MODES[mode] for mode in a.modes]
    if len(set(a.modes)) != len(a.modes):
        p.error("Repeated attention modes (possibly through aliases)")
    if a.rollout_root:
        from wam.common.attention_results import summarize_attention
        print(summarize_attention(a.rollout_root, a.output, a.modes))
        return
    specs = yaml.safe_load(a.config.read_text())["modes"]
    specs = {MODES[key]: value for key, value in specs.items()}
    checked = [(mode, *validate_mode(mode, specs[mode])) for mode in a.modes]
    if len({benchmark for _, _, benchmark in checked}) != 1:
        raise ValueError("Cannot compare different benchmarks")
    if len({ckpt for _, ckpt, _ in checked}) != len(checked):
        raise ValueError("Supply a separate checkpoint for each trained coupling mode")
    a.output = new_output(a.output)
    rows = []
    for mode, ckpt, benchmark in checked:
        spec = specs[mode]
        cfg = yaml.safe_load(Path(spec["client_config"]).read_text())
        cfg["expected_server_contract"] = {"lab_checkpoint_config_sha256": sha256(ckpt / "config.yaml")}
        cfg["comparison_mode"] = mode
        cfg["benchmark"] = benchmark
        row = {"mode": mode, "checkpoint": str(ckpt), "benchmark": benchmark, "mask": MODES[mode]}
        if a.execute:
            out = run("openwam", a.observation, cfg, a.output / mode, url=spec["server_url"],
                      artifact_root=spec.get("artifact_root"))
            result = read_json(out / "result.json")
            row.update(latency_seconds=result["latency_seconds"], success=None,
                       note="Offline inference does not measure task success", result=str(out),
                       future_videos=result.get("future_videos", []))
        else:
            row["status"] = "planned"
        rows.append(row)
    write_json(a.output / "comparison.json", rows)
    coupling_page(a.output, rows)
    print(a.output / "comparison.json")


if __name__ == "__main__":
    main()
