
# Direct-file execution and editable installs share one project root.
from pathlib import Path as _WamPath
import sys as _wam_sys
_wam_root = next(p for p in _WamPath(__file__).resolve().parents if (p / "pyproject.toml").is_file() and (p / "configs").is_dir())
_wam_sys.path.insert(0, str(_wam_root / "src"))
"""Evidence-only metrics: no success label or aligned future means no such score."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from wam.common.io import read_json, write_json


def evaluate_runs(root):
    rows = []
    for path in sorted(Path(root).rglob("result.json")):
        r = read_json(path)
        if r.get("status") != "completed" or r.get("synthetic"):
            continue
        row = {"run": str(path.parent), "model": r["model"], "latency_seconds": r.get("latency_seconds"),
               "comparison_mode": r.get("config", {}).get("comparison_mode"),
               "benchmark": r.get("config", {}).get("benchmark"),
               "action_layout": r.get("action_layout"), "progress_score": r.get("progress_score"),
               "success": None, "action_step_difference_rms": None, "future_mse": None,
               "action_source": "actions.npy"}
        labels = path.parent / "evaluation_labels.json"
        if labels.exists():
            label = read_json(labels)
            if not isinstance(label.get("success"), bool) or not label.get("source"):
                raise ValueError(f"{labels}: explicit boolean success and evidence source required")
            row["success"] = label["success"]
        actions = path.parent / "actions.npy"
        if (path.parent / "engine_actions.npy").exists():
            actions = path.parent / "engine_actions.npy"
            row["action_source"] = "engine_actions.npy"
        if actions.exists():
            a = np.load(actions, allow_pickle=False)
            if len(a) > 1:
                row["action_step_difference_rms"] = float(np.sqrt(np.mean(np.diff(a, axis=0)**2)))
        rows.append(row)
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--aligned-futures", type=Path, help="NPZ: predicted, actual; identical THWC uint8 + alignment.json required")
    p.add_argument("--candidates", type=Path, help="Candidate manifest for action diversity")
    p.add_argument("--paired-results", type=Path, help="Paired actual rollout outcomes for selection_gain")
    a = p.parse_args()
    rows = evaluate_runs(a.root)
    a.output.mkdir(parents=True, exist_ok=True)
    if a.candidates:
        from wam.common.metrics import candidate_diversity
        manifest = read_json(a.candidates)
        arrays = [np.load(a.candidates.parent / item["path"], allow_pickle=False) for item in manifest["candidates"]]
        metric = candidate_diversity(arrays, manifest["layout"])
        metric["synthetic"] = manifest.get("synthetic", False)
        write_json(a.output / "candidate_diversity.json", metric)
    if a.paired_results:
        from wam.evaluation.eval_tau0_selection import analyze
        write_json(a.output / "selection_gain.json", analyze(a.paired_results))
    if rows:
        with (a.output / "results.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    groups = {}
    for row in rows:
        key = ":".join(str(row[k] or "unspecified") for k in ("model", "comparison_mode", "benchmark", "action_layout"))
        groups.setdefault(key, []).append(row)
    summary = {}
    for model, records in groups.items():
        judged = [r["success"] for r in records if r["success"] is not None]
        summary[model] = {"runs": len(records), "labeled_runs": len(judged),
                          "success_rate": sum(judged) / len(judged) if judged else None}
    if a.aligned_futures:
        alignment = read_json(a.aligned_futures.with_suffix(".alignment.json"))
        if not all(alignment.get(k) is True for k in ("same_camera", "same_timestamps", "same_action")):
            raise ValueError("Prediction error needs matching camera, timestamps AND executed action")
        z = np.load(a.aligned_futures, allow_pickle=False)
        pred, actual = z["predicted"], z["actual"]
        if pred.shape != actual.shape or pred.ndim != 4 or pred.shape[-1] != 3 or pred.dtype != np.uint8 or actual.dtype != np.uint8:
            raise ValueError("Aligned videos must have identical THWC uint8 shape")
        write_json(a.output / "future_quality.json", {"mse_0_1": float(np.mean(((pred.astype(float)-actual)/255)**2)),
                   "note": "Pixel error only, not a perceptual quality or physical consistency score"})
    write_json(a.output / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
