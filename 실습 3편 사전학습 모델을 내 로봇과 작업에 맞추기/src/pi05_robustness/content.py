from __future__ import annotations

from pathlib import Path

import pandas as pd

from pi05_robustness.metrics import wilson_interval


FAILURE_STAGE = {
    "wrong_object_selected": "target_selection",
    "target_not_selected": "target_selection",
    "approach_alignment_failed": "approach_alignment",
    "grasp_failed": "grasp",
    "object_dropped": "transport_drop",
    "placement_failed": "placement",
}


def failure_stage(reason: str) -> str:
    return FAILURE_STAGE.get(str(reason), "unclassified")


def task_map(content_config: dict) -> dict[int, dict]:
    tasks = {int(row["id"]): row for row in content_config["object_tasks"]}
    if len(tasks) != 10 or set(tasks) != set(range(10)):
        raise ValueError("content.yaml must define unique canonical task IDs 0..9")
    return tasks


def summarize_episodes(
    frame: pd.DataFrame,
    group_columns: list[str],
) -> pd.DataFrame:
    if frame.empty:
        return pd.DataFrame()
    aggregation = {
        "episodes": ("success", "size"),
        "successes": ("success", "sum"),
        "success_rate": ("success", "mean"),
        "completion_steps_mean": ("steps", "mean"),
        "target_selection_rate": ("target_selected", "mean"),
        "alignment_rate": ("alignment_reached", "mean"),
        "grasp_rate": ("grasped", "mean"),
        "placement_rate": ("placed", "mean"),
        "step_latency_mean_ms": ("latency_mean_ms", "mean"),
    }
    for column in ("inference_calls", "inference_latency_mean_ms", "inference_latency_total_ms"):
        if column in frame:
            aggregation[f"{column}_mean"] = (column, "mean")
    summary = frame.groupby(group_columns, as_index=False).agg(**aggregation)
    intervals = [
        wilson_interval(int(row.successes), int(row.episodes))
        for row in summary.itertuples(index=False)
    ]
    summary["success_ci95_low"] = [item[0] for item in intervals]
    summary["success_ci95_high"] = [item[1] for item in intervals]
    return summary


def combine_csvs(paths: list[Path], output: Path) -> pd.DataFrame:
    frames = [pd.read_csv(path) for path in sorted(set(paths)) if path.exists()]
    combined = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    output.parent.mkdir(parents=True, exist_ok=True)
    combined.to_csv(output, index=False)
    return combined
