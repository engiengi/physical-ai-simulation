from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass
class EpisodeMetrics:
    model: str
    condition: str
    position_id: str
    state_id: str
    success: bool
    target_selected: bool = False
    wrong_object_selected: bool = False
    first_selected_object: str = ""
    grasped: bool = False
    dropped: bool = False
    placed: bool = False
    steps: int = 0
    latency_mean_ms: float = 0.0
    latency_p95_ms: float = 0.0
    video_path: str = ""
    failure_reason: str = ""
    latency_samples_ms: str = ""
    task_id: int = -1
    task: str = ""
    command: str = ""
    alignment_reached: bool = False
    min_target_distance_m: float = float("nan")
    n_action_steps: int = 0
    inference_calls: int = 0
    inference_latency_mean_ms: float = 0.0
    inference_latency_total_ms: float = 0.0
    initial_frame_path: str = ""


def write_metrics(rows: list[EpisodeMetrics], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([asdict(row) for row in rows]).to_csv(path, index=False)


def summarize(csv_path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    summary = (
        df.groupby(["model", "condition"], as_index=False)
        .agg(
            episodes=("success", "size"),
            successes=("success", "sum"),
            success_rate=("success", "mean"),
            target_selection_rate=("target_selected", "mean"),
            wrong_object_selection_rate=("wrong_object_selected", "mean"),
            grasp_rate=("grasped", "mean"),
            drop_rate=("dropped", "mean"),
            placement_rate=("placed", "mean"),
            latency_mean_ms=("latency_mean_ms", "mean"),
            latency_episode_p95_mean_ms=("latency_p95_ms", "mean"),
        )
    )
    latency_p95 = {}
    if "latency_samples_ms" in df:
        for keys, group in df.groupby(["model", "condition"]):
            samples = []
            for raw in group["latency_samples_ms"].dropna():
                try:
                    samples.extend(float(value) for value in json.loads(raw))
                except (TypeError, ValueError, json.JSONDecodeError):
                    continue
            if samples:
                latency_p95[keys] = float(np.percentile(samples, 95))
    summary["latency_p95_ms"] = [
        latency_p95.get((row.model, row.condition), row.latency_episode_p95_mean_ms)
        for row in summary.itertuples(index=False)
    ]
    intervals = [
        wilson_interval(int(row.successes), int(row.episodes))
        for row in summary.itertuples(index=False)
    ]
    summary["success_ci95_low"] = [interval[0] for interval in intervals]
    summary["success_ci95_high"] = [interval[1] for interval in intervals]
    return summary


def wilson_interval(successes: int, trials: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if trials <= 0:
        return float("nan"), float("nan")
    proportion = successes / trials
    denominator = 1 + z * z / trials
    center = (proportion + z * z / (2 * trials)) / denominator
    margin = (
        z
        * np.sqrt(proportion * (1 - proportion) / trials + z * z / (4 * trials * trials))
        / denominator
    )
    return max(0.0, center - margin), min(1.0, center + margin)

