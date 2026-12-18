from __future__ import annotations

from pathlib import Path

import pandas as pd

from pi05_robustness.config import ROOT, load_yaml
from pi05_robustness.content import summarize_episodes, task_map


def content_inputs(config_path: str):
    experiment = load_yaml(config_path)
    content = load_yaml(ROOT / "configs/content.yaml")
    positions = load_yaml(ROOT / "configs/position_sets.yaml")
    return experiment, content, positions, task_map(content)


def task_experiment(experiment: dict, task: dict) -> dict:
    value = dict(experiment)
    value.update(suite="libero_object", task_query=task["command"], task_id=None)
    return value


def rebuild_combined(output_dir: Path, pattern: str = "runs/*_episodes.csv") -> pd.DataFrame:
    paths = sorted(output_dir.glob(pattern))
    frames = [pd.read_csv(path) for path in paths if path.stat().st_size]
    combined = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    output_dir.mkdir(parents=True, exist_ok=True)
    combined.to_csv(output_dir / "episodes.csv", index=False)
    return combined


def write_summary(frame: pd.DataFrame, output: Path, groups: list[str]) -> pd.DataFrame:
    summary = summarize_episodes(frame, groups)
    summary.to_csv(output, index=False)
    return summary


def run_is_complete(path: Path, episodes: int) -> bool:
    if not path.exists() or not path.stat().st_size:
        return False
    try:
        return len(pd.read_csv(path)) == episodes
    except (OSError, pd.errors.ParserError, pd.errors.EmptyDataError):
        return False
