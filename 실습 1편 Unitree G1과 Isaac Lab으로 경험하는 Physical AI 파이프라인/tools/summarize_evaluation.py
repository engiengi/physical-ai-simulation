#!/usr/bin/env python3
"""Create manuscript-ready per-episode CSV and confidence summary from Arena metrics HDF5."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import h5py
import numpy as np


def _natural_demo_key(name: str) -> tuple[float, str]:
    try:
        return int(name.rsplit("_", 1)[1]), name
    except (IndexError, ValueError):
        return math.inf, name


def _episode_success(group: h5py.Group) -> bool:
    if "success" in group.attrs:
        return bool(group.attrs["success"])
    if "success" in group:
        return bool(np.asarray(group["success"]).any())
    return False


def _num_samples(group: h5py.Group) -> int:
    # Metrics-only recorder files intentionally contain a one-element success
    # dataset, which must not be mistaken for a one-frame rollout.
    return int(group.attrs.get("num_samples", 0))


def wilson_interval(successes: int, total: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if total == 0:
        return 0.0, 0.0
    rate = successes / total
    denominator = 1.0 + z * z / total
    center = (rate + z * z / (2.0 * total)) / denominator
    radius = z * math.sqrt(rate * (1.0 - rate) / total + z * z / (4.0 * total * total)) / denominator
    return max(0.0, center - radius), min(1.0, center + radius)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--fps", type=float, default=50.0)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, object]] = []
    with h5py.File(args.dataset, "r") as source:
        data = source["data"]
        env_args = data.attrs.get("env_args", "{}")
        if isinstance(env_args, bytes):
            env_args = env_args.decode("utf-8")
        for episode_index, name in enumerate(sorted(data.keys(), key=_natural_demo_key)):
            group = data[name]
            samples = _num_samples(group)
            rows.append(
                {
                    "episode_index": episode_index,
                    "demo_name": name,
                    "success": _episode_success(group),
                    "num_samples": samples,
                    "duration_seconds": round(samples / args.fps, 4),
                }
            )

    total = len(rows)
    successes = sum(bool(row["success"]) for row in rows)
    low, high = wilson_interval(successes, total)
    summary = {
        "dataset": str(args.dataset.resolve()),
        "fps": args.fps,
        "num_episodes": total,
        "num_successes": successes,
        "num_failures": total - successes,
        "success_rate": successes / total if total else 0.0,
        "success_rate_wilson_95_ci": [low, high],
        "mean_duration_seconds": (
            sum(float(row["duration_seconds"]) for row in rows) / total if total else 0.0
        ),
        "env_args": json.loads(env_args),
    }

    with (args.output_dir / "episodes.csv").open("w", newline="", encoding="utf-8") as output_file:
        writer = csv.DictWriter(
            output_file,
            fieldnames=list(rows[0].keys()) if rows else ["episode_index"],
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(rows)
    with (args.output_dir / "summary.json").open("w", encoding="utf-8") as output_file:
        json.dump(summary, output_file, indent=2, ensure_ascii=False)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
