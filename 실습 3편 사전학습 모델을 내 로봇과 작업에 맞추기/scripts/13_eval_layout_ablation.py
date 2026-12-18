#!/usr/bin/env python
from __future__ import annotations

import argparse
from pathlib import Path

from _common import parser
from _content_common import (
    content_inputs,
    rebuild_combined,
    run_is_complete,
    task_experiment,
    write_summary,
)
from pi05_robustness.config import ROOT
from pi05_robustness.evaluation import run_evaluation


CONDITIONS = ("standard", "target_shift", "layout_shift")


def main() -> None:
    p = parser("Compare Standard, Target-shift, and Layout-shift")
    p.add_argument("--condition", choices=CONDITIONS, required=True)
    p.add_argument("--task-ids", nargs="+", type=int)
    p.add_argument("--episodes", type=int)
    p.add_argument("--device", default="cuda")
    p.add_argument("--output", type=Path, default=ROOT / "outputs/layout_ablation",
                   help="Result folder; use a new folder when changing evaluation settings.")
    p.add_argument("--save-successes", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--save-failures", action=argparse.BooleanOptionalAction, default=True)
    args = p.parse_args()
    experiment, content, positions, tasks = content_inputs(args.config)
    task_ids = args.task_ids or [int(value) for value in content["layout_task_ids"]]
    episodes = args.episodes or int(content["layout_episodes"])
    output = args.output
    if not output.is_absolute():
        output = ROOT / output
    for task_id in task_ids:
        if task_id not in tasks:
            p.error(f"unknown task ID {task_id}; use 0..9")
        run_name = f"task_{task_id:02d}_{args.condition}_episodes.csv"
        if run_is_complete(output / "runs" / run_name, episodes):
            print(f"[resume] keeping completed run: {run_name}")
            continue
        run_evaluation(
            task_experiment(experiment, tasks[task_id]),
            positions,
            checkpoint=content["checkpoint"],
            model_name="base",
            condition=args.condition,
            episodes=episodes,
            output_dir=output,
            device=args.device,
            manifest_namespace=f"task_{task_id:02d}",
            video_namespace=f"task_{task_id:02d}",
            metrics_filename=f"runs/{run_name}",
            save_successes=args.save_successes,
            save_failures=args.save_failures,
            strict_positions=True,
            save_initial_frames=True,
            task_id_label=task_id,
        )
    frame = rebuild_combined(output)
    write_summary(frame, output / "summary.csv", ["task_id", "command", "condition"])
    print(output / "episodes.csv")
    print(output / "summary.csv")


if __name__ == "__main__":
    main()
