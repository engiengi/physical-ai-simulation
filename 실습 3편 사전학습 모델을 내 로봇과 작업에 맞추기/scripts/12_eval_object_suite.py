#!/usr/bin/env python
from __future__ import annotations

import argparse

from _common import parser
from _content_common import content_inputs, rebuild_combined, task_experiment, write_summary
from pi05_robustness.config import ROOT
from pi05_robustness.evaluation import run_evaluation


def main() -> None:
    p = parser("Evaluate π0.5 on the ten canonical LIBERO-Object tasks")
    p.add_argument("--task-ids", nargs="+", type=int, default=list(range(10)))
    p.add_argument("--episodes", type=int)
    p.add_argument("--device", default="cuda")
    p.add_argument("--save-successes", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--save-failures", action=argparse.BooleanOptionalAction, default=True)
    args = p.parse_args()
    experiment, content, positions, tasks = content_inputs(args.config)
    episodes = args.episodes or int(content["object_suite_episodes"])
    output = ROOT / "outputs/object_suite"
    for task_id in args.task_ids:
        if task_id not in tasks:
            p.error(f"unknown task ID {task_id}; use 0..9")
        task = tasks[task_id]
        run_evaluation(
            task_experiment(experiment, task),
            positions,
            checkpoint=content["checkpoint"],
            model_name="base",
            condition="standard",
            episodes=episodes,
            output_dir=output,
            device=args.device,
            manifest_namespace=f"task_{task_id:02d}",
            video_namespace=f"{task_id:02d}",
            metrics_filename=f"runs/task_{task_id:02d}_episodes.csv",
            save_successes=args.save_successes,
            save_failures=args.save_failures,
            strict_positions=True,
            save_initial_frames=True,
            task_id_label=task_id,
        )
    frame = rebuild_combined(output)
    write_summary(frame, output / "task_summary.csv", ["task_id", "command"])
    print(output / "episodes.csv")
    print(output / "task_summary.csv")


if __name__ == "__main__":
    main()
