#!/usr/bin/env python
from __future__ import annotations

import argparse

import pandas as pd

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


def main() -> None:
    p = parser("Measure the success/replanning trade-off of n_action_steps")
    p.add_argument("--n-action-steps", nargs="+", type=int)
    p.add_argument("--condition", nargs="+", choices=["standard", "layout_shift"], default=["standard", "layout_shift"])
    p.add_argument("--task-ids", nargs="+", type=int)
    p.add_argument("--episodes", type=int)
    p.add_argument("--device", default="cuda")
    p.add_argument("--save-successes", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--save-failures", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--video-episodes-per-run", type=int, default=1)
    args = p.parse_args()
    experiment, content, positions, tasks = content_inputs(args.config)
    values = args.n_action_steps or [int(value) for value in content["action_step_values"]]
    task_ids = args.task_ids or [int(value) for value in content["layout_task_ids"]]
    episodes = args.episodes or int(content["layout_episodes"])
    output = ROOT / "outputs/action_steps"
    shared_manifests = ROOT / "outputs/layout_ablation/state_manifests"
    for value in values:
        for condition in args.condition:
            for task_id in task_ids:
                if task_id not in tasks:
                    p.error(f"unknown task ID {task_id}; use 0..9")
                run_name = f"nsteps_{value:02d}_task_{task_id:02d}_{condition}_episodes.csv"
                run_path = output / "runs" / run_name
                if run_is_complete(run_path, episodes):
                    print(f"[resume] keeping completed run: {run_name}")
                    continue
                if value == int(content["checkpoint_n_action_steps"]):
                    source = (
                        ROOT / "outputs/layout_ablation/runs"
                        / f"task_{task_id:02d}_{condition}_episodes.csv"
                    )
                    if run_is_complete(source, episodes):
                        reused = pd.read_csv(source)
                        reused["model"] = f"nsteps_{value:02d}"
                        reused["n_action_steps"] = value
                        run_path.parent.mkdir(parents=True, exist_ok=True)
                        reused.to_csv(run_path, index=False)
                        print(f"[reuse] checkpoint-default run from {source}: {run_name}")
                        continue
                run_evaluation(
                    task_experiment(experiment, tasks[task_id]),
                    positions,
                    checkpoint=content["checkpoint"],
                    model_name=f"nsteps_{value:02d}",
                    condition=condition,
                    episodes=episodes,
                    output_dir=output,
                    device=args.device,
                    n_action_steps=value,
                    manifest_namespace=f"task_{task_id:02d}",
                    manifest_root=shared_manifests,
                    video_namespace=f"nsteps_{value:02d}/task_{task_id:02d}",
                    metrics_filename=f"runs/{run_name}",
                    save_successes=args.save_successes,
                    save_failures=args.save_failures,
                    save_first_n=max(0, args.video_episodes_per_run),
                    strict_positions=True,
                    save_initial_frames=False,
                    task_id_label=task_id,
                )
    frame = rebuild_combined(output)
    write_summary(
        frame,
        output / "summary.csv",
        ["n_action_steps", "task_id", "command", "condition"],
    )
    print(output / "episodes.csv")
    print(output / "summary.csv")


if __name__ == "__main__":
    main()
