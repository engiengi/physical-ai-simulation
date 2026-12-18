#!/usr/bin/env python
from __future__ import annotations

from _common import configs, parser, run_logger


def main():
    argument_parser = parser("List tasks and resolve the configured task")
    argument_parser.add_argument(
        "--all",
        action="store_true",
        help="Also print every LIBERO-plus perturbation task (thousands of rows).",
    )
    argument_parser.add_argument("--objects", action="store_true",
                                 help="List the ten course task IDs accepted by interactive --task-id")
    args = argument_parser.parse_args()
    config, _ = configs(args)
    with run_logger("task_listing", args) as log:
        if args.objects:
            from _content_common import content_inputs
            _, _, _, tasks = content_inputs(args.config)
            for task_id, task in sorted(tasks.items()):
                print(f"--task-id {task_id}: {task['command']}")
                log.event("course_task_discovered", task_id=task_id, command=task["command"])
            return
        from pi05_robustness.envs.libero_env import resolve_task

        suite, resolved_task_id = resolve_task(
            config["suite"], config["task_query"], config.get("task_id")
        )
        for task_id in range(suite.n_tasks):
            task = suite.get_task(task_id)
            selected = task_id == resolved_task_id
            marker = "*" if selected else " "
            if selected or args.all:
                print(f"{marker} {task_id:3d}: {task.language} [{task.name}]")
            log.event(
                "task_discovered",
                task_id=task_id,
                name=task.name,
                language=task.language,
                selected=selected,
            )


if __name__ == "__main__":
    main()
