#!/usr/bin/env python3
"""Run a LIBERO-based LeRobot ACT vs Diffusion Policy comparison."""

from __future__ import annotations

from pathlib import Path as _RunPath
import sys as _run_sys
_run_sys.path.insert(0, str(next(p for p in _RunPath(__file__).resolve().parents if (p / "course_runs.py").is_file())))
from course_runs import new_output, latest_output


import argparse
import csv
import hashlib
import importlib
import importlib.util
import json
import os
import platform
import shutil
import shlex
import subprocess
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path
from typing import Any

try:
    import yaml
except ImportError as exc:  # pragma: no cover - intentionally user-facing
    raise SystemExit("PyYAML is required. Install it with: pip install pyyaml") from exc


ROOT = Path(__file__).resolve().parent
DEFAULT_CONFIG = ROOT / "config.yaml"
LEGACY_POLICY_CONFIG_KEYS = ("pretrained_revision",)


def load_config(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise SystemExit(f"Config file not found: {path}")
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise SystemExit(f"Config file is empty or invalid: {path}")
    return data


def project_path(config: dict[str, Any], *parts: str) -> Path:
    return ROOT.joinpath(*parts)


def dataset_load_kwargs(config: dict[str, Any]) -> dict[str, Any]:
    root = config["dataset"].get("root")
    if root is None:
        return {}
    path = Path(root).expanduser()
    path = project_path(config, str(path)).resolve()
    if not (path / "meta/info.json").is_file():
        raise SystemExit("dataset.root must contain the existing meta/info.json")
    return {"root": path}


def output_root(config: dict[str, Any]) -> Path:
    return project_path(config, config["project"]["output_dir"])


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def prepare_libero_config(config: dict[str, Any]) -> None:
    """Avoid LIBERO's first-import prompt and keep lesson environments separate."""
    directory = Path(os.environ.setdefault(
        "LIBERO_CONFIG_PATH", str(output_root(config) / "runtime" / "libero_config")
    ))
    destination = directory / "config.yaml"
    if destination.exists():
        return  # An explicitly configured reader environment belongs to the reader.
    spec = importlib.util.find_spec("libero")
    if spec is None or not spec.submodule_search_locations:
        raise SystemExit("LIBERO is missing; install lerobot[libero]==0.4.4 first.")
    root = Path(next(iter(spec.submodule_search_locations))) / "libero"
    if not (root / "bddl_files").is_dir() or not (root / "init_files").is_dir():
        raise SystemExit(f"LIBERO benchmark files are missing under {root}")
    paths = {
        "benchmark_root": str(root), "bddl_files": str(root / "bddl_files"),
        "init_states": str(root / "init_files"), "assets": str(root / "assets"),
        "datasets": str(output_root(config) / "datasets"),
    }
    ensure_dir(directory)
    with destination.open("x", encoding="utf-8") as stream:
        yaml.safe_dump(paths, stream)
    print(f"Prepared LIBERO config: {destination}")


def timestamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def run_command(cmd: list[str], env: dict[str, str] | None = None, log_path: Path | None = None) -> None:
    printable = shlex.join(cmd)
    print(f"\n$ {printable}\n")
    start = time.time()
    if log_path is not None:
        ensure_dir(log_path.parent)
        with log_path.open("w", encoding="utf-8") as log:
            log.write(f"$ {printable}\n\n")
            proc = subprocess.run(cmd, cwd=ROOT, env=env, text=True, stdout=log, stderr=subprocess.STDOUT)
    else:
        proc = subprocess.run(cmd, cwd=ROOT, env=env, text=True)
    elapsed = time.time() - start
    if proc.returncode != 0:
        message = f"Command failed with exit code {proc.returncode}: {printable}"
        if log_path is not None:
            message += f"\nLog: {log_path}"
        raise SystemExit(message)
    print(f"Completed in {elapsed:.1f}s")


def find_executable(name: str) -> str | None:
    path = shutil.which(name)
    if path is not None:
        return path

    venv_candidate = Path(sys.executable).parent / name
    if venv_candidate.exists() and os.access(venv_candidate, os.X_OK):
        return str(venv_candidate)
    return None


def require_executable(name: str) -> str:
    path = find_executable(name)
    if path is None:
        raise SystemExit(f"Required executable not found: {name}")
    return path


def env_for_sim(config: dict[str, Any], visible: bool) -> dict[str, str]:
    env = os.environ.copy()
    backend = (
        config["environment"]["visible_render_backend"]
        if visible
        else config["environment"]["headless_render_backend"]
    )
    env["MUJOCO_GL"] = backend
    env["PYTHONUNBUFFERED"] = "1"
    return env


def task_ids_arg(config: dict[str, Any]) -> str | None:
    ids = config["environment"].get("task_ids")
    if ids is None:
        return None
    return json.dumps(ids)


def rollout_task_ids(config: dict[str, Any]) -> list[int]:
    ids = config["environment"].get("task_ids")
    if ids is None:
        return [0]
    return [int(item) for item in ids]


def load_episode_indices(path: Path) -> list[int]:
    if not path.exists():
        raise SystemExit(
            f"Episode file not found: {path}\n"
            "Run `python run_experiment.py prepare-target-episodes` or "
            "`python run_experiment.py prepare-suite-episodes` first."
        )

    data = json.loads(path.read_text(encoding="utf-8"))
    episodes = data.get("episodes") if isinstance(data, dict) else data
    if not isinstance(episodes, list):
        raise SystemExit(f"Episode file must contain a list of episode indices: {path}")
    if not episodes or any(type(e) is not int or e < 0 for e in episodes) or len(set(episodes)) != len(episodes):
        raise SystemExit("Episode indices must be unique non-negative integers and nonempty")
    if isinstance(data, dict) and set(episodes) & set(data.get("holdout_episodes", [])):
        raise SystemExit("Training and held-out demonstrations overlap")
    return episodes


def selected_episodes(config: dict[str, Any], policy_name: str | None = None) -> list[int] | None:
    policy = config["policies"].get(policy_name, {}) if policy_name is not None else {}

    episodes_file = policy.get("episodes_file")
    if episodes_file:
        return load_episode_indices(project_path(config, episodes_file))

    explicit_episodes = policy.get("episodes") or config["dataset"].get("episodes")
    if explicit_episodes is not None:
        return [int(episode) for episode in explicit_episodes]

    value = config["dataset"].get("num_episodes", "all")
    if value is None or str(value).lower() in {"all", "full", "none"}:
        return None
    num_episodes = int(value)
    if num_episodes <= 0:
        return None
    return list(range(num_episodes))


def episodes_arg(config: dict[str, Any], policy_name: str | None = None) -> str | None:
    episodes = selected_episodes(config, policy_name=policy_name)
    return json.dumps(episodes) if episodes is not None else None


def row_get(row: Any, key: str, default: Any = None) -> Any:
    if isinstance(row, dict):
        return row.get(key, default)
    return getattr(row, key, default)


def row_tasks(row: Any) -> list[str]:
    tasks = row_get(row, "tasks", [])
    if tasks is None:
        return []
    if isinstance(tasks, str):
        return [tasks]
    return [str(task) for task in tasks]


def row_length(row: Any) -> int:
    value = row_get(row, "length", 0)
    return int(value or 0)


def parse_task_ids(value: str | None, default: list[int] | None = None) -> list[int]:
    if value is None:
        return list(default or [])
    text = value.strip()
    if not text:
        return list(default or [])
    if text.startswith("["):
        parsed = json.loads(text)
        if not isinstance(parsed, list):
            raise SystemExit("--task-ids JSON value must be a list")
        return [int(item) for item in parsed]
    return [int(item.strip()) for item in text.split(",") if item.strip()]


def task_description_from_libero_task(task: Any) -> str:
    for attr in ["language", "description", "task_description", "problem_folder"]:
        value = getattr(task, attr, None)
        if isinstance(value, str) and value:
            return value
    if isinstance(task, dict):
        for key in ["language", "description", "task_description", "problem_folder"]:
            value = task.get(key)
            if isinstance(value, str) and value:
                return value
    return str(task)


def check(_: argparse.Namespace, config: dict[str, Any]) -> None:
    print(f"Python: {sys.version.split()[0]}")
    print(f"Platform: {platform.platform()}")

    for module_name in ["torch", "lerobot", "yaml"]:
        try:
            module = importlib.import_module(module_name)
            version = getattr(module, "__version__", "installed")
            print(f"{module_name}: {version}")
        except ImportError:
            print(f"{module_name}: not installed")

    try:
        import torch

        print(f"CUDA available: {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            print(f"CUDA device: {torch.cuda.get_device_name(0)}")
    except ImportError:
        print("CUDA available: unknown because torch is not installed")

    for executable in ["lerobot-info", "lerobot-train", "lerobot-eval"]:
        path = find_executable(executable)
        print(f"{executable}: {path or 'not found'}")

    print(f"Config loaded: {DEFAULT_CONFIG}")
    print(f"Environment: {config['environment']['env_type']} / {config['environment']['task_name']}")
    print(f"Dataset: {config['dataset']['repo_id']}")


def collect(_: argparse.Namespace, config: dict[str, Any]) -> None:
    """Prepare the LIBERO demonstration dataset and write a local manifest."""
    ensure_dir(output_root(config))
    dataset_dir = project_path(config, config["dataset"]["local_path"])
    ensure_dir(dataset_dir)

    try:
        from lerobot.datasets.lerobot_dataset import LeRobotDataset
    except ImportError as exc:
        raise SystemExit("LeRobotDataset import failed. Install LeRobot before collecting data.") from exc

    repo_id = config["dataset"]["repo_id"]
    print(f"Loading LeRobotDataset: {repo_id}")
    episodes = selected_episodes(config)
    dataset = LeRobotDataset(repo_id, episodes=episodes, **dataset_load_kwargs(config))

    manifest = {
        "repo_id": repo_id,
        "prepared_at": datetime.now().isoformat(timespec="seconds"),
        "local_path": str(dataset_dir),
        "requested_num_episodes": config["dataset"]["num_episodes"],
        "episodes": episodes if episodes is not None else "all",
        "num_frames": len(dataset),
        "meta": {},
    }

    for attr in ["fps", "features", "num_episodes", "repo_id"]:
        value = getattr(dataset, attr, None)
        if value is not None:
            manifest["meta"][attr] = str(value)

    manifest_path = dataset_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Dataset manifest written: {manifest_path}")
    print("The dataset is now available through the LeRobot cache and can be used by train commands.")


def inspect(args: argparse.Namespace, config: dict[str, Any]) -> None:
    repo_id = config["dataset"]["repo_id"]
    print(f"Inspecting dataset: {repo_id}")
    try:
        from lerobot.datasets.lerobot_dataset import LeRobotDataset

        if getattr(args, "episodes_file", None):
            episodes = load_episode_indices(project_path(config, str(args.episodes_file)))
        elif getattr(args, "policy", None):
            episodes = selected_episodes(config, policy_name=args.policy)
        else:
            episodes = selected_episodes(config)

        if getattr(args, "metadata_only", False):
            dataset = LeRobotDataset(repo_id, **dataset_load_kwargs(config))
            episodes_meta = getattr(dataset.meta, "episodes", None)
            if episodes_meta is None:
                raise SystemExit("Dataset metadata does not expose episode records.")
            selected_set = set(episodes) if episodes is not None else None
            rows = [
                row
                for row in episodes_meta
                if selected_set is None or int(row_get(row, "episode_index")) in selected_set
            ]
            print(f"Episodes selection: {len(rows) if selected_set is not None else 'all'}")
            print(f"Frames from metadata: {sum(row_length(row) for row in rows)}")
            print(f"Metadata episode records: {len(rows)}")
            task_counts: dict[str, int] = {}
            for row in rows:
                for task in row_tasks(row):
                    task_counts[task] = task_counts.get(task, 0) + 1
            if task_counts:
                print("Task counts:")
                for task, count in sorted(task_counts.items()):
                    print(f"  - {count}: {task}")
            return

        dataset = LeRobotDataset(repo_id, episodes=episodes, **dataset_load_kwargs(config))
        print(f"Episodes selection: {len(episodes) if episodes is not None else 'all'}")
        print(f"Frames: {len(dataset)}")
        for attr in ["num_episodes", "fps", "features"]:
            value = getattr(dataset, attr, None)
            if value is not None:
                print(f"{attr}: {value}")
        if len(dataset) > 0:
            sample = dataset[0]
            print("Sample keys:")
            for key, value in sample.items():
                shape = getattr(value, "shape", None)
                print(f"  - {key}: {type(value).__name__}{' ' + str(tuple(shape)) if shape is not None else ''}")
    except ImportError:
        dataset_dir = project_path(config, config["dataset"]["local_path"])
        print("LeRobotDataset import failed. Showing local files instead.")
        for path in sorted(dataset_dir.rglob("*")):
            if path.is_file():
                print(path.relative_to(ROOT))


def prepare_target_episodes(_: argparse.Namespace, config: dict[str, Any]) -> None:
    try:
        from lerobot.datasets.lerobot_dataset import LeRobotDataset
    except ImportError as exc:
        raise SystemExit("LeRobotDataset import failed. Install LeRobot before preparing target episodes.") from exc

    target_config = config["dataset"].get("target_task", {})
    task_text = target_config.get("task_text")
    if not task_text:
        raise SystemExit("dataset.target_task.task_text is required in config.yaml")

    repo_id = config["dataset"]["repo_id"]
    output_file = project_path(config, target_config.get("episodes_file", "results/datasets/target_task_episodes.json"))
    ensure_dir(output_file.parent)

    print(f"Loading dataset metadata: {repo_id}")
    dataset = LeRobotDataset(repo_id, **dataset_load_kwargs(config))
    episodes_meta = getattr(dataset.meta, "episodes", None)
    if episodes_meta is None:
        raise SystemExit("Dataset metadata does not expose episode records.")

    matched_episodes: list[int] = []
    matched_tasks: set[str] = set()
    for row in episodes_meta:
        tasks = row_tasks(row)
        if task_text in tasks:
            matched_episodes.append(int(row_get(row, "episode_index")))
            matched_tasks.update(tasks)

    if not matched_episodes:
        raise SystemExit(f"No episodes matched target task text: {task_text}")

    payload = {
        "repo_id": repo_id,
        "task_text": task_text,
        "episodes": matched_episodes,
        "num_episodes": len(matched_episodes),
        "matched_tasks": sorted(matched_tasks),
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "source": "lerobot_il_compare/run_experiment.py prepare-target-episodes",
    }
    output_file.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(f"Target task: {task_text}")
    print(f"Matched episodes: {len(matched_episodes)}")
    print(f"Episode file written: {output_file}")
    print("Training will use this file when a policy's episodes_file points to it.")


def prepare_suite_episodes(args: argparse.Namespace, config: dict[str, Any]) -> None:
    try:
        from libero.libero import benchmark
        from lerobot.datasets.lerobot_dataset import LeRobotDataset
    except ImportError as exc:
        raise SystemExit("LIBERO and LeRobotDataset imports failed. Install LeRobot with LIBERO support first.") from exc

    suite_name = args.suite or config["environment"]["task_name"]
    default_task_ids = [int(item) for item in config["environment"].get("task_ids", [])]
    task_ids = parse_task_ids(args.task_ids, default=default_task_ids)
    if not task_ids:
        raise SystemExit("No task ids were provided. Use --task-ids or set environment.task_ids in config.yaml.")

    suites = benchmark.get_benchmark_dict()
    if suite_name not in suites:
        available = ", ".join(sorted(suites.keys()))
        raise SystemExit(f"Unknown LIBERO suite: {suite_name}. Available suites: {available}")

    suite = suites[suite_name]()
    task_texts_by_id: dict[int, str] = {}
    for task_id in task_ids:
        if task_id < 0 or task_id >= len(suite.tasks):
            raise SystemExit(f"task_id {task_id} is out of range for {suite_name}. Total tasks: {len(suite.tasks)}")
        task_texts_by_id[task_id] = task_description_from_libero_task(suite.tasks[task_id])

    target_text_to_id = {text: task_id for task_id, text in task_texts_by_id.items()}
    repo_id = config["dataset"]["repo_id"]
    default_output = config["dataset"].get(
        "suite_episodes_file",
        f"results/datasets/{suite_name}/{suite_name}_task_episodes.json",
    )
    output_file = project_path(
        config,
        args.output or default_output,
    )
    ensure_dir(output_file.parent)

    print(f"Loading dataset metadata: {repo_id}")
    dataset = LeRobotDataset(repo_id, **dataset_load_kwargs(config))
    episodes_meta = getattr(dataset.meta, "episodes", None)
    if episodes_meta is None:
        raise SystemExit("Dataset metadata does not expose episode records.")

    matched_episodes: list[int] = []
    episode_lengths: dict[int, int] = {}
    per_task: dict[str, dict[str, Any]] = {
        str(task_id): {"task_text": text, "episodes": [], "num_episodes": 0, "num_frames": 0}
        for task_id, text in task_texts_by_id.items()
    }
    unmatched_seen: set[str] = set()

    for row in episodes_meta:
        episode_index = int(row_get(row, "episode_index"))
        row_task_texts = row_tasks(row)
        matched_task_ids = []
        for text in row_task_texts:
            task_id = target_text_to_id.get(text)
            if task_id is None:
                unmatched_seen.add(text)
                continue
            matched_task_ids.append(task_id)

        if not matched_task_ids:
            continue

        matched_episodes.append(episode_index)
        episode_lengths[episode_index] = row_length(row)
        for task_id in sorted(set(matched_task_ids)):
            entry = per_task[str(task_id)]
            entry["episodes"].append(episode_index)
            entry["num_episodes"] = len(entry["episodes"])
            entry["num_frames"] += row_length(row)

    matched_episodes = sorted(set(matched_episodes))
    if not matched_episodes:
        task_texts = "\n".join(f"  - {task_id}: {text}" for task_id, text in task_texts_by_id.items())
        raise SystemExit(f"No episodes matched suite task texts:\n{task_texts}")

    payload = {
        "repo_id": repo_id,
        "suite": suite_name,
        "task_ids": task_ids,
        "task_texts": task_texts_by_id,
        "episodes": matched_episodes,
        "num_episodes": len(matched_episodes),
        "num_frames": sum(episode_lengths[episode] for episode in matched_episodes),
        "per_task": per_task,
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "source": "lerobot_il_compare/run_experiment.py prepare-suite-episodes",
    }
    output_file.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(f"Suite: {suite_name}")
    print(f"Task ids: {task_ids}")
    print(f"Matched episodes: {len(matched_episodes)}")
    print(f"Matched frames: {payload['num_frames']}")
    for task_id in task_ids:
        entry = per_task[str(task_id)]
        print(f"  task {task_id}: {entry['num_episodes']} episodes, {entry['num_frames']} frames | {entry['task_text']}")
    print(f"Episode file written: {output_file}")
    if unmatched_seen:
        print(f"Non-target task texts observed in dataset metadata: {len(unmatched_seen)}")


def sim(args: argparse.Namespace, config: dict[str, Any]) -> None:
    """Run a visible LIBERO simulation check by rendering frames to video."""
    os.environ["MUJOCO_GL"] = config["environment"]["headless_render_backend"]
    try:
        import imageio.v2 as imageio
        import numpy as np
        from libero.libero import benchmark
        from lerobot.envs.libero import LiberoEnv, get_libero_dummy_action
    except ImportError as exc:
        raise SystemExit("LIBERO simulation dependencies are not available in this environment.") from exc

    suite_name = args.task or config["environment"]["task_name"]
    task_id = args.task_id
    if task_id is None:
        task_ids = config["environment"].get("task_ids") or [0]
        task_id = int(task_ids[0])

    steps = args.steps or int(config["simulation"]["steps"])
    fps = int(config["simulation"]["fps"])
    out_dir = project_path(config, config["simulation"]["output_dir"])
    ensure_dir(out_dir)
    video_path = out_dir / f"{suite_name}_task{task_id}_{timestamp()}.mp4"

    suites = benchmark.get_benchmark_dict()
    if suite_name not in suites:
        available = ", ".join(sorted(suites.keys()))
        raise SystemExit(f"Unknown LIBERO suite: {suite_name}. Available suites: {available}")

    suite = suites[suite_name]()
    if task_id < 0 or task_id >= len(suite.tasks):
        raise SystemExit(f"task_id {task_id} is out of range for {suite_name}. Total tasks: {len(suite.tasks)}")

    env = LiberoEnv(
        task_suite=suite,
        task_id=task_id,
        task_suite_name=suite_name,
        control_mode=config["environment"].get("control_mode", "relative"),
        obs_type="pixels_agent_pos",
        init_states=True,
    )

    print(f"LIBERO suite: {suite_name}")
    print(f"Task id: {task_id}")
    print(f"Task name: {env.task}")
    print(f"Instruction: {env.task_description}")
    print(f"Saving simulation video: {video_path}")

    try:
        env.reset(seed=config["project"]["seed"])
        action = np.asarray(get_libero_dummy_action(), dtype=np.float32)
        with imageio.get_writer(video_path, fps=fps, codec="libx264", quality=8) as writer:
            for step_idx in range(steps):
                frame = env.render()
                writer.append_data(frame)
                if args.action_mode == "random":
                    action = env.action_space.sample()
                    action[-1] = -1.0
                _, _, terminated, _, info = env.step(action)
                if step_idx % 30 == 0:
                    print(f"step={step_idx:04d} success={info.get('is_success', False)}")
                if terminated:
                    print(f"Episode terminated at step {step_idx}: {info}")
                    break
    finally:
        env.close()

    print(f"Simulation video saved: {video_path}")

    play = args.play or bool(config["simulation"].get("play_after_save", False))
    if play:
        player = config["rollout"].get("video_player", "ffplay")
        run_command([require_executable(player), "-autoexit", str(video_path)])


def build_train_command(policy_name: str, config: dict[str, Any]) -> tuple[list[str], Path]:
    require_executable("lerobot-train")
    if policy_name not in config["policies"]:
        available = ", ".join(sorted(config["policies"]))
        raise SystemExit(f"Unknown policy: {policy_name}. Available policies: {available}")
    policy = config["policies"][policy_name]
    steps = int(policy.get("steps", config["training"]["steps"]))
    save_freq = int(policy.get("save_freq", config["training"]["save_freq"]))
    out_dir = project_path(config, policy["output_dir"])
    out_dir = new_output(out_dir, create=False)
    logs_dir = output_root(config) / "logs"
    ensure_dir(logs_dir)
    log_path = new_output(logs_dir / f'train_{policy_name}_{timestamp()}.log',directory=False)

    # LeRobot 0.6 names simulator evaluation separately from validation loss.
    from dataclasses import fields
    from lerobot.configs.train import TrainPipelineConfig
    train_fields = {field.name for field in fields(TrainPipelineConfig)}
    eval_frequency_arg = "env_eval_freq" if "env_eval_freq" in train_fields else "eval_freq"

    cmd = [
        require_executable("lerobot-train"),
        f"--policy.type={policy['policy_type']}",
        f"--policy.repo_id={policy['repo_id']}",
        f"--dataset.repo_id={config['dataset']['repo_id']}",
        f"--env.type={config['environment']['env_type']}",
        f"--env.task={config['environment']['task_name']}",
        f"--output_dir={out_dir}",
        f"--steps={steps}",
        f"--batch_size={config['training']['batch_size']}",
        f"--policy.device={config['training']['device']}",
        "--policy.push_to_hub=false",
        "--wandb.enable=false",
        f"--eval.batch_size={config['rollout']['batch_size']}",
        f"--eval.n_episodes={config['training']['eval_episodes']}",
        f"--{eval_frequency_arg}={config['training']['eval_freq']}",
        f"--save_freq={save_freq}",
        f"--seed={config['project']['seed']}",
    ]
    local_dataset = dataset_load_kwargs(config)
    if local_dataset:
        cmd.append(f"--dataset.root={local_dataset['root']}")
    selected = episodes_arg(config, policy_name=policy_name)
    if selected is not None:
        cmd.append(f"--dataset.episodes={selected}")
    task_ids = task_ids_arg(config)
    if task_ids:
        cmd.append(f"--env.task_ids={task_ids}")
    control_mode = config["environment"].get("control_mode")
    if control_mode:
        cmd.append(f"--env.control_mode={control_mode}")
    observation_height = config["environment"].get("observation_height")
    if observation_height:
        cmd.append(f"--env.observation_height={observation_height}")
    observation_width = config["environment"].get("observation_width")
    if observation_width:
        cmd.append(f"--env.observation_width={observation_width}")
    return cmd, log_path


def train(args: argparse.Namespace, config: dict[str, Any]) -> None:
    cmd, log_path = build_train_command(args.policy, config)
    minutes = config["training"].get("max_minutes")
    if minutes is not None:
        if not isinstance(minutes, (int, float)) or not 0 < minutes <= 1440:
            raise ValueError("training.max_minutes must be in (0,1440]")
        cmd = ["timeout", "--signal=TERM", "--kill-after=60s", f"{minutes}m", *cmd]
    run_command(cmd, env=env_for_sim(config, visible=False), log_path=log_path)
    print(f"Training log: {log_path}")


def step_identifier(step: int, total_steps: int) -> str:
    num_digits = max(6, len(str(total_steps)))
    return f"{step:0{num_digits}d}"


def checkpoint_candidates(policy_name: str, stage: str, config: dict[str, Any]) -> list[Path]:
    if policy_name not in config["policies"]:
        available = ", ".join(sorted(config["policies"]))
        raise SystemExit(f"Unknown policy: {policy_name}. Available policies: {available}")
    policy = config["policies"][policy_name]
    train_dir = latest_output(project_path(config, policy["output_dir"]))
    total_steps = int(policy.get("steps", config["training"]["steps"]))
    checkpoints_dir = train_dir / "checkpoints"

    if stage == "final":
        final_step = int(policy.get("final_step", config["rollout"].get("final_step", total_steps)))
        final_id = step_identifier(final_step, total_steps)
        return [
            checkpoints_dir / "last" / "pretrained_model",
            checkpoints_dir / final_id / "pretrained_model",
            checkpoints_dir / "last",
            checkpoints_dir / final_id,
        ]

    mid_step = int(policy.get("mid_step", config["rollout"]["mid_step"]))
    mid_id = step_identifier(mid_step, total_steps)
    return [
        checkpoints_dir / mid_id / "pretrained_model",
        checkpoints_dir / mid_id,
    ]


def checkpoint_for(policy_name: str, stage: str, config: dict[str, Any], override: Path | None = None) -> Path:
    if override is not None:
        return override if override.is_absolute() else project_path(config, str(override))

    candidates = checkpoint_candidates(policy_name, stage, config)
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[0]


def link_or_copy_checkpoint_item(src: Path, dst: Path) -> None:
    if dst.exists() or dst.is_symlink():
        if dst.is_symlink() and dst.resolve() == src.resolve():
            return
        if dst.is_dir() and not dst.is_symlink():
            shutil.rmtree(dst)
        else:
            dst.unlink()

    try:
        dst.symlink_to(src.resolve(), target_is_directory=src.is_dir())
    except OSError:
        if src.is_dir():
            shutil.copytree(src, dst)
        else:
            shutil.copy2(src, dst)


def policy_checkpoint_for_lerobot_eval(checkpoint: Path, config: dict[str, Any]) -> Path:
    config_path = checkpoint / "config.json"
    if not config_path.exists():
        return checkpoint

    policy_config = json.loads(config_path.read_text(encoding="utf-8"))
    stripped_keys = [key for key in LEGACY_POLICY_CONFIG_KEYS if key in policy_config]
    if not stripped_keys:
        return checkpoint

    digest = hashlib.sha1(str(checkpoint.resolve()).encode("utf-8")).hexdigest()[:12]
    compat_dir = output_root(config) / "compat_checkpoints" / f"{checkpoint.name}_{digest}"
    ensure_dir(compat_dir)

    sanitized_config = dict(policy_config)
    for key in LEGACY_POLICY_CONFIG_KEYS:
        sanitized_config.pop(key, None)
    (compat_dir / "config.json").write_text(json.dumps(sanitized_config, indent=2) + "\n", encoding="utf-8")

    for item in checkpoint.iterdir():
        if item.name == "config.json":
            continue
        link_or_copy_checkpoint_item(item, compat_dir / item.name)

    print(
        "Prepared LeRobot eval-compatible policy config: "
        f"{compat_dir} (removed: {', '.join(stripped_keys)})"
    )
    return compat_dir


def rollout_output_dir(policy_name: str, stage: str, config: dict[str, Any]) -> Path:
    key = f"{policy_name}_{stage}_output_dir"
    if key in config["rollout"]:
        return project_path(config, config["rollout"][key])
    return output_root(config) / f"rollout_{policy_name}_{stage}"


def build_rollout_command(
    policy_name: str,
    stage: str,
    config: dict[str, Any],
    checkpoint_override: Path | None = None,
) -> tuple[list[str], Path]:
    require_executable("lerobot-eval")
    checkpoint = checkpoint_for(policy_name, stage, config, checkpoint_override)
    eval_checkpoint = policy_checkpoint_for_lerobot_eval(checkpoint, config)
    output_dir = new_output(rollout_output_dir(policy_name, stage, config))
    log_path = output_dir / f"rollout_{stage}_{timestamp()}.log"

    cmd = [
        require_executable("lerobot-eval"),
        f"--output_dir={output_dir}",
        f"--policy.path={eval_checkpoint}",
        f"--env.type={config['environment']['env_type']}",
        f"--env.task={config['environment']['task_name']}",
        f"--eval.batch_size={config['rollout']['batch_size']}",
        f"--eval.n_episodes={config['rollout']['num_trials']}",
        f"--env.max_parallel_tasks={config['environment']['max_parallel_tasks']}",
    ]
    task_ids = task_ids_arg(config)
    if task_ids:
        cmd.append(f"--env.task_ids={task_ids}")
    control_mode = config["environment"].get("control_mode")
    if control_mode:
        cmd.append(f"--env.control_mode={control_mode}")
    observation_height = config["environment"].get("observation_height")
    if observation_height:
        cmd.append(f"--env.observation_height={observation_height}")
    observation_width = config["environment"].get("observation_width")
    if observation_width:
        cmd.append(f"--env.observation_width={observation_width}")
    return cmd, log_path


def resolve_diagnostic_output_dir(args: argparse.Namespace, config: dict[str, Any]) -> Path:
    if args.diagnostic_output_dir:
        return project_path(config, args.diagnostic_output_dir)
    return output_root(config) / f"diagnostics_{args.policy}_{args.stage}"


def image_from_observation(observation: dict[str, Any], camera_key: str) -> Any:
    pixels = observation.get("pixels", {})
    if not isinstance(pixels, dict):
        raise KeyError("Observation does not contain a pixels dictionary")
    if camera_key not in pixels:
        available = ", ".join(sorted(str(key) for key in pixels.keys()))
        raise KeyError(f"Camera key '{camera_key}' not found in observation. Available: {available}")
    return pixels[camera_key]


def rotate_frame_180(frame: Any) -> Any:
    return frame[::-1, ::-1].copy()


def maybe_rotate_diagnostic_frame(frame: Any, camera: str, mode: str) -> Any:
    if mode == "both" or mode == camera:
        return rotate_frame_180(frame)
    return frame


def add_batch_dim_to_nested_robot_state(observation: dict[str, Any]) -> dict[str, Any]:
    def add_batch(value: Any) -> Any:
        if isinstance(value, dict):
            return {key: add_batch(item) for key, item in value.items()}
        if hasattr(value, "dim") and callable(value.dim) and value.dim() > 0:
            return value.unsqueeze(0)
        return value

    key = "observation.robot_state"
    if key in observation:
        observation = observation.copy()
        observation[key] = add_batch(observation[key])
    return observation


def write_action_plot(csv_path: Path, png_path: Path) -> None:
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return

    steps: list[int] = []
    columns: list[list[float]] = []
    with csv_path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        action_fields = [field for field in (reader.fieldnames or []) if field.startswith("action_")]
        columns = [[] for _ in action_fields]
        for row in reader:
            steps.append(int(row["frame_index"]))
            for idx, field in enumerate(action_fields):
                columns[idx].append(float(row[field]))

    if not steps or not columns:
        return

    fig, ax = plt.subplots(figsize=(10, 5))
    for idx, values in enumerate(columns):
        ax.plot(steps, values, label=f"a{idx}", linewidth=1.2)
    ax.set_xlabel("frame index")
    ax.set_ylabel("action value")
    ax.set_title("Policy action trajectory")
    ax.grid(True, alpha=0.25)
    ax.legend(ncol=4, fontsize=8)
    fig.tight_layout()
    fig.savefig(png_path, dpi=140)
    plt.close(fig)


def load_policy_config_for_diagnostics(checkpoint: Path, pretrained_config_cls: Any) -> Any:
    try:
        policy_cfg = pretrained_config_cls.from_pretrained(checkpoint)
    except Exception:
        config_path = checkpoint / "config.json"
        if not config_path.exists():
            raise
        config = json.loads(config_path.read_text(encoding="utf-8"))
        for legacy_key in LEGACY_POLICY_CONFIG_KEYS:
            config.pop(legacy_key, None)
        with tempfile.TemporaryDirectory(prefix="lerobot_policy_config_") as tmp_dir:
            tmp_path = Path(tmp_dir)
            (tmp_path / "config.json").write_text(json.dumps(config), encoding="utf-8")
            policy_cfg = pretrained_config_cls.from_pretrained(tmp_path)
    policy_cfg.pretrained_path = checkpoint
    return policy_cfg


def run_diagnostic_rollouts(args: argparse.Namespace, config: dict[str, Any], checkpoint: Path) -> None:
    try:
        import imageio.v2 as imageio
        import numpy as np
        import torch
        from lerobot.configs.policies import PreTrainedConfig
        from lerobot.envs.configs import LiberoEnv as LiberoEnvConfig
        from lerobot.envs.factory import make_env_pre_post_processors
        from lerobot.envs.libero import LiberoEnv as RuntimeLiberoEnv
        from lerobot.envs.utils import preprocess_observation
        from lerobot.policies.factory import make_policy, make_pre_post_processors
        from lerobot.utils.constants import ACTION
        from lerobot.utils.random_utils import set_seed
    except ImportError as exc:
        raise SystemExit("Diagnostic rollout requires LeRobot, torch, numpy, and imageio in LeRobot_env.") from exc

    try:
        from libero.libero import benchmark
    except ImportError as exc:
        raise SystemExit("Diagnostic rollout requires the LIBERO package installed in LeRobot_env.") from exc

    suite_name = config["environment"]["task_name"]
    suites = benchmark.get_benchmark_dict()
    if suite_name not in suites:
        raise SystemExit(f"LIBERO suite not found: {suite_name}")
    suite = suites[suite_name]()

    task_ids = parse_task_ids(args.diagnostic_task_ids, default=rollout_task_ids(config))
    trials = int(args.diagnostic_trials)
    if trials <= 0:
        raise SystemExit("--diagnostic-trials must be positive")

    out_dir = new_output(resolve_diagnostic_output_dir(args, config))

    policy_cfg = load_policy_config_for_diagnostics(checkpoint, PreTrainedConfig)
    device = str(getattr(policy_cfg, "device", config["training"].get("device", "cpu")))
    env_cfg = LiberoEnvConfig(
        task=suite_name,
        task_ids=task_ids,
        observation_height=int(config["environment"].get("observation_height", 256)),
        observation_width=int(config["environment"].get("observation_width", 256)),
        control_mode=str(config["environment"].get("control_mode", "relative")),
    )

    set_seed(int(config["project"].get("seed", 42)))
    policy = make_policy(cfg=policy_cfg, env_cfg=env_cfg)
    policy.eval()

    preprocessor_overrides = {
        "device_processor": {"device": device},
        "rename_observations_processor": {"rename_map": {}},
    }
    preprocessor, postprocessor = make_pre_post_processors(
        policy_cfg=policy_cfg,
        pretrained_path=checkpoint,
        preprocessor_overrides=preprocessor_overrides,
    )
    env_preprocessor, env_postprocessor = make_env_pre_post_processors(env_cfg=env_cfg, policy_cfg=policy_cfg)

    fps = int(args.diagnostic_fps or config.get("simulation", {}).get("fps", 30))
    max_steps_override = args.diagnostic_max_steps
    rotate_mode = args.diagnostic_rotate_180
    manifest_rows: list[dict[str, Any]] = []

    for task_id in task_ids:
        if task_id < 0 or task_id >= len(suite.tasks):
            raise SystemExit(f"Task id {task_id} is outside suite range 0..{len(suite.tasks) - 1}")

        for trial in range(trials):
            trial_dir = out_dir / f"task_{task_id:02d}" / f"trial_{trial:02d}"
            ensure_dir(trial_dir)

            env = RuntimeLiberoEnv(
                task_suite=suite,
                task_id=task_id,
                task_suite_name=suite_name,
                camera_name="agentview_image,robot0_eye_in_hand_image",
                obs_type="pixels_agent_pos",
                observation_width=int(config["environment"].get("observation_width", 256)),
                observation_height=int(config["environment"].get("observation_height", 256)),
                episode_index=trial,
                n_envs=1,
                control_mode=str(config["environment"].get("control_mode", "relative")),
            )

            actions: list[Any] = []
            action_rows: list[dict[str, Any]] = []
            success = False
            steps_run = 0
            max_steps = int(max_steps_override or env._max_episode_steps)
            observation, _ = env.reset(seed=int(config["project"].get("seed", 42)) + trial)

            agent_video = trial_dir / "agentview.mp4"
            wrist_video = trial_dir / "wrist_camera.mp4"
            actions_csv = trial_dir / "actions.csv"
            actions_npy = trial_dir / "actions.npy"
            actions_png = trial_dir / "actions.png"

            try:
                with (
                    imageio.get_writer(agent_video, fps=fps, codec="libx264", quality=8) as agent_writer,
                    imageio.get_writer(wrist_video, fps=fps, codec="libx264", quality=8) as wrist_writer,
                    torch.inference_mode(),
                ):
                    for frame_idx in range(max_steps):
                        agent_frame = image_from_observation(observation, "image")
                        wrist_frame = image_from_observation(observation, "image2")
                        agent_frame = maybe_rotate_diagnostic_frame(agent_frame, "agentview", rotate_mode)
                        wrist_frame = maybe_rotate_diagnostic_frame(wrist_frame, "wrist", rotate_mode)
                        agent_writer.append_data(agent_frame)
                        wrist_writer.append_data(wrist_frame)

                        policy_observation = preprocess_observation(observation)
                        policy_observation = add_batch_dim_to_nested_robot_state(policy_observation)
                        policy_observation["task"] = [str(getattr(env, "task_description", env.task))]
                        policy_observation = env_preprocessor(policy_observation)
                        policy_observation = preprocessor(policy_observation)

                        action = policy.select_action(policy_observation)
                        action = postprocessor(action)
                        action_transition = {ACTION: action}
                        action_transition = env_postprocessor(action_transition)
                        action = action_transition[ACTION]
                        action_np = action.detach().to("cpu").numpy()
                        if action_np.ndim == 2:
                            action_1d = action_np[0]
                        else:
                            action_1d = action_np.reshape(-1)

                        actions.append(action_1d.copy())
                        row = {
                            "frame_index": frame_idx,
                            "task_id": task_id,
                            "trial": trial,
                        }
                        for action_idx, value in enumerate(action_1d):
                            row[f"action_{action_idx}"] = float(value)
                        action_rows.append(row)

                        observation, _, terminated, truncated, info = env.step(action_1d.astype(np.float32))
                        success = bool(info.get("is_success", False) or success)
                        steps_run = frame_idx + 1
                        if terminated or truncated:
                            break
            finally:
                env.close()

            action_fields = [f"action_{idx}" for idx in range(len(actions[0]))] if actions else []
            with actions_csv.open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=["frame_index", "task_id", "trial", *action_fields])
                writer.writeheader()
                writer.writerows(action_rows)
            np.save(actions_npy, np.asarray(actions, dtype=np.float32))
            write_action_plot(actions_csv, actions_png)

            metadata = {
                "policy": args.policy,
                "stage": args.stage,
                "checkpoint": str(checkpoint),
                "suite": suite_name,
                "task_id": task_id,
                "task_description": task_description_from_libero_task(suite.tasks[task_id]),
                "trial": trial,
                "steps": steps_run,
                "success": success,
                "agentview_video": str(agent_video),
                "wrist_video": str(wrist_video),
                "actions_csv": str(actions_csv),
                "actions_npy": str(actions_npy),
                "actions_png": str(actions_png) if actions_png.exists() else "",
                "rotate_180": rotate_mode,
            }
            (trial_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
            manifest_rows.append(metadata)

    with (out_dir / "diagnostic_manifest.csv").open("w", newline="", encoding="utf-8") as f:
        fieldnames = [
            "policy",
            "stage",
            "checkpoint",
            "suite",
            "task_id",
            "task_description",
            "trial",
            "steps",
            "success",
            "agentview_video",
            "wrist_video",
            "actions_csv",
            "actions_npy",
            "actions_png",
            "rotate_180",
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(manifest_rows)

    print(f"Diagnostic rollout artifacts written: {out_dir}")
    print(f"Diagnostic manifest: {out_dir / 'diagnostic_manifest.csv'}")


def rollout(args: argparse.Namespace, config: dict[str, Any]) -> None:
    checkpoint = checkpoint_for(args.policy, args.stage, config, args.checkpoint)
    if not checkpoint.exists():
        candidates = "\n".join(f"  - {path}" for path in checkpoint_candidates(args.policy, args.stage, config))
        raise SystemExit(
            f"Checkpoint not found for policy={args.policy}, stage={args.stage}: {checkpoint}\n"
            f"Expected candidates:\n{candidates}\n"
            "Run training first, or pass --checkpoint with an explicit pretrained_model path."
        )
    if not args.diagnostics_only:
        cmd, log_path = build_rollout_command(args.policy, args.stage, config, args.checkpoint)
        visible = bool(config["rollout"].get("show_window", True))
        run_command(cmd, env=env_for_sim(config, visible=visible), log_path=log_path)
        print(f"Rollout log: {log_path}")
        if config["rollout"].get("save_video", True):
            print(f"Check rollout videos under: {log_path.parent}")

    if args.save_diagnostics or args.diagnostics_only:
        run_diagnostic_rollouts(args, config, checkpoint)


def policy_names(config: dict[str, Any]) -> list[str]:
    names = config.get("comparison", {}).get("policies")
    if names:
        return [str(name) for name in names]
    return list(config["policies"].keys())


def compare_stages(config: dict[str, Any]) -> list[str]:
    stages = config.get("comparison", {}).get("stages")
    if stages:
        return [str(stage) for stage in stages]
    return ["mid", "final"]


def success_summary(eval_info: dict[str, Any]) -> tuple[str, str, str]:
    overall = eval_info.get("overall", {})
    success_rate = "-"
    episodes = "-"
    eval_seconds_per_episode = "-"
    if "pc_success" in overall:
        success_rate = f"{float(overall['pc_success']):.1f}%"
    if "n_episodes" in overall:
        episodes = str(int(overall["n_episodes"]))
    if "eval_ep_s" in overall:
        eval_seconds_per_episode = f"{float(overall['eval_ep_s']):.2f}"
    return success_rate, episodes, eval_seconds_per_episode


def task_rows(policy_name: str, stage: str, eval_info: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for item in eval_info.get("per_task", []):
        metrics = item.get("metrics", {})
        successes = metrics.get("successes", [])
        count = len(successes)
        success_count = sum(1 for value in successes if bool(value))
        rate = 100.0 * success_count / count if count else 0.0
        rows.append(
            {
                "policy": policy_name,
                "stage": stage,
                "task_group": item.get("task_group", "-"),
                "task_id": item.get("task_id", "-"),
                "success_count": success_count,
                "episodes": count,
                "success_rate": f"{rate:.1f}%",
            }
        )
    return rows


def task_descriptions(config: dict[str, Any]) -> dict[int, str]:
    try:
        from libero.libero import benchmark
    except ImportError:
        return {}

    suite_name = config["environment"]["task_name"]
    task_ids = [int(item) for item in config["environment"].get("task_ids", [])]
    suites = benchmark.get_benchmark_dict()
    if suite_name not in suites:
        return {}
    suite = suites[suite_name]()
    descriptions = {}
    for task_id in task_ids:
        if 0 <= task_id < len(suite.tasks):
            descriptions[task_id] = task_description_from_libero_task(suite.tasks[task_id])
    return descriptions


def short_task_name(description: str) -> str:
    prefix = "pick up the "
    suffix = " and place it in the basket"
    if description.startswith(prefix) and description.endswith(suffix):
        return description[len(prefix) : -len(suffix)]
    return description


def copy_eval_info(src: Path, dst: Path) -> None:
    if src.exists():
        shutil.copy2(src, dst)


def resolve_packaged_video_path(video_path: Path, rollout_dir: Path) -> Path:
    if video_path.exists():
        return video_path

    parts = video_path.parts
    if "videos" in parts:
        videos_index = parts.index("videos")
        local_video_path = rollout_dir.joinpath(*parts[videos_index:])
        if local_video_path.exists():
            return local_video_path

    return video_path


def prepare_failure_analysis(args: argparse.Namespace, config: dict[str, Any]) -> None:
    policies = args.policies or ["act_50k", "diffusion_50k"]
    stage = args.stage
    out_dir = new_output(project_path(config, args.output_dir))

    descriptions = task_descriptions(config)
    manifest_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []

    for policy_name in policies:
        if policy_name not in config["policies"]:
            raise SystemExit(f"Unknown policy: {policy_name}")

        rollout_dir = latest_output(rollout_output_dir(policy_name, stage, config))
        eval_info_path = rollout_dir / "eval_info.json"
        if not eval_info_path.exists():
            raise SystemExit(f"eval_info.json not found for {policy_name}: {eval_info_path}")

        eval_info = json.loads(eval_info_path.read_text(encoding="utf-8"))
        policy_dir = out_dir / policy_name
        ensure_dir(policy_dir)
        copy_eval_info(eval_info_path, out_dir / f"{policy_name}_eval_info.json")

        for item in eval_info.get("per_task", []):
            task_id = int(item.get("task_id"))
            task_group = str(item.get("task_group", config["environment"]["task_name"]))
            metrics = item.get("metrics", {})
            successes = [bool(value) for value in metrics.get("successes", [])]
            video_paths = [Path(path) for path in metrics.get("video_paths", [])]
            success_count = sum(1 for value in successes if value)
            summary_rows.append(
                {
                    "policy": policy_name,
                    "task_id": task_id,
                    "task_group": task_group,
                    "task_name": short_task_name(descriptions.get(task_id, "")),
                    "success_count": success_count,
                    "total_rollouts": len(successes),
                    "success_rate": f"{100.0 * success_count / len(successes):.1f}%" if successes else "-",
                    "saved_videos": len(video_paths),
                }
            )

            for video_idx, video_path in enumerate(video_paths):
                video_path = resolve_packaged_video_path(video_path, rollout_dir)
                trial = video_idx
                result = "success" if trial < len(successes) and successes[trial] else "failure"
                filename = f"{policy_name}_task{task_id:02d}_{result}_trial{trial:02d}.mp4"
                dst = policy_dir / filename
                if not video_path.exists():
                    raise SystemExit(f"Video not found: {video_path}")
                shutil.copy2(video_path, dst)
                manifest_rows.append(
                    {
                        "filename": f"{policy_name}/{filename}",
                        "policy": policy_name,
                        "stage": stage,
                        "task_group": task_group,
                        "task_id": task_id,
                        "task_name": short_task_name(descriptions.get(task_id, "")),
                        "task_description": descriptions.get(task_id, ""),
                        "result": result,
                        "trial": trial,
                        "source_video": str(video_path),
                    }
                )

    with (out_dir / "video_manifest.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "filename",
                "policy",
                "stage",
                "task_group",
                "task_id",
                "task_name",
                "task_description",
                "result",
                "trial",
                "source_video",
            ],
        )
        writer.writeheader()
        writer.writerows(manifest_rows)

    with (out_dir / "task_summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "policy",
                "task_id",
                "task_group",
                "task_name",
                "success_count",
                "total_rollouts",
                "success_rate",
                "saved_videos",
            ],
        )
        writer.writeheader()
        writer.writerows(summary_rows)

    with (out_dir / "task_descriptions.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["task_id", "task_name", "task_description"])
        writer.writeheader()
        for task_id, description in sorted(descriptions.items()):
            writer.writerow(
                {
                    "task_id": task_id,
                    "task_name": short_task_name(description),
                    "task_description": description,
                }
            )

    notes = [
        "# Failure Analysis Package",
        "",
        f"- Generated at: {datetime.now().isoformat(timespec='seconds')}",
        f"- Source environment: `{config['environment']['env_type']}` / `{config['environment']['task_name']}`",
        f"- Task ids: `{config['environment'].get('task_ids', 'all')}`",
        f"- Policies: `{policies}`",
        f"- Stage: `{stage}`",
        f"- Total copied videos: `{len(manifest_rows)}`",
        "",
        "## Important",
        "",
        "- Each policy was evaluated with the rollout count recorded in `eval_info.json`.",
        "- LeRobot saved only the videos listed in `video_manifest.csv`; saved video count can be smaller than total rollouts.",
        "- In the current LeRobot output, `eval_episode_N.mp4` is matched to trial `N` from the task success list.",
        "- Use `video_manifest.csv` to connect each video to policy, task, success/failure, and trial id.",
    ]
    (out_dir / "README.md").write_text("\n".join(notes) + "\n", encoding="utf-8")

    zip_path = None
    if args.zip:
        archive_base = out_dir
        zip_file = shutil.make_archive(str(archive_base), "zip", root_dir=out_dir.parent, base_dir=out_dir.name)
        zip_path = Path(zip_file)

    print(f"Failure analysis package written: {out_dir}")
    print(f"Copied videos: {len(manifest_rows)}")
    print(f"Manifest: {out_dir / 'video_manifest.csv'}")
    if zip_path:
        print(f"ZIP: {zip_path}")


def latest_train_log(policy_name: str, config: dict[str, Any]) -> Path | None:
    policy = config["policies"][policy_name]
    output_dir = latest_output(project_path(config, policy['output_dir']))
    policy_type = policy["policy_type"]

    train_dir_logs = sorted(output_dir.glob("train_*.log"))
    if train_dir_logs:
        return train_dir_logs[-1]

    log_dir = output_root(config) / "logs"
    candidates = sorted(
        list(log_dir.glob(f"train_{policy_name}_*.log")) + list(log_dir.glob(f"train_{policy_type}_*.log"))
    )
    matching_logs = []
    output_dir_text = str(output_dir)
    for path in candidates:
        try:
            if output_dir_text in path.read_text(encoding="utf-8", errors="ignore"):
                matching_logs.append(path)
        except OSError:
            continue
    if matching_logs:
        return matching_logs[-1]
    return candidates[-1] if candidates else None


def compare(args: argparse.Namespace, config: dict[str, Any]) -> None:
    rows = []
    per_task_rows = []
    selected_policies = args.policies or policy_names(config)
    selected_stages = args.stages or compare_stages(config)
    for policy_name in selected_policies:
        if policy_name not in config["policies"]:
            raise SystemExit(f"Unknown comparison policy in config.yaml: {policy_name}")
        policy = config["policies"][policy_name]
        policy_type = policy["policy_type"]
        train_log = latest_train_log(policy_name, config)
        for stage in selected_stages:
            rollout_dir = latest_output(rollout_output_dir(policy_name, stage, config))
            checkpoint = checkpoint_for(policy_name, stage, config)
            rollout_logs = sorted(rollout_dir.glob("rollout_*.log"))
            videos = sorted([p for p in rollout_dir.rglob("*") if p.suffix.lower() in {".mp4", ".avi", ".mov"}])
            success_rate = "-"
            episodes = "-"
            eval_seconds_per_episode = "-"
            eval_info_path = rollout_dir / "eval_info.json"
            if eval_info_path.exists():
                try:
                    eval_info = json.loads(eval_info_path.read_text(encoding="utf-8"))
                    success_rate, episodes, eval_seconds_per_episode = success_summary(eval_info)
                    per_task_rows.extend(task_rows(policy_name, stage, eval_info))
                except (json.JSONDecodeError, TypeError, ValueError):
                    success_rate = "parse-error"
            rows.append(
                {
                    "policy": policy_name,
                    "policy_type": policy_type,
                    "stage": stage,
                    "checkpoint": "yes" if checkpoint.exists() else "no",
                    "train_log": train_log.relative_to(ROOT).as_posix() if train_log else "-",
                    "rollout_log": rollout_logs[-1].relative_to(ROOT).as_posix() if rollout_logs else "-",
                    "videos": len(videos),
                    "success_rate": success_rate,
                    "episodes": episodes,
                    "eval_seconds_per_episode": eval_seconds_per_episode,
                }
            )

    out_file = project_path(config, args.output_file or config["comparison"]["output_file"])
    ensure_dir(out_file.parent)
    lines = [
        "# ACT vs Diffusion Policy Comparison",
        "",
        f"- Generated at: {datetime.now().isoformat(timespec='seconds')}",
        f"- Environment: `{config['environment']['env_type']}` / `{config['environment']['task_name']}`",
        f"- Task ids: `{config['environment'].get('task_ids', 'all')}`",
        f"- Dataset: `{config['dataset']['repo_id']}`",
        f"- Policies: `{selected_policies}`",
        "",
        "## Overall",
        "",
        "| Policy | Type | Stage | Checkpoint | Episodes | Success rate | Eval s/episode | Videos | Latest train log | Latest rollout log |",
        "|---|---|---|---:|---:|---:|---:|---:|---|---|",
    ]
    for row in rows:
        lines.append(
            f"| {row['policy']} | {row['policy_type']} | {row['stage']} | {row['checkpoint']} | "
            f"{row['episodes']} | {row['success_rate']} | {row['eval_seconds_per_episode']} | {row['videos']} | "
            f"{row['train_log']} | {row['rollout_log']} |"
        )

    if per_task_rows:
        lines.extend(
            [
                "",
                "## Per Task",
                "",
                "| Policy | Stage | Task group | Task id | Success | Episodes | Success rate |",
                "|---|---|---|---:|---:|---:|---:|",
            ]
        )
        for row in per_task_rows:
            lines.append(
                f"| {row['policy']} | {row['stage']} | {row['task_group']} | {row['task_id']} | "
                f"{row['success_count']} | {row['episodes']} | {row['success_rate']} |"
            )
    lines.extend(
        [
            "",
            "## Reviewer Notes",
            "",
            "- Use the overall table for broad ACT vs Diffusion Policy comparison.",
            "- Use the per-task table to find task-specific strengths and failure modes.",
            "- Watch saved rollout videos before writing qualitative conclusions.",
            "- Record repeated failure modes such as wrong approach direction, unstable grasp, object overshoot, or hesitation.",
        ]
    )
    out_file = new_output(out_file, directory=False)
    out_file.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Comparison written: {out_file}")


def replay(args: argparse.Namespace, config: dict[str, Any]) -> None:
    player = config["rollout"].get("video_player", "ffplay")
    require_executable(player)
    rollout_dir = latest_output(rollout_output_dir(args.policy, args.stage, config))
    videos = sorted([p for p in rollout_dir.rglob("*") if p.suffix.lower() in {".mp4", ".avi", ".mov"}])
    if not videos:
        raise SystemExit(f"No rollout videos found under: {rollout_dir}")
    run_command([player, "-autoexit", str(videos[-1])])


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("check")
    sim_parser = subparsers.add_parser("sim")
    sim_parser.add_argument("--task", default=None, help="LIBERO suite name, e.g. libero_object")
    sim_parser.add_argument("--task-id", type=int, default=None)
    sim_parser.add_argument("--steps", type=int, default=None)
    sim_parser.add_argument("--action-mode", choices=["noop", "random"], default="noop")
    sim_parser.add_argument("--play", action="store_true", help="Play the saved video with ffplay")

    subparsers.add_parser("collect")
    inspect_parser = subparsers.add_parser("inspect")
    inspect_parser.add_argument("--policy", default=None, help="Inspect the dataset selection used by this policy")
    inspect_parser.add_argument("--episodes-file", type=Path, default=None, help="Inspect an explicit episode JSON file")
    inspect_parser.add_argument("--metadata-only", action="store_true", help="Summarize episode metadata without decoding images")
    prepare_parser = subparsers.add_parser("prepare-target-episodes")
    prepare_parser.set_defaults(command="prepare_target_episodes")

    prepare_suite_parser = subparsers.add_parser("prepare-suite-episodes")
    prepare_suite_parser.add_argument("--suite", default=None, help="LIBERO suite name, defaults to environment.task_name")
    prepare_suite_parser.add_argument("--task-ids", default=None, help="Comma list or JSON list, defaults to environment.task_ids")
    prepare_suite_parser.add_argument("--output", default=None, help="Episode JSON path relative to the practice folder")
    prepare_suite_parser.set_defaults(command="prepare_suite_episodes")

    train_parser = subparsers.add_parser("train")
    train_parser.add_argument("--policy", required=True, help="Policy key from config.yaml, e.g. act_50k")

    rollout_parser = subparsers.add_parser("rollout")
    rollout_parser.add_argument("--policy", required=True, help="Policy key from config.yaml, e.g. act_50k")
    rollout_parser.add_argument("--stage", choices=["mid", "final"], default="final")
    rollout_parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="Optional explicit checkpoint path, usually .../checkpoints/005000/pretrained_model",
    )
    rollout_parser.add_argument(
        "--save-diagnostics",
        action="store_true",
        help="After the normal rollout, save wrist-camera video and action trajectory diagnostics.",
    )
    rollout_parser.add_argument(
        "--diagnostics-only",
        action="store_true",
        help="Skip lerobot-eval and only run the wrist/action diagnostic rollout.",
    )
    rollout_parser.add_argument(
        "--diagnostic-task-ids",
        default=None,
        help="Comma list or JSON list for diagnostic rollout, defaults to environment.task_ids.",
    )
    rollout_parser.add_argument(
        "--diagnostic-trials",
        type=int,
        default=1,
        help="Number of diagnostic trials per task. Defaults to 1 to keep artifacts small.",
    )
    rollout_parser.add_argument(
        "--diagnostic-max-steps",
        type=int,
        default=None,
        help="Optional step cap for each diagnostic rollout episode.",
    )
    rollout_parser.add_argument(
        "--diagnostic-output-dir",
        default=None,
        help="Diagnostic output path relative to the practice folder. Defaults to results/diagnostics_POLICY_STAGE.",
    )
    rollout_parser.add_argument(
        "--diagnostic-fps",
        type=int,
        default=None,
        help="FPS for diagnostic videos. Defaults to simulation.fps.",
    )
    rollout_parser.add_argument(
        "--diagnostic-rotate-180",
        choices=["none", "agentview", "wrist", "both"],
        default="agentview",
        help="Rotate saved diagnostic camera frames by 180 degrees. Defaults to agentview.",
    )

    replay_parser = subparsers.add_parser("replay")
    replay_parser.add_argument("--policy", required=True, help="Policy key from config.yaml, e.g. act_50k")
    replay_parser.add_argument("--stage", choices=["mid", "final"], default="final")

    compare_parser = subparsers.add_parser("compare")
    compare_parser.add_argument("--policies", nargs="+", default=None, help="Policy keys to include")
    compare_parser.add_argument("--stages", nargs="+", default=None, choices=["mid", "final"], help="Stages to include")
    compare_parser.add_argument("--output-file", default=None, help="Comparison markdown path relative to the practice folder")

    failure_parser = subparsers.add_parser("prepare-failure-analysis")
    failure_parser.add_argument("--policies", nargs="+", default=None, help="Policy keys to package")
    failure_parser.add_argument("--stage", choices=["mid", "final"], default="final")
    failure_parser.add_argument("--output-dir", default="results/failure_analysis", help="Output path relative to the practice folder")
    failure_parser.add_argument("--zip", action="store_true", help="Also create a ZIP archive next to the output directory")
    failure_parser.set_defaults(command="prepare_failure_analysis")
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    config = load_config(args.config)
    if args.command in {"sim", "train", "rollout", "rollout_task", "prepare_suite_episodes"}:
        prepare_libero_config(config)
    command = globals()[args.command]
    command(args, config)


if __name__ == "__main__":
    main()
