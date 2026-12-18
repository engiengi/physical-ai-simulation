"""Auditable rollouts using official LIBERO-plus tasks, with no layout editing."""
from __future__ import annotations

from pathlib import Path as _RunPath
import sys as _run_sys
_run_sys.path.insert(0, str(next(p for p in _RunPath(__file__).resolve().parents if (p / "course_runs.py").is_file())))
from course_runs import new_output, latest_output


import contextlib
import csv
import importlib.metadata
import io
import json
import platform
import random
import shutil
import subprocess
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from pi05_robustness.plus_manifest import bddl_path, digest, file_sha256, write_once


def save_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def seed_all(seed: int) -> None:
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def prepare_runtime(root: Path) -> None:
    # A narrowly scoped NumPy-2 compatibility alias in upstream's module,
    # without changing global NumPy or the fog algorithm (float_ == float64).
    import libero.libero.envs.env_wrapper as wrapper
    if not hasattr(wrapper.np, "float_"):
        class NumpyCompatibility:
            float_ = np.float64

            def __getattr__(self, name):
                return getattr(np, name)

        wrapper.np = NumpyCompatibility()


def make_case_env(case: dict, config: dict, viewer=False):
    from lerobot.envs.libero import LiberoEnv
    from pi05_robustness.envs.libero_env import PositionedLiberoEnv

    task = SimpleNamespace(
        name=case["task_name"], language=case["instruction"], problem="Libero",
        problem_folder=config["suite"], bddl_file=case["task_name"] + ".bddl",
        init_states_file=case["task_name"] + ".pruned_init",
    )
    suite = SimpleNamespace(tasks=[task], get_task=lambda index: task)
    raw = LiberoEnv(
        task_suite=suite, task_id=0, task_suite_name=config["suite"],
        episode_length=config["episode_length"],
        observation_height=config["image_size"], observation_width=config["image_size"],
        obs_type="pixels_agent_pos", is_libero_plus=True,
        episode_index=case["init_state_index"], num_steps_wait=config["num_steps_wait"],
        control_mode="relative",
    )
    if viewer:
        from libero.libero.envs.env_wrapper import ControlEnv
        def ensure():
            if raw._env is not None:return
            raw._env=ControlEnv(bddl_file_name=raw._task_bddl_file,
                camera_heights=config["image_size"],camera_widths=config["image_size"],
                has_renderer=True,has_offscreen_renderer=True,render_camera="agentview")
            raw._env.reset()
        raw._ensure_env=ensure
    return PositionedLiberoEnv(raw)


def reset_case(case: dict, config: dict, root: Path, viewer=False):
    path = bddl_path(root, config["suite"], case["task_name"])
    if file_sha256(path) != case["bddl_sha256"]:
        raise ValueError(f"Changed BDDL: {case['case_id']}")
    seed_all(case["seed"])
    env = make_case_env(case, config, viewer=viewer)
    try:
        observation, info = env.reset(seed=case["seed"])
        # Re-seed model RNG after the environment's initialization work, keeping
        # diffusion noise reproducible and independent of resets in other tasks.
        import torch
        torch.manual_seed(case["seed"])
        torch.cuda.manual_seed_all(case["seed"])
        control = env._control_env()
        initial = {
            "sim_state": info["state"].tolist(),
            "robot_joint_pos": observation["robot_state"]["joints"]["pos"].tolist(),
            "robot_model_init_qpos": control.robots[0].robot_model.init_qpos.tolist(),
            "robot_class": type(control.robots[0].robot_model).__name__,
            "noise_id": control.noise,
            "camera_pos": control.sim.model.cam_pos.tolist(),
            "camera_quat": control.sim.model.cam_quat.tolist(),
            "camera_fovy": control.sim.model.cam_fovy.tolist(),
            "initial_success": bool(control.check_success()),
        }
        initial["initial_sha256"] = digest(initial)
        if initial["initial_success"]:
            raise ValueError(f"Task already successful at reset: {case['case_id']}")
        for image in observation["pixels"].values():
            if image.shape != (config["image_size"], config["image_size"], 3):
                raise ValueError(f"Invalid image shape: {image.shape}")
        return env, observation, initial
    except BaseException:
        env.env.close()
        raise


def displayed_views(observation):
    return [np.ascontiguousarray(observation["pixels"][k][::-1, ::-1]) for k in ("image", "image2")]


def save_images(directory: Path, observation, prefix: str) -> None:
    from PIL import Image
    directory.mkdir(parents=True, exist_ok=True)
    for name, view in zip(("main", "wrist"), displayed_views(observation), strict=True):
        Image.fromarray(view).save(directory / f"{prefix}_{name}.png")


def preflight(manifest: dict, root: Path, output: Path, limit: int | None = None) -> None:
    prepare_runtime(root)
    cases = manifest["cases"] if limit is None else manifest["cases"][:limit]
    for i, case in enumerate(cases):
        directory = output / "preflight" / case["case_id"]
        if (directory / "initial.json").exists():
            continue
        with contextlib.redirect_stdout(io.StringIO()):
            env, observation, initial = reset_case(case, manifest["config"], root)
        try:
            save_images(directory, observation, "input")
            save_json(directory / "initial.json", {"case": case, **initial})
        finally:
            env.env.close()
        print(f"PREFLIGHT {i + 1}/{len(cases)} {case['case_id']}", flush=True)


def runtime_metadata(checkpoint: str, manifest: dict) -> dict:
    import torch
    weights = Path(checkpoint) / "model.safetensors"
    actual_sha = file_sha256(weights)
    if actual_sha != manifest["config"]["weight_sha256"]:
        raise ValueError("Checkpoint weight hash differs from the declared model")
    packages = {}
    for name in ("torch", "transformers", "numpy", "mujoco", "robosuite", "lerobot", "bddl"):
        packages[name] = importlib.metadata.version(name)
    return {
        "manifest_sha256": manifest["manifest_sha256"], "weight_sha256": actual_sha,
        "checkpoint_revision": manifest["config"]["checkpoint_revision"],
        "python": platform.python_version(), "host": platform.node(),
        "gpu": torch.cuda.get_device_name(), "cuda": torch.version.cuda, "packages": packages,
        "compile_model": manifest["config"]["compile_model"],
        "prompt_policy": "BDDL instruction; base capitalization fixed for non-language variants",
        "compatibility": ["upstream env_wrapper.np.float_ mapped to float64 for NumPy 2"],
    }


def run(manifest: dict, root: Path, output: Path, checkpoint: str, limit: int | None = None,
        action_steps: list[int] | None = None, resume: bool = False) -> None:
    from pi05_robustness.observation import policy_state
    from pi05_robustness.policies.pi05_policy import PI05Inference
    from pi05_robustness.video import VideoWriter, tiled_views
    import os
    if os.environ.get("PHYSICAL_AI_RECORD_VIDEO","0")!="1":
        class VideoWriter:
            def __init__(self,*args,**kwargs):pass
            def __enter__(self):return self
            def __exit__(self,*args):pass
            def add(self,frame):pass

    prepare_runtime(root)
    config = manifest["config"]
    upstream_commit = subprocess.check_output(
        ["git", "-C", str(root.parents[1]), "rev-parse", "HEAD"], text=True
    ).strip()
    if upstream_commit != config["libero_plus_commit"]:
        raise ValueError(f"Unexpected LIBERO-plus commit: {upstream_commit}")
    output.mkdir(parents=True, exist_ok=True)
    write_once(output / "runtime.json", runtime_metadata(checkpoint, manifest))
    model = PI05Inference(checkpoint, compile_model=bool(config["compile_model"]))
    selected_n = config["n_action_steps"] if action_steps is None else action_steps
    if len(set(selected_n)) != len(selected_n) or not set(selected_n) <= set(config["n_action_steps"]):
        raise ValueError("Action lengths must be unique and present in the fixed manifest")
    all_pairs = [(case, n) for n in selected_n for case in manifest["cases"]]
    pairs = all_pairs if limit is None else all_pairs[:limit]
    roots={n:(latest_output(output/'runs'/f'n{n:02d}') if resume else new_output(output/'runs'/f'n{n:02d}')) for n in sorted({n for _,n in pairs})}
    if not resume:
        new_output(output/'summary.json',directory=False)
        new_output(output/'results.csv',directory=False)
    for index, (case, n) in enumerate(pairs):
        directory = roots[n] / case['case_id']
        if (directory / "result.json").exists():
            result = json.loads((directory / "result.json").read_text())
            if result["manifest_sha256"] != manifest["manifest_sha256"]:
                raise ValueError("Completed episode belongs to another manifest")
            continue
        # Do not erase partial evidence. An interrupted episode requires a fresh
        # output folder or inspection before retrying.
        if (directory / "started.json").exists():
            directory=new_output(directory)
        if shutil.disk_usage(output).free < 2 * 1024 ** 3:
            raise RuntimeError("Less than 2 GiB free: stopping before a new episode to protect the workstation")
        write_once(directory / "started.json", {"case": case, "n_action_steps": n})
        model.policy.config.n_action_steps = n
        model.n_action_steps = n
        model.reset()
        with contextlib.redirect_stdout(io.StringIO()):
            env, observation, initial = reset_case(case, config, root)
        reference = output / "initial_states" / (case["case_id"] + ".json")
        write_once(reference, initial)  # Exact initial-state pairing across n.
        save_images(directory / "input_images", observation, "initial")
        actions, states, latency, replans = [], [], [], []
        start = time.perf_counter()
        success = False
        model.torch.cuda.reset_peak_memory_stats()
        try:
            with VideoWriter(directory / "input_video/observations.mp4", config["video_fps"]) as raw, \
                 VideoWriter(directory / "result_video/rollout.mp4", config["video_fps"]) as video:
                frame = tiled_views(*displayed_views(observation))
                raw.add(frame)
                video.add(tiled_views(*displayed_views(observation),
                          [f"{case['object']} | {case['category']}", f"n={n} step=0 success=False"],
                          status_mode="header"))
                for step in range(config["episode_length"]):
                    states.append(policy_state(observation))
                    action, elapsed_ms = model.select_action(observation, case["instruction"])
                    if not np.isfinite(action).all():
                        raise ValueError("Policy produced a non-finite action")
                    actions.append(action)
                    latency.append(elapsed_ms)
                    replans.append(model.last_replanned)
                    if model.last_replanned and step == 0:
                        save_images(directory / "input_images", observation, "policy_call_000")
                    observation, _, done, _, info = env.step(action)
                    success = bool(info["is_success"])
                    raw.add(tiled_views(*displayed_views(observation)))
                    video.add(tiled_views(*displayed_views(observation),
                              [f"{case['object']} | {case['category']}",
                               f"n={n} step={step + 1} replan={model.last_replanned} success={success}"],
                              status_mode="header"))
                    if done:
                        break
            save_images(directory / "result_images", observation, "final")
            np.savez_compressed(directory / "actions_and_states.npz", actions=actions, states=states,
                                inference_ms=latency, replanned=replans, initial_state=initial["sim_state"],
                                final_state=env._control_env().get_sim_state(),
                                final_robot_state=policy_state(observation))
            result = {
                **case, "manifest_sha256": manifest["manifest_sha256"], "n_action_steps": n,
                "initial_sha256": initial["initial_sha256"], "success": success,
                "steps": len(actions), "policy_calls": sum(replans),
                "episode_wall_seconds": time.perf_counter() - start,
                "policy_call_ms_mean": float(np.mean(np.asarray(latency)[replans])),
                "max_memory_allocated_gib": model.torch.cuda.max_memory_allocated() / 2 ** 30,
                "video_fps": config["video_fps"], "simulation_control_hz": env._control_env().env.control_freq,
                "success_rule": "official BDDL env.check_success() after executed action",
            }
            save_json(directory / "result.json", result)
        finally:
            env.env.close()
        print(f"ROLLOUT {index + 1}/{len(pairs)} n={n} {case['case_id']} success={success} "
              f"steps={len(actions)} seconds={time.perf_counter() - start:.1f}", flush=True)
        report(manifest, output)


def report(manifest: dict, output: Path) -> dict:
    rows = [json.loads(latest_output(path).read_text()) for n in manifest['config']['n_action_steps'] for path in sorted(latest_output(output/'runs'/f'n{n:02d}').glob('*/result.json')) if latest_output(path)==path]
    expected = {(case["case_id"], n) for case in manifest["cases"] for n in manifest["config"]["n_action_steps"]}
    seen = set()
    initial = {}
    for row in rows:
        key = row["case_id"], row["n_action_steps"]
        if key not in expected or key in seen or row["manifest_sha256"] != manifest["manifest_sha256"]:
            raise ValueError("Unexpected, duplicate, or mismatched result")
        seen.add(key)
        if row["case_id"] in initial and initial[row["case_id"]] != row["initial_sha256"]:
            raise ValueError("Initial states differ between action lengths")
        initial[row["case_id"]] = row["initial_sha256"]
    summary = {"planned": len(expected), "completed": len(rows), "complete": seen == expected, "groups": []}
    for n in manifest["config"]["n_action_steps"]:
        for category in ["Original", *manifest["config"]["categories"]]:
            group = [r for r in rows if r["category"] == category and r["n_action_steps"] == n]
            total = sum(c["category"] == category for c in manifest["cases"])
            summary["groups"].append({
                "n_action_steps": n, "category": category, "planned": total, "completed": len(group),
                "successes": sum(r["success"] for r in group),
                "success_rate": sum(r["success"] for r in group) / len(group) if group else None,
                "mean_policy_calls": sum(r["policy_calls"] for r in group) / len(group) if group else None,
            })
    save_json(latest_output(output/'summary.json'), summary)
    if rows:
        fields = ["case_id", "object", "category", "task_name", "n_action_steps", "seed", "success",
                  "steps", "policy_calls", "policy_call_ms_mean", "initial_sha256"]
        with latest_output(output/'results.csv').open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)
    return summary
