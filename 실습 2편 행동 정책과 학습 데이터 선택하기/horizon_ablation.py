#!/usr/bin/env python3
"""Paired ACT / Diffusion horizon study, isolated from the original lesson runs.

prepare -> smoke -> queue. All full runs train from scratch for 100K steps;
50K is an intermediate checkpoint, not a separate 50K learning-rate schedule.
No installed package files are edited. Legacy one-observation horizon 100
uses an opt-in validation correction; the two-observation study uses stock
validation at horizons 64 and 104. Existing ACT weights are read-only.
"""
from __future__ import annotations

from pathlib import Path as _RunPath
import sys as _run_sys
_run_sys.path.insert(0, str(next(p for p in _RunPath(__file__).resolve().parents if (p / "course_runs.py").is_file())))
from course_runs import new_output, latest_output


import argparse
import copy
import csv
import fcntl
import hashlib
import importlib
import importlib.metadata
import inspect
import json
import os
from pathlib import Path
import platform
import shutil
import signal
import subprocess
import sys
import textwrap
import time
import traceback
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parent
SPEC_PATH = ROOT / "config_horizon_student.json"


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    temporary.replace(path)


def now():
    return datetime.now(timezone.utc).isoformat()


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def root_for(spec):
    return latest_output(ROOT / 'results' / spec['run_id'])


def validate_profile(profile):
    if profile["type"] not in ("act", "diffusion") or profile["n_obs_steps"] < 1:
        raise ValueError("Unsupported policy or observation count")
    if profile["type"] == "act" and profile["n_obs_steps"] != 1:
        raise ValueError("The unmodified ACT implementation supports one observation")
    if not all(type(profile[k]) is int for k in ("horizon", "n_obs_steps", "n_action_steps")):
        raise ValueError("Horizon parameters must be integers")
    if not 1 <= profile["horizon"] <= 256 or profile["n_obs_steps"] > 16:
        raise ValueError("Student horizon range: 1..256; observation history: 1..16")
    available = profile["horizon"] - profile["n_obs_steps"] + 1
    if not 0 < profile["n_action_steps"] <= available:
        raise ValueError("Executed actions must fit in the CURRENT/FUTURE portion of the horizon")
    if profile["type"] == "diffusion" and profile["horizon"] % 4:
        raise ValueError("The preserved three-level U-Net requires a multiple of four")


def make_training_config(template, profile, spec, output, smoke=False):
    validate_profile(profile)
    cfg = copy.deepcopy(template)
    assert cfg["dataset"]["repo_id"] == spec["dataset_repo"]
    assert cfg["dataset"].get("episodes") is None, "Use the full dataset, not Object-only"
    assert cfg["policy"]["type"] == profile["type"]
    policy = cfg["policy"]
    policy.pop("pretrained_revision", None)  # legacy metadata, not model weights
    policy.update(n_obs_steps=profile["n_obs_steps"], n_action_steps=profile["n_action_steps"],
                  pretrained_path=None, push_to_hub=False, device="cuda", use_amp=False)
    policy["chunk_size" if profile["type"] == "act" else "horizon"] = profile["horizon"]
    if profile["type"] == "diffusion":
        assert policy["down_dims"] == [512, 1024, 2048]
        # Freeze the original denoising count explicitly, not a future package default.
        policy["num_inference_steps"] = 100
    cfg.pop("checkpoint_path", None)
    cfg.update(output_dir=str(output), resume=False, seed=spec["seed"],
               batch_size=spec["batch_size"], steps=2 if smoke else spec["train_steps"],
               save_freq=2 if smoke else min(spec["checkpoint_steps"]),
               log_freq=1 if smoke else 200, save_checkpoint=True)
    for key in ("env_eval_freq", "eval_freq", "eval_steps"):
        if key in cfg:
            cfg[key] = 0
    cfg["wandb"]["enable"] = False
    if "save_checkpoint_to_hub" in cfg:
        cfg["save_checkpoint_to_hub"] = False
    cfg["job_name"] = output.parent.name + ("_smoke" if smoke else "_100k")
    return cfg


def diffusion_validation_patch():
    """Correct only an overly strict length check; keep every other validation.

    Three encoder levels have two stride-2 convolutions (last is Identity).
    Changing the required divisor from 8 to 4 permits a true horizon of 100.
    Refuse unknown source layouts rather than silently monkey-patching them.
    """
    module = importlib.import_module("lerobot.policies.diffusion.configuration_diffusion")
    cls = module.DiffusionConfig
    if hasattr(cls, "_horizon_study_patch"):
        return cls._horizon_study_patch
    original = textwrap.dedent(inspect.getsource(cls.__post_init__))
    needle = "downsampling_factor = 2 ** len(self.down_dims)"
    if original.count(needle) != 1 or original.count("super().__post_init__()") != 1:
        raise RuntimeError("Unknown Diffusion validation source; re-review before continuing")
    patched = original.replace(needle, "downsampling_factor = 2 ** (len(self.down_dims) - 1)")
    # Standalone compilation has no implicit __class__ closure.
    patched = patched.replace("super().__post_init__()", "super(DiffusionConfig, self).__post_init__()")
    namespace = dict(vars(module))
    exec(compile(patched, "<horizon-study-validation-only>", "exec"), namespace)
    cls.__post_init__ = namespace["__post_init__"]
    record = {"original": original, "patched": patched,
              "original_sha256": hashlib.sha256(original.encode()).hexdigest(),
              "architecture_changed": False, "installed_files_modified": False}
    cls._horizon_study_patch = record
    return record


def configure_compatibility(spec):
    for profile in spec["profiles"].values():
        validate_profile(profile)
    requires_patch = any(p["type"] == "diffusion" and p["horizon"] % 8
                         for p in spec["profiles"].values())
    if requires_patch:
        if not spec.get("allow_validation_patch", True):
            raise ValueError("This run requires stock Diffusion validation; choose a supported horizon")
        return {"enabled": True, **diffusion_validation_patch()}
    return {"enabled": False, "architecture_changed": False, "installed_files_modified": False,
            "note": "Stock validation and stock observation/action temporal alignment are used."}


def environment(spec):
    os.environ.setdefault("MUJOCO_GL", "egl")
    os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("OMP_NUM_THREADS", "4")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
    os.environ["PYTHONUNBUFFERED"] = "1"
    os.environ["LIBERO_CONFIG_PATH"] = str(root_for(spec) / "runtime" / "libero_config")
    import importlib.util
    import yaml
    config = Path(os.environ["LIBERO_CONFIG_PATH"]) / "config.yaml"
    if not config.exists():
        package = importlib.util.find_spec("libero")
        package_root = Path(next(iter(package.submodule_search_locations))) / "libero"
        assert (package_root / "init_files").is_dir()
        config.parent.mkdir(parents=True, exist_ok=True)
        config.write_text(yaml.safe_dump({
            "benchmark_root": str(package_root), "bddl_files": str(package_root / "bddl_files"),
            "init_states": str(package_root / "init_files"),
            "assets": str(package_root / "assets"), "datasets": str(root_for(spec) / "datasets")
        }))


def prepare(spec):
    import torch
    base = root_for(spec)
    base.mkdir(parents=True, exist_ok=True)
    (base / "logs").mkdir(exist_ok=True)
    target = base / "experiment.json"
    if target.exists() and read_json(target) != spec:
        raise RuntimeError("Existing run specification differs; use a new run_id")
    write_json(target, spec)
    if (base / "provenance.json").exists():
        return
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required; no training has been started")
    patch = configure_compatibility(spec)
    write_json(base / "compatibility" / "diffusion_validation.json", patch)
    packages = {}
    for name in ["lerobot", "torch", "torchvision", "numpy", "diffusers", "transformers",
                 "safetensors", "gymnasium", "mujoco", "robosuite", "libero", "accelerate", "draccus"]:
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = "not a distribution"
    sources = {}
    for name in ["lerobot.scripts.lerobot_train", "lerobot.configs.train",
                 "lerobot.policies.act.modeling_act", "lerobot.policies.act.configuration_act",
                 "lerobot.policies.diffusion.modeling_diffusion",
                 "lerobot.policies.diffusion.configuration_diffusion", "lerobot.envs.libero"]:
        path = Path(importlib.util.find_spec(name).origin)
        dest = base / "sources" / (name + ".py")
        dest.parent.mkdir(exist_ok=True)
        shutil.copy2(path, dest)
        sources[name] = sha256(path)
    from lerobot.utils.constants import HF_LEROBOT_HOME
    dataset_root = Path(HF_LEROBOT_HOME) / spec["dataset_repo"]
    info = read_json(dataset_root / "meta" / "info.json")
    assert info["total_episodes"] == spec["dataset_episodes"]
    assert info["total_frames"] == spec["dataset_frames"]
    dataset_files = []
    for path in sorted(dataset_root.rglob("*")):
        if path.is_file() and not any(p.startswith(".") for p in path.relative_to(dataset_root).parts):
            row = {"path": str(path.relative_to(dataset_root)), "bytes": path.stat().st_size}
            if path.parent.name == "meta":
                row["sha256"] = sha256(path)
            dataset_files.append(row)
    write_json(base / "dataset_manifest.json", {"root": str(dataset_root), "files": dataset_files,
               "hash_scope": "top-level metadata only; data files have path and size", "info": info})
    for name, profile in spec["profiles"].items():
        template = read_json(ROOT / profile["template"])
        write_json(base / "templates" / f"{name}.json", template)
        for smoke in (False, True):
            if profile.get("existing_training") and not smoke:
                continue
            output = base / ("smoke" if smoke else "training") / name / "train"
            cfg = make_training_config(template, profile, spec, output, smoke)
            write_json(base / "configs" / f"{name}{'_smoke' if smoke else ''}.json", cfg)
    shutil.copy2(Path(__file__), base / "sources" / "horizon_ablation.py")
    write_json(base / "provenance.json", {
        "created_at": now(), "python": sys.version, "platform": platform.platform(),
        "packages": packages, "source_sha256": sources, "torch_cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(), "dataset_root": str(dataset_root),
        "nvidia_smi": subprocess.check_output(["nvidia-smi"], text=True),
        "scope": spec.get("comparison_scope", "One training seed; 50K and 100K of a 100K schedule; matched evaluation states."),
        "remaining_differences": ["policy architecture", "normalization", "optimizer and scheduler",
                                  "Diffusion terminal-frame sampling", "ImageNet encoder arrangement",
                                  "observation history and usable current/future prediction span"],
        "reference_note": "Existing ACT runs are re-evaluated, not re-trained. Historical success rates are not reused."
    })
    print(f"Prepared {base}", flush=True)


def checkpoint_path(spec, profile_name, step, smoke=False):
    profile = spec["profiles"][profile_name]
    if smoke:
        train_root = root_for(spec) / "smoke" / profile_name / "train"
    elif profile.get("existing_training"):
        train_root = ROOT / profile["existing_training"]
    else:
        train_root = root_for(spec) / "training" / profile_name / "train"
    return train_root / "checkpoints" / f"{step:06d}" / "pretrained_model"


def run_child(spec, argv, label):
    base = root_for(spec)
    log = base / "logs" / f"{label}.log"
    log.parent.mkdir(exist_ok=True)
    command = [sys.executable, "-u", str(Path(__file__).resolve()), "--spec", str(SPEC_PATH), *argv]
    print(f"{now()} START {label}", flush=True)
    with log.open("a") as stream:
        stream.write(f"\n{now()} command: {command!r}\n")
        stream.flush()
        result = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, cwd=ROOT,
                                env=os.environ.copy())
    if result.returncode:
        raise RuntimeError(f"{label} failed ({result.returncode}); inspect {log}")
    print(f"{now()} DONE {label}", flush=True)


def train(spec, name, smoke=False):
    import draccus
    configure_compatibility(spec)
    from lerobot.configs.train import TrainPipelineConfig
    from lerobot.scripts.lerobot_train import train as lerobot_train
    base = root_for(spec)
    config_path = base / "configs" / f"{name}{'_smoke' if smoke else ''}.json"
    config_data = read_json(config_path)
    # Explicit root bypasses the newer Hub snapshot resolver and pins the
    # already-recorded local dataset. No download or revision fallback is allowed.
    config_data["dataset"]["root"] = read_json(base / "provenance.json")["dataset_root"]
    write_json(config_path, config_data)
    cfg = draccus.decode(TrainPipelineConfig, config_data)
    if cfg.policy.pretrained_path or cfg.resume:
        raise RuntimeError("Fresh training required; never initialize from the reference policy")
    # The parser supports a dataclass argument; do not pass this runner's CLI to LeRobot.
    sys.argv = [sys.argv[0]]
    start = time.monotonic()
    lerobot_train(cfg)
    expected = [2] if smoke else spec["checkpoint_steps"]
    for step in expected:
        cp = checkpoint_path(spec, name, step, smoke)
        assert (cp / "model.safetensors").is_file(), cp
        if not smoke:
            write_json(base / "checkpoint_configs" / name / f"step_{step:06d}.json",
                       read_json(cp / "train_config.json"))
    write_json(base / ("smoke" if smoke else "training") / name / "train_complete.json",
               {"finished_at": now(), "seconds": time.monotonic() - start,
                "checkpoint_steps": expected, "initialization": "fresh policy; ImageNet ResNet18 backbone"})


def numeric_array_hash(array):
    return hashlib.sha256(array.tobytes()).hexdigest()


def evaluate(spec, name, step, smoke=False):
    import imageio.v2 as imageio
    import numpy as np
    import torch
    from PIL import Image
    configure_compatibility(spec)
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.envs.configs import LiberoEnv as LiberoEnvConfig
    from lerobot.envs.factory import make_env_pre_post_processors
    from lerobot.envs.libero import LiberoEnv
    from lerobot.envs.utils import preprocess_observation
    from lerobot.policies.factory import make_policy, make_pre_post_processors
    from lerobot.utils.constants import ACTION, OBS_IMAGES, OBS_STATE
    from lerobot.utils.random_utils import set_seed
    from libero.libero import benchmark
    from run_experiment import load_policy_config_for_diagnostics, add_batch_dim_to_nested_robot_state

    base = root_for(spec)
    checkpoint = checkpoint_path(spec, name, step, smoke)
    profile = spec["profiles"][name]
    output = base / ("smoke_evaluation" if smoke else "evaluation") / name / f"step_{step:06d}"
    output.mkdir(parents=True, exist_ok=True)
    cfg = load_policy_config_for_diagnostics(checkpoint, PreTrainedConfig)
    horizon = cfg.chunk_size if cfg.type == "act" else cfg.horizon
    assert (horizon, cfg.n_action_steps, cfg.n_obs_steps) == (
        profile["horizon"], profile["n_action_steps"], profile["n_obs_steps"])
    assert cfg.pretrained_path == checkpoint
    env_cfg = LiberoEnvConfig(task=spec["suite"], task_ids=spec["task_ids"],
                             observation_height=256, observation_width=256, control_mode="relative")
    set_seed(spec["seed"])
    policy = make_policy(cfg=cfg, env_cfg=env_cfg).eval()
    # Verify loaded parameters bit-for-bit, not just a plausible config/path.
    from safetensors import safe_open
    with safe_open(str(checkpoint / "model.safetensors"), framework="pt", device="cpu") as saved:
        state = policy.state_dict()
        for key in saved.keys():
            assert key in state and torch.equal(state[key].detach().cpu(), saved.get_tensor(key)), key
    weight_hash = sha256(checkpoint / "model.safetensors")
    pre, post = make_pre_post_processors(policy_cfg=cfg, pretrained_path=checkpoint,
        preprocessor_overrides={"device_processor": {"device": "cuda"},
                                "rename_observations_processor": {"rename_map": {}}})
    env_pre, env_post = make_env_pre_post_processors(env_cfg=env_cfg, policy_cfg=cfg)
    suite = benchmark.get_benchmark_dict()[spec["suite"]]()
    trace = []
    original_predict = policy.predict_action_chunk
    raw_sample_shape = [None]

    def traced_predict(*args, **kwargs):
        actions = original_predict(*args, **kwargs)
        expected = horizon if cfg.type == "act" else cfg.n_action_steps
        assert list(actions.shape) == [1, expected, 7], actions.shape
        entry = {"environment_step": current_step[0], "output_shape": list(actions.shape),
                 "n_obs_steps": cfg.n_obs_steps, "camera_count": len(cfg.image_features),
                 "raw_prediction_shape": raw_sample_shape[0] if cfg.type == "diffusion" else list(actions.shape)}
        if cfg.type == "diffusion":
            entry["history_lengths"] = {key: len(policy._queues[key]) for key in (OBS_IMAGES, OBS_STATE)}
            assert all(length == cfg.n_obs_steps for length in entry["history_lengths"].values())
            assert policy._queues[OBS_IMAGES][0].shape[1] == 2
            entry["state_history_sha256"] = [numeric_array_hash(s.detach().cpu().numpy())
                                              for s in policy._queues[OBS_STATE]]
        trace.append(entry)
        return actions

    policy.predict_action_chunk = traced_predict
    current_step = [0]
    if cfg.type == "diffusion":
        original_sample = policy.diffusion.conditional_sample

        def traced_sample(*args, **kwargs):
            sample = original_sample(*args, **kwargs)
            assert list(sample.shape) == [1, horizon, 7], sample.shape
            raw_sample_shape[0] = list(sample.shape)
            return sample

        policy.diffusion.conditional_sample = traced_sample
        unet = policy.diffusion.unet
        actual_downsample = [module[-1] for module in unet.down_modules]
        assert sum(isinstance(m, torch.nn.Conv1d) and m.stride == (2,) for m in actual_downsample) == 2
        assert isinstance(actual_downsample[-1], torch.nn.Identity)
    write_json(output / "checkpoint.json", {"path": str(checkpoint), "sha256": weight_hash,
               "weights_loaded_exactly": True, "horizon": horizon, "n_action_steps": cfg.n_action_steps,
               "n_obs_steps": cfg.n_obs_steps, "current_future_action_capacity": horizon - cfg.n_obs_steps + 1,
               "camera_count": len(cfg.image_features), "smoke_only": smoke, "started_at": now()})
    task_ids = [0] if smoke else spec["task_ids"]
    trials = 1 if smoke else spec["trials_per_task"]
    rows = []
    for task in task_ids:
        for trial in range(trials):
            trial_dir = output / f"task_{task:02d}" / f"trial_{trial:02d}"
            completed = trial_dir / "result.json"
            if completed.exists():
                row = read_json(completed)
                assert row["checkpoint_sha256"] == weight_hash
                rows.append(row)
                continue
            trial_dir.mkdir(parents=True, exist_ok=True)
            video_dir = trial_dir / "result_video"
            video_dir.mkdir(exist_ok=True)
            input_dir = trial_dir / "input_images"
            input_dir.mkdir(exist_ok=True)
            seed = spec["seed"] + 1000 * task + trial
            set_seed(seed)
            policy.reset()
            for processor in (pre, post, env_pre, env_post):
                if hasattr(processor, "reset"):
                    processor.reset()
            trace.clear()
            env = LiberoEnv(task_suite=suite, task_id=task, task_suite_name=spec["suite"],
                            camera_name="agentview_image,robot0_eye_in_hand_image",
                            obs_type="pixels_agent_pos", observation_width=256, observation_height=256,
                            episode_index=trial, n_envs=1, control_mode="relative")
            writers = []
            actions = []
            started = time.monotonic()
            try:
                observation, _ = env.reset(seed=seed)
                # Recorded simulator state after the same no-op settle for every policy.
                initial_state = np.asarray(env._env.sim.get_state().flatten())
                np.save(input_dir / "sim_state.npy", initial_state)
                init_hash = numeric_array_hash(initial_state)
                image_hashes = {}
                for key in ("image", "image2"):
                    raw = np.asarray(observation["pixels"][key])
                    Image.fromarray(raw).save(input_dir / f"{key}_policy_input.png")
                    image_hashes[key] = numeric_array_hash(raw)
                # Use simulator control frequency, not the unrelated dataset sampling FPS.
                fps = float(env._env.env.control_freq)
                for camera in ("agentview", "wrist_camera"):
                    writers.append(imageio.get_writer(video_dir / f"{camera}.mp4", fps=fps,
                                                     codec="libx264", quality=8))

                def save_frame(obs, final=False):
                    # Display orientation is separate from unchanged input tensors.
                    main = np.asarray(obs["pixels"]["image"])[::-1, ::-1].copy()
                    wrist = np.asarray(obs["pixels"]["image2"])
                    for writer, frame in zip(writers, (main, wrist)):
                        writer.append_data(frame)
                    if final:
                        Image.fromarray(main).save(trial_dir / "final_agentview.png")
                        Image.fromarray(wrist).save(trial_dir / "final_wrist.png")

                save_frame(observation)
                success = False
                terminated = truncated = False
                max_steps = 105 if smoke else spec["max_episode_steps"]
                assert env._max_episode_steps == spec["max_episode_steps"]
                with torch.inference_mode():
                    for index in range(max_steps):
                        current_step[0] = index
                        batch = add_batch_dim_to_nested_robot_state(preprocess_observation(observation))
                        batch["task"] = [str(env.task_description)]
                        action = policy.select_action(pre(env_pre(batch)))
                        if index == 0:
                            queue = policy._action_queue if cfg.type == "act" else policy._queues[ACTION]
                            assert len(queue) == cfg.n_action_steps - 1, len(queue)
                        action = env_post({ACTION: post(action)})[ACTION]
                        action_np = action.detach().cpu().numpy().reshape(-1)
                        assert action_np.shape == (7,) and np.isfinite(action_np).all()
                        actions.append(action_np.copy())
                        observation, reward, terminated, truncated, info = env.step(action_np.astype(np.float32))
                        success = bool(info.get("is_success", False))
                        # LiberoEnv auto-resets its simulator on success. Its returned observation
                        # is the PRE-reset final frame, so never render the underlying sim here.
                        save_frame(observation, final=terminated or truncated or index == max_steps - 1)
                        if terminated or truncated:
                            break
            finally:
                for writer in writers:
                    writer.close()
                env.close()
            np.save(trial_dir / "actions.npy", np.asarray(actions, dtype=np.float32))
            np.savetxt(trial_dir / "actions.csv", np.asarray(actions), delimiter=",",
                       header="dx,dy,dz,drx,dry,drz,gripper", comments="")
            expected_steps = list(range(0, len(actions), cfg.n_action_steps))
            assert [item["environment_step"] for item in trace] == expected_steps
            write_json(trial_dir / "inference_events.json", trace)
            row = {"run_id": spec["run_id"], "profile": name, "checkpoint_step": step,
                   "checkpoint_sha256": weight_hash, "task_id": task, "trial": trial, "seed": seed,
                   "init_state_id": trial, "initial_state_sha256": init_hash,
                   "initial_image_sha256": image_hashes, "success": success, "steps": len(actions),
                   "terminated": bool(terminated), "truncated": bool(truncated), "fps": fps,
                   "policy_calls": len(trace), "wall_seconds": time.monotonic() - started,
                   "success_criterion": "LIBERO environment check_success()",
                   "task_description": str(env.task_description),
                   "video_timebase": "simulation time; excludes policy inference wall time",
                   "n_obs_steps": cfg.n_obs_steps, "horizon": horizon, "n_action_steps": cfg.n_action_steps,
                   "smoke_only": smoke, "finished_at": now()}
            write_json(completed, row)
            rows.append(row)
            print(f"{name} step={step} task={task} trial={trial} success={success} steps={len(actions)}", flush=True)
    assert len(rows) == len(task_ids) * trials
    write_json(output / "summary.json", {"profile": name, "step": step, "smoke_only": smoke,
               "episodes": len(rows), "successes": sum(r["success"] for r in rows), "results": rows})


def summarize(spec):
    base = root_for(spec)
    records = []
    episode_rows = []
    task_rows = []
    outcomes = {}
    paired = {}
    for path in sorted((base / "evaluation").glob("*/step_*/summary.json")):
        data = read_json(path)
        assert not data["smoke_only"]
        assert len(data["results"]) == len(spec["task_ids"]) * spec["trials_per_task"]
        for row in data["results"]:
            pair = (row["task_id"], row["trial"])
            signature = (row["seed"], row["initial_state_sha256"], row["initial_image_sha256"])
            if pair in paired and paired[pair] != signature:
                raise RuntimeError(f"Initial state/image mismatch: {pair} in {path}")
            paired[pair] = signature
            episode_rows.append({k: row[k] for k in ("profile", "checkpoint_step", "task_id", "trial",
                                                      "seed", "init_state_id", "success", "steps", "policy_calls")})
        outcomes[(data["profile"], data["step"])] = {
            (r["task_id"], r["trial"]): bool(r["success"]) for r in data["results"]}
        for task in spec["task_ids"]:
            selected = [r for r in data["results"] if r["task_id"] == task]
            task_rows.append({"profile": data["profile"], "checkpoint_step": data["step"],
                              "task_id": task, "successes": sum(r["success"] for r in selected),
                              "episodes": len(selected)})
        records.append({"profile": data["profile"], "checkpoint_step": data["step"],
                        "successes": data["successes"], "episodes": data["episodes"],
                        "success_rate": data["successes"] / data["episodes"]})
    with (base / "results.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["profile", "checkpoint_step", "successes", "episodes", "success_rate"])
        writer.writeheader()
        writer.writerows(records)
    write_json(base / "paired_initial_states.json", {"verified_cases": len(paired),
               "complete_evaluations": len(records), "expected_evaluations": len(spec["profiles"]) * 2,
               "all_completed_evaluations_match": True, "updated_at": now()})
    comparisons = []
    pairs_to_compare = spec.get("comparison_pairs", [
        ("act_h64_a32_o1", "diffusion_h64_a32_o1"),
        ("act_h100_a100_o1_reference", "diffusion_h100_a100_o1"),
        ("act_h64_a32_o1", "act_h100_a100_o1_reference"),
        ("diffusion_h64_a32_o1", "diffusion_h100_a100_o1")])
    for step in spec["checkpoint_steps"]:
        for a, b in pairs_to_compare:
            if (a, step) not in outcomes or (b, step) not in outcomes:
                continue
            left, right = outcomes[(a, step)], outcomes[(b, step)]
            assert left.keys() == right.keys()
            comparisons.append({"checkpoint_step": step, "profile_a": a, "profile_b": b,
                "both_success": sum(left[k] and right[k] for k in left),
                "a_only_success": sum(left[k] and not right[k] for k in left),
                "b_only_success": sum(not left[k] and right[k] for k in left),
                "both_failure": sum(not left[k] and not right[k] for k in left)})
    for filename, items in [("episodes.csv", episode_rows), ("per_task.csv", task_rows),
                            ("paired_comparisons.csv", comparisons)]:
        if items:
            with (base / filename).open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(items[0]))
                writer.writeheader()
                writer.writerows(items)


def mirror(spec, remote, remote_project, interval):
    """Run on the workstation; copy evidence, never model weights or source data.

    No remote command execution is needed. rsync reads the explicitly supplied
    experiment folder. On disconnection it retries; no files are deleted.
    """
    base = root_for(spec)
    base.mkdir(parents=True, exist_ok=True)
    source = f"{remote}:{remote_project.rstrip('/')}/results/{spec['run_id']}/"
    command = ["rsync", "-s", "-a", "--partial-dir=.rsync-partial", "--timeout=120",
               "-e", "ssh -o BatchMode=yes -o ConnectTimeout=15",
               "--exclude=training/", "--exclude=smoke/", "--exclude=queue.lock",
               "--exclude=*.safetensors", "--exclude=*.pt", source, str(base) + "/"]
    with (base / "mirror.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        while True:
            try:
                result = subprocess.run(command, timeout=600, check=False)
                returncode = result.returncode
            except (subprocess.TimeoutExpired, OSError) as exc:
                print(f"{now()} sync retry: {exc}", flush=True)
                returncode = -1
            state_file = base / "queue_status.json"
            state = read_json(state_file).get("state") if state_file.exists() else None
            write_json(base / "mirror_status.json", {"updated_at": now(), "returncode": returncode,
                       "remote_queue_state": state, "weights_excluded": True})
            print(f"{now()} synchronized rc={returncode}, queue={state}", flush=True)
            if returncode == 0 and state in ("complete", "failed", "superseded"):
                return
            time.sleep(interval)


def smoke(spec):
    prepare(spec)
    for name, profile in spec["profiles"].items():
        if profile.get("existing_training"):
            continue
        marker = root_for(spec) / "smoke_evaluation" / name / "step_000002" / "summary.json"
        if marker.exists():
            continue
        if not (root_for(spec) / "smoke" / name / "train_complete.json").exists():
            run_child(spec, ["train", "--profile", name, "--smoke"], f"smoke_train_{name}")
        run_child(spec, ["evaluate", "--profile", name, "--step", "2", "--smoke"], f"smoke_eval_{name}")
    signatures = []
    paths = [root_for(spec) / "smoke_evaluation" / name / "step_000002" / "summary.json"
             for name, profile in spec["profiles"].items() if not profile.get("existing_training")]
    if spec.get("smoke_initial_state_reference"):
        paths.append(ROOT / spec["smoke_initial_state_reference"])
    for path in paths:
        row = read_json(path)["results"][0]
        signatures.append((row["seed"], row["initial_state_sha256"], row["initial_image_sha256"]))
    assert signatures and all(item == signatures[0] for item in signatures)
    write_json(root_for(spec) / "smoke_passed.json", {"finished_at": now(),
               "checks": ["2 real training steps at batch 8", "checkpoint parameter equality",
                          "two camera observation preprocessing", "configured observation history length",
                          "raw horizon and exact action queue length",
                          "finite actions", "105 simulator steps (unless terminal) and encoded videos",
                          "actual re-inference cadence after 32 or 100 executed actions",
                          "identical initial simulator state and both camera images across all smoke profiles",
                          "Diffusion actual U-Net downsampling structure"]})


def queue(spec):
    base = root_for(spec)
    if (base / "superseded_by.json").exists():
        raise RuntimeError("This queue was superseded; use the revised two-observation specification")
    if not (base / "smoke_passed.json").exists():
        raise RuntimeError("All configured smoke tests must pass before the long queue")
    with (base / "queue.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            shutil.copy2(Path(__file__), base / "sources" / "horizon_ablation.py")
            write_json(base / "runner_version.json", {"started_at": now(), "sha256": sha256(__file__)})
            # Check the reused reference and paired initial states early.
            order = spec.get("queue_order", ["act_h64_a32_o1", "act_h100_a100_o1_reference",
                                             "diffusion_h64_a32_o1", "diffusion_h100_a100_o1"])
            assert set(order) == set(spec["profiles"])
            for name in order:
                profile = spec["profiles"][name]
                if profile.get("training_complete_marker") and not (ROOT / profile["training_complete_marker"]).exists():
                    raise RuntimeError(f"Adopted training is not complete: {name}")
                if not profile.get("existing_training") and not (base / "training" / name / "train_complete.json").exists():
                    write_json(base / "queue_status.json", {"state": "training", "profile": name,
                               "started_at": now(), "pid": os.getpid()})
                    run_child(spec, ["train", "--profile", name], f"train_{name}")
                for step in spec["checkpoint_steps"]:
                    output = base / "evaluation" / name / f"step_{step:06d}"
                    if not (output / "summary.json").exists():
                        write_json(base / "queue_status.json", {"state": "evaluating", "profile": name,
                                   "checkpoint_step": step, "started_at": now(), "pid": os.getpid()})
                        run_child(spec, ["evaluate", "--profile", name, "--step", str(step)],
                                  f"eval_{name}_{step}")
                    summarize(spec)
            write_json(base / "queue_status.json", {"state": "complete", "finished_at": now(),
                       "evaluations": len(spec["profiles"]) * len(spec["checkpoint_steps"])})
        except BaseException as exc:
            write_json(base / "queue_status.json", {"state": "failed", "error": str(exc),
                       "finished_at": now(), "traceback": traceback.format_exc()})
            raise


def process_identity(pid):
    """Read only a specified process. Start ticks protect against PID reuse."""
    directory = Path("/proc") / str(pid)
    try:
        stat = (directory / "stat").read_text().rsplit(")", 1)[1].split()
        args = (directory / "cmdline").read_bytes().decode().split("\0")
        return {"pid": int(pid), "parent_pid": int(stat[1]), "state": stat[0],
                "start_ticks": stat[19], "args": [a for a in args if a]}
    except FileNotFoundError:
        return None


def matching_process(identity):
    current = process_identity(identity["pid"])
    if not current or current["start_ticks"] != identity["start_ticks"]:
        return None
    return current


def signal_exact_process(identity, sig):
    if not matching_process(identity):
        raise RuntimeError(f"Process {identity['pid']} exited or changed; refusing to signal it")
    os.kill(identity["pid"], sig)


def handoff(spec, previous_queue_pid, previous_train_pid):
    """Adopt an in-flight ACT run without restarting it or changing its schedule.

    Suspend ONLY the old coordinator to prevent its obsolete Diffusion jobs.
    Briefly suspend the ACT training parent for GPU smoke tests, then resume it
    in a finally block. When ACT has finished, retire the old frozen coordinator
    and run the revised queue. Never signal a process group or another session.
    """
    prepare(spec)
    base = root_for(spec)
    adoption = spec["adopt_inflight"]
    old_base = ROOT / "results" / adoption["source_run_id"]
    name = adoption["profile"]
    complete = ROOT / spec["profiles"][name]["training_complete_marker"]
    with (base / "handoff.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        record_path = base / "handoff.json"
        if record_path.exists():
            record = read_json(record_path)
            assert record["previous_queue"]["pid"] == previous_queue_pid
            assert record["previous_training"]["pid"] == previous_train_pid
        else:
            old_status = read_json(old_base / "queue_status.json")
            assert old_status["state"] == "training" and old_status["profile"] == name
            assert old_status["pid"] == previous_queue_pid
            previous_queue = process_identity(previous_queue_pid)
            previous_training = process_identity(previous_train_pid)
            assert previous_queue and previous_training
            assert previous_queue["args"][-1] == "queue"
            assert any("horizon_ablation.py" in a for a in previous_queue["args"])
            assert previous_training["parent_pid"] == previous_queue_pid
            assert "train" in previous_training["args"] and name in previous_training["args"]
            assert "--smoke" not in previous_training["args"]
            record = {"started_at": now(), "source_run_id": adoption["source_run_id"],
                      "target_run_id": spec["run_id"], "previous_queue": previous_queue,
                      "previous_training": previous_training, "training_restarted": False}
            write_json(record_path, record)
        old_queue = record["previous_queue"]
        old_train = record["previous_training"]

        def update_state(state, **extra):
            write_json(base / "queue_status.json", {"state": state, "updated_at": now(),
                       "profile": name, "pid": os.getpid(), **extra})

        def snapshot_act_evidence():
            target = base / "inherited_training" / name
            target.mkdir(parents=True, exist_ok=True)
            shutil.copy2(old_base / "logs" / f"train_{name}.log", target / "training.log")
            for filename in ("experiment.json", "provenance.json", "runner_version.json"):
                shutil.copy2(old_base / filename, target / filename)
            if complete.exists():
                shutil.copy2(complete, target / "train_complete.json")

        try:
            if matching_process(old_queue):
                signal_exact_process(old_queue, signal.SIGSTOP)
                time.sleep(0.2)
                assert matching_process(old_queue)["state"] in ("T", "t")
            write_json(old_base / "superseded_by.json", {"run_id": spec["run_id"], "at": now(),
                       "cancelled_profiles": ["diffusion_h64_a32_o1", "diffusion_h100_a100_o1"],
                       "act_training_preserved": True})
            update_state("verifying_two_observation_profiles", previous_training_pid=previous_train_pid)
            paused = False
            try:
                if not (base / "smoke_passed.json").exists():
                    current = matching_process(old_train)
                    if current and current["state"] != "Z":
                        signal_exact_process(old_train, signal.SIGSTOP)
                        paused = True
                        record["training_paused_for_smoke_at"] = now()
                        write_json(record_path, record)
                    smoke(spec)
            finally:
                if paused and matching_process(old_train):
                    signal_exact_process(old_train, signal.SIGCONT)
                    record["training_resumed_at"] = now()
                    write_json(record_path, record)
            update_state("waiting_for_existing_act_training", previous_training_pid=previous_train_pid)
            while True:
                snapshot_act_evidence()
                current = matching_process(old_train)
                if complete.exists() and (not current or current["state"] == "Z"):
                    break
                if not current or current["state"] == "Z":
                    raise RuntimeError("Adopted ACT process exited without its training-complete marker")
                if current["state"] in ("T", "t"):
                    raise RuntimeError("Adopted ACT is paused unexpectedly; refusing to proceed")
                time.sleep(30)
            for step in spec["checkpoint_steps"]:
                cp = checkpoint_path(spec, name, step)
                assert (cp / "model.safetensors").is_file()
                write_json(base / "checkpoint_configs" / name / f"step_{step:06d}.json",
                           read_json(cp / "train_config.json"))
            # The training child has finished. Retire only its frozen coordinator;
            # it must never wake and launch obsolete one-observation jobs.
            if matching_process(old_queue):
                assert matching_process(old_queue)["state"] in ("T", "t")
                signal_exact_process(old_queue, signal.SIGKILL)
            record["handoff_complete_at"] = now()
            write_json(record_path, record)
            write_json(old_base / "queue_status.json", {"state": "superseded", "at": now(),
                       "next_run_id": spec["run_id"], "act_training_complete": True})
            queue(spec)
        except BaseException as exc:
            update_state("failed", error=str(exc), traceback=traceback.format_exc(),
                         previous_queue_left_frozen=bool(matching_process(old_queue)))
            raise


def main():
    global SPEC_PATH
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, default=SPEC_PATH)
    parser.add_argument("command", choices=["prepare", "smoke", "train", "evaluate", "queue", "summarize", "mirror", "handoff"])
    parser.add_argument("--profile")
    parser.add_argument("--step", type=int)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--remote", help="SSH host for the optional mirror command")
    parser.add_argument("--remote-project")
    parser.add_argument("--interval", type=int, default=300)
    parser.add_argument("--previous-queue-pid", type=int)
    parser.add_argument("--previous-train-pid", type=int)
    args = parser.parse_args()
    SPEC_PATH = args.spec.resolve()
    spec = read_json(SPEC_PATH)
    for profile in spec["profiles"].values(): validate_profile(profile)
    minutes = spec.get("max_minutes")
    if minutes is not None:
        if not isinstance(minutes,(int,float)) or not 0 < minutes <= 1440: raise ValueError("max_minutes: (0,1440]")
        # A process-group wall budget for this invocation, including any training children.
        if not os.environ.get("HORIZON_BUDGET_ACTIVE"):
            env=dict(os.environ,HORIZON_BUDGET_ACTIVE="1")
            raise SystemExit(subprocess.call(["timeout","--signal=TERM","--kill-after=60s",f"{minutes}m",sys.executable,*sys.argv],env=env))
    if args.command == "mirror":
        if not args.remote or not args.remote_project or not args.remote_project.startswith("/") or args.interval < 30:
            parser.error("mirror requires an absolute --remote-project and interval >= 30")
        return mirror(spec, args.remote, args.remote_project, args.interval)
    if args.command == 'prepare':new_output(ROOT/'results'/spec['run_id'])
    environment(spec)
    if args.command == "handoff":
        if not args.previous_queue_pid or not args.previous_train_pid:
            parser.error("handoff requires explicit previous queue and training process IDs")
        def interrupted(signum, frame):
            raise KeyboardInterrupt(f"Handoff interrupted by signal {signum}")
        signal.signal(signal.SIGTERM, interrupted)
        signal.signal(signal.SIGHUP, interrupted)
        handoff(spec, args.previous_queue_pid, args.previous_train_pid)
    elif args.command == "train":
        train(spec, args.profile, args.smoke)
    elif args.command == "evaluate":
        evaluate(spec, args.profile, args.step, args.smoke)
    else:
        globals()[args.command](spec)


if __name__ == "__main__":
    main()
