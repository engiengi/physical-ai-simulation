"""Freeze an Isaac Sim observation, then execute the exact 96 imagined targets.

The model runs separately. Copy input/ to its machine, run four latent-feedback
chunks, and copy actions.npy back to generated/actions.npy. No simulator step
occurs while waiting, so prediction and execution share the identical start.
"""

from pathlib import Path as _RunPath
import sys as _run_sys
_run_sys.path.insert(0, str(next(p for p in _RunPath(__file__).resolve().parents if (p / "course_runs.py").is_file())))
from course_runs import new_output, latest_output

from pathlib import Path
import argparse
import hashlib
import importlib.util
import json
import sys
import time

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "pyproject.toml").is_file())
sys.path.insert(0, str(ROOT / "src"))
from wam.common.io import write_json


def executable_actions(predicted):
    import numpy as np
    predicted = np.asarray(predicted)
    if predicted.shape != (96, 8) or not np.isfinite(predicted).all():
        raise ValueError("Require exactly 96 finite joint7/gripper1 targets")
    result = predicted.copy()
    result[:, -1] = (result[:, -1] > .5).astype(result.dtype)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scene", type=int, choices=[1, 2, 3], default=1)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--wait-seconds", type=int, default=1800)
    p.add_argument("--livestream", action="store_true")
    p.add_argument("--record-video", action="store_true")
    a = p.parse_args()
    if a.livestream:
        from wam.common.live_practice import require_stream_host
        require_stream_host(p)
    a.output = a.output.resolve()
    a.output = new_output(a.output)
    # Load the pinned Warp wheel before Kit can select its bundled Warp 1.7.1.
    # Warp >=1.8.1 fixes cuDeviceGetUuid on R580 and newer CUDA drivers.
    import warp
    warp.init()
    from isaaclab.app import AppLauncher
    app_parser = argparse.ArgumentParser()
    AppLauncher.add_app_launcher_args(app_parser)
    cli = app_parser.parse_args([])
    cli.enable_cameras = cli.headless = True
    from wam.common.live_practice import configure_launcher, LivePractice
    if a.livestream: configure_launcher(cli)
    app = AppLauncher(cli)
    live=LivePractice(app.app,"Exercise 3-4 | Same actions") if a.livestream else None
    env, writers = None, {}
    summary = {"status": "starting", "scene": a.scene, "seed": a.seed,
               "mode": "same_initial_state_fixed_96_actions", "success": None}
    try:
        import numpy as np
        import torch
        import gymnasium as gym
        import sim_evals.environments
        from isaaclab_tasks.utils import parse_env_cfg
        from PIL import Image
        from openpi_client import image_tools
        from wam.common.optional_video import video
        StreamVideo = lambda *args, **kwargs: video(a.record_video, *args, **kwargs)
        sys.path.insert(0, str(ROOT / "external/dreamzero/eval_utils"))
        spec = importlib.util.spec_from_file_location("official_sim", ROOT / "external/dreamzero/eval_utils/run_sim_eval.py")
        official = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(official)
        # These two official methods are pure observation helpers; no socket.
        client = object.__new__(official.DreamZeroJointPosClient)
        cfg = parse_env_cfg("DROID", device=cli.device, num_envs=1, use_fabric=True)
        cfg.set_scene(a.scene)
        env = gym.make("DROID", cfg=cfg)
        obs, _ = env.reset(seed=a.seed)
        obs, _ = env.reset(seed=a.seed)
        initial = client._extract_observation(obs)
        dt = float(env.unwrapped.step_dt)
        assert abs(dt - 1 / 15) < 1e-6
        instruction = {1: "put the cube in the bowl", 2: "pick up the can and put it in the mug", 3: "put the banana in the bin"}[a.scene]
        input_dir = a.output / "input"
        input_dir.mkdir()
        cameras = {}
        hashes = {}
        for name, key in [("exterior_1", "right_image"), ("exterior_2", "left_image"), ("wrist", "wrist_image")]:
            raw = initial[key]
            Image.fromarray(raw).save(input_dir / f"original_{name}.png")
            model_image = image_tools.resize_with_pad(raw, 180, 320)
            Image.fromarray(model_image).save(input_dir / f"{name}.png")
            cameras[name] = {"path": f"{name}.png"}
            hashes[name] = hashlib.sha256(model_image.tobytes()).hexdigest()
            writers[key] = StreamVideo(a.output / "input_video" / f"observed_{key}.mp4", raw.shape, 15)
        writers["rollout"] = StreamVideo(a.output / "rollout_video/executed_three_views.mp4", client.visualize(obs).shape, 15)
        state = np.concatenate([np.zeros(6), initial["gripper_position"].reshape(-1), initial["joint_position"].reshape(-1)])
        write_json(input_dir / "observation.json", {"schema_version": 1, "instruction": instruction,
            "cameras": cameras, "state": state, "state_layout": "droid_cartesian6_gripper1_joint7",
            "extra": {"cartesian": "unused dummy, matching official joint-position client"}})
        summary.update(status="waiting_for_generated_actions", control_dt=dt,
            input_hashes=hashes, initial_state=state, instruction=instruction,
            simulator_steps_during_prediction=0, initial_state_preserved_without_reset=True)
        write_json(a.output / "result.json", summary)
        print("INITIAL_OBSERVATION_READY", flush=True)
        deadline = time.monotonic() + a.wait_seconds
        action_path = a.output / "generated/actions.npy"
        # A separate ready marker prevents reading a partially copied npy file.
        while not (a.output / "generated/READY").exists():
            if time.monotonic() > deadline:
                raise TimeoutError("Model output was not delivered within wait-seconds")
            if live: env.unwrapped.sim.render()
            else: time.sleep(.5)
        predicted = np.load(action_path)
        actions = executable_actions(predicted)
        np.save(a.output / "executed_actions.npy", actions)
        current = client._extract_observation(obs)
        assert all(np.array_equal(initial[k], current[k]) for k in initial)
        started = time.perf_counter()
        trace = []
        for step in range(97):
            if live: live.gate(env.unwrapped.sim.render, f"Action {step}/96")
            current = client._extract_observation(obs)
            for key in ("right_image", "left_image", "wrist_image"):
                writers[key].write(current[key])
            writers["rollout"].write(client.visualize(obs))
            row = {"step": step, "simulation_seconds": step * dt,
                "joint_position": current["joint_position"], "gripper_position": current["gripper_position"],
                "object_positions_world": {k: v.data.root_pos_w[0].cpu().tolist() for k,v in env.unwrapped.scene.rigid_objects.items()}}
            trace.append(row)
            if a.record_video and step % 3 == 0:
                for key in ("right_image", "left_image", "wrist_image"):
                    dest = a.output / "aligned_frames" / key
                    dest.mkdir(parents=True, exist_ok=True)
                    Image.fromarray(current[key]).save(dest / f"frame_{step // 3:03}.png")
            if step == 96:
                break
            obs, _, term, trunc, info = env.step(torch.tensor(actions[step])[None])
            if bool(term) or bool(trunc):
                raise RuntimeError("Unexpected termination/reset during fixed-action execution")
        write_json(a.output / "state_trace.json", trace)
        summary.update(status="completed", executed_steps=96, recorded_frames=97 if a.record_video else 0,
            simulation_seconds=96 * dt, rollout_wall_seconds=time.perf_counter()-started,
            action_sha256=hashlib.sha256(predicted.tobytes()).hexdigest(),
            exact_joint_targets=True, gripper_transform="official >0.5 binarization",
            subsequent_model_observations=0, replan_count=0,
            note="6.4s prediction-consistency diagnostic, not full-task success evaluation")
        if live: live.hold(env.unwrapped.sim.render)
    except BaseException as exc:
        summary.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        for writer in writers.values():
            writer.close()
        write_json(a.output / "result.json", summary)
        if env is not None:
            env.close()
        app.app.close()


if __name__ == "__main__":
    main()
