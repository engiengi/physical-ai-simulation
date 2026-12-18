
# Direct-file execution and editable installs share one project root.
from pathlib import Path as _WamPath
import sys as _wam_sys
_wam_root = next(p for p in _WamPath(__file__).resolve().parents if (p / "pyproject.toml").is_file() and (p / "configs").is_dir())
_wam_sys.path.insert(0, str(_wam_root / "src"))
"""IsaacLab worker using the official DreamZero simulator client; no replacement policy."""
import argparse
import importlib.util
import signal
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = _wam_root
sys.path.insert(0, str(ROOT))
from wam.common.io import environment, write_json


def explicit_success(info):
    """A timeout/termination is not task success."""
    import numpy as np
    for key in ("success", "is_success", "task_success"):
        if isinstance(info, dict) and key in info:
            value = info[key]
            if hasattr(value, "detach"):
                value = value.detach().cpu().numpy()
            value = np.asarray(value)
            if value.size == 1 and value.dtype.kind == "b":
                return bool(value.reshape(-1)[0]), f"environment info.{key}"
    return None, None


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scene", type=int, required=True)
    p.add_argument("--episodes", type=int, required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--host", required=True)
    p.add_argument("--port", type=int, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--artifact-root", type=Path)
    p.add_argument("--max-steps", type=int, help="Bounded pilot only; omit for the full official episode")
    p.add_argument("--episode-seconds", type=float, help="Extended diagnostic duration with a one-second auto-reset guard")
    p.add_argument("--stop-file", type=Path, help="Stop between actions/requests and preserve partial evidence")
    p.add_argument("--action-steps", type=int, default=8, choices=range(1,25), help="Actions executed before a fresh observation (1..24)")
    p.add_argument("--request-timeout", type=float, default=600)
    p.add_argument("--livestream", action="store_true")
    p.add_argument("--record-video", action="store_true")
    a = p.parse_args()
    if a.max_steps is not None and a.max_steps < 1:
        p.error("max-steps must be positive")
    if a.episode_seconds is not None and not (0 < a.episode_seconds <= 300):
        p.error("episode-seconds must be in (0, 300]")
    def stop_signal(signum, frame):
        raise InterruptedError(f"Signal {signum}: preserve partial rollout")
    signal.signal(signal.SIGTERM, stop_signal)
    a.output.mkdir(parents=True, exist_ok=True)
    write_json(a.output / "environment.json", environment())
    # Load the pinned Warp wheel before Kit can select its bundled Warp 1.7.1.
    # Warp >=1.8.1 fixes cuDeviceGetUuid on R580 and newer CUDA drivers.
    import warp
    warp.init()
    from isaaclab.app import AppLauncher
    app_parser = argparse.ArgumentParser()
    AppLauncher.add_app_launcher_args(app_parser)
    app_args = app_parser.parse_args([])
    app_args.enable_cameras, app_args.headless = True, True
    from wam.common.live_practice import configure_launcher, LivePractice, wait_for_call
    if a.livestream: configure_launcher(app_args)
    launcher = AppLauncher(app_args)
    live=LivePractice(launcher.app,"Exercise 3-5 | DreamZero closed loop") if a.livestream else None
    env = None
    try:
        import torch
        import numpy as np
        import gymnasium as gym
        import sim_evals.environments  # registers DROID after Isaac app launch
        from isaaclab_tasks.utils import parse_env_cfg
        from PIL import Image
        from wam.common.optional_video import video
        StreamVideo = lambda *args, **kwargs: video(a.record_video, *args, **kwargs)
        from wam.common.websocket_client import pack
        sys.path.insert(0, str(ROOT / "external/dreamzero/eval_utils"))
        spec = importlib.util.spec_from_file_location("official_dreamzero_sim", ROOT / "external/dreamzero/eval_utils/run_sim_eval.py")
        official = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(official)
        cfg = parse_env_cfg("DROID", device=app_args.device, num_envs=1, use_fabric=True)
        cfg.set_scene(a.scene)
        official_episode_seconds = float(cfg.episode_length_s)
        if a.episode_seconds is not None:
            # Stop ourselves before Isaac Lab's timeout auto-reset, retaining
            # the real final state rather than a new episode's initial state.
            cfg.episode_length_s = a.episode_seconds + 1.0
        env = gym.make("DROID", cfg=cfg)
        instruction = {1: "put the cube in the bowl", 2: "pick up the can and put it in the mug", 3: "put the banana in the bin"}[a.scene]
        client = official.DreamZeroJointPosClient(remote_host=a.host, remote_port=a.port, open_loop_horizon=a.action_steps)
        original_recv = client.client._ws.recv
        def bounded_recv(*args, **kwargs):
            kwargs.setdefault("timeout", a.request_timeout)
            return original_recv(*args, **kwargs)
        client.client._ws.recv = bounded_recv
        summaries = []
        for episode in range(a.episodes):
            folder = a.output / f"episode_{episode:03}"
            folder.mkdir(exist_ok=False)
            record = {"model": "dreamzero_sim", "status": "running", "synthetic": False,
                      "scene": a.scene, "seed": a.seed+episode, "instruction": instruction,
                      "success": None, "success_source": None, "warnings": [], "action_layout": "droid_joint7_gripper1",
                      "started_at_utc": datetime.now(timezone.utc).isoformat(),
                      "control_dt": float(env.unwrapped.step_dt), "max_steps_override": a.max_steps,
                      "official_episode_steps": round(official_episode_seconds / env.unwrapped.step_dt),
                      "official_episode_seconds": official_episode_seconds,
                      "episode_seconds_override": a.episode_seconds,
                      "environment_timeout_seconds": float(cfg.episode_length_s),
                      "executed_actions_match_official_prefix": True,
                      "automatic_task_success_available": False, "action_steps": a.action_steps,
                      "inference_wait_mode": "physics continues with last joint/gripper target; paced by wall time"}
            write_json(folder / "result.json", record)
            original_infer = client.client.infer
            chunks, latencies, actions, writers, observed = [], [], [], {}, {}
            physics_steps=0;hold_steps=0
            before = {f.resolve(): f.stat().st_mtime_ns for f in a.artifact_root.rglob("*.mp4")} if a.artifact_root and a.artifact_root.exists() else {}
            def recorded_infer(request):
                target = folder / "input_frames" / f"chunk_{len(chunks):03}"
                target.mkdir(parents=True)
                (target / "request.msgpack").write_bytes(pack(request))
                for key, value in request.items():
                    if "image" in key:
                        Image.fromarray(value).save(target / (key.split("/")[-1] + ".png"))
                start = time.perf_counter()
                reply = original_infer(request)
                latencies.append(time.perf_counter()-start)
                chunk = np.asarray(reply["actions"] if isinstance(reply, dict) else reply)
                np.save(target / "predicted_actions.npy", chunk)
                chunks.append({"folder": target.name, "start_action_step": len(actions), "predicted_steps": len(chunk)})
                write_json(target / "metadata.json", {
                    "start_action_step": len(actions), "simulation_seconds": physics_steps*env.unwrapped.step_dt,
                    "latency_seconds": latencies[-1], "session_id": client.session_id})
                write_json(folder / "chunks.json", chunks)
                return reply
            client.client.infer = recorded_infer
            try:
                client.reset()
                client.client.reset({})
                obs, _ = env.reset(seed=a.seed+episode)
                obs, _ = env.reset(seed=a.seed+episode)  # second rendering cycle, as in official example
                initial = client._extract_observation(obs)
                (folder / "input_images").mkdir()
                for key in ("right_image", "left_image", "wrist_image"):
                    Image.fromarray(initial[key]).save(folder / "input_images" / f"{key}.png")
                    writers[key] = StreamVideo(folder / "input_video" / f"observed_{key}.mp4",
                                               initial[key].shape, 1/env.unwrapped.step_dt)
                writers["rollout"] = StreamVideo(folder / "rollout_video/executed_three_views.mp4",
                                                   client.visualize(obs).shape, 1/env.unwrapped.step_dt)
                record["session_id"] = client.session_id
                hold_target=np.concatenate([initial['joint_position'].reshape(-1),initial['gripper_position'].reshape(-1)]).copy()
                hold_target[-1]=float(hold_target[-1]>.5)
                def advance_hold():
                    nonlocal obs,physics_steps,hold_steps
                    if not launcher.app.is_running():raise InterruptedError('Simulator closed during inference')
                    if a.stop_file and a.stop_file.exists():raise InterruptedError('Operator stop during inference')
                    if physics_steps >= env.unwrapped.max_episode_length-2:
                        raise InterruptedError('Simulation time budget exhausted while waiting for model; no auto-reset')
                    if a.episode_seconds and physics_steps*env.unwrapped.step_dt >= a.episode_seconds:
                        raise InterruptedError('Student simulation-time budget exhausted during inference')
                    obs,_,term,trunc,info=env.step(torch.as_tensor(hold_target)[None])
                    physics_steps+=1;hold_steps+=1
                    write_json(folder/'wait_trace'/f'{hold_steps:05d}.json',dict(physics_step=physics_steps,
                               simulation_seconds=physics_steps*env.unwrapped.step_dt,held_target=hold_target))
                    if bool(term) or bool(trunc):raise InterruptedError('Episode ended during inference hold')
                start = time.perf_counter()
                limit = min(a.max_steps or env.unwrapped.max_episode_length, env.unwrapped.max_episode_length)
                if a.episode_seconds is not None:
                    limit = min(limit, round(a.episode_seconds / env.unwrapped.step_dt))
                with torch.no_grad():
                    for step in range(limit):
                        if a.stop_file and a.stop_file.exists():
                            raise InterruptedError("Budget/operator stop file present")
                        if live: live.gate(env.unwrapped.sim.render,f"Action {step}; new observation after each prefix")
                        if physics_steps >= env.unwrapped.max_episode_length-2:break
                        if a.episode_seconds and physics_steps*env.unwrapped.step_dt >= a.episode_seconds:break
                        import copy
                        request_obs=copy.deepcopy(obs)
                        observation_step=physics_steps;request_began=time.perf_counter()
                        new_chunk=client.pred_action_chunk is None or client.actions_from_chunk_completed >= client.open_loop_horizon
                        ret = wait_for_call(lambda: client.infer(request_obs,instruction),advance_hold,env.unwrapped.step_dt) if new_chunk else client.infer(request_obs,instruction)
                        observation_age_seconds=time.perf_counter()-request_began
                        write_json(folder/'observation_age'/f'{step:04d}.json',dict(new_chunk=new_chunk,
                            observation_wall_age_seconds=observation_age_seconds,
                            observation_sim_age_seconds=(physics_steps-observation_step)*env.unwrapped.step_dt))
                        action = np.asarray(ret["action"]).copy()
                        expected = np.asarray(client.pred_action_chunk[client.actions_from_chunk_completed-1]).copy()
                        expected[-1] = float(expected[-1] > .5)
                        if not np.isfinite(action).all() or not np.allclose(action, expected, rtol=0, atol=1e-7):
                            record["executed_actions_match_official_prefix"] = False
                            raise ValueError("Action differs from the official chunk prefix/gripper binarization")
                        observed = client._extract_observation(obs)
                        writers["rollout"].write(ret["viz"])
                        for key in ("right_image", "left_image", "wrist_image"):
                            writers[key].write(observed[key])
                        objects = {name: obj.data.root_pos_w[0].detach().cpu().tolist()
                                   for name, obj in env.unwrapped.scene.rigid_objects.items()}
                        write_json(folder / "state_trace" / f"step_{step:04}.json", {
                            "control_step": step, "simulation_seconds": physics_steps*env.unwrapped.step_dt,
                            "joint_position": observed["joint_position"], "gripper_position": observed["gripper_position"],
                            "executed_action": action, "object_positions_world": objects,
                            "object_quaternions_wxyz": {name: obj.data.root_quat_w[0].detach().cpu().tolist()
                                for name, obj in env.unwrapped.scene.rigid_objects.items()},
                            "object_velocities_world": {name: obj.data.root_vel_w[0].detach().cpu().tolist()
                                for name, obj in env.unwrapped.scene.rigid_objects.items()},
                            "chunk_index": len(chunks)-1, "chunk_offset": client.actions_from_chunk_completed-1})
                        obs, _, term, trunc, info = env.step(torch.tensor(ret["action"])[None])
                        physics_steps+=1;hold_target=action.copy()
                        actions.append(action)
                        np.save(folder / "actions.npy", np.stack(actions))
                        record.update(executed_steps=len(actions), inference_requests=len(chunks), physics_steps=physics_steps,hold_steps=hold_steps)
                        write_json(folder / "result.json", record)
                        success, evidence = explicit_success(info)
                        if success is not None and record["success"] is not True:
                            record.update(success=success, success_source=evidence)
                        if bool(term) or bool(trunc):
                            record["terminal_frame_omitted"] = "step may return auto-reset observation"
                            record.update(terminated=bool(term), truncated=bool(trunc))
                            break
                record["rollout_wall_seconds"] = time.perf_counter()-start
                if not record.get("terminated") and not record.get("truncated"):
                    observed = client._extract_observation(obs)
                    writers["rollout"].write(client.visualize(obs))
                    for key in ("right_image", "left_image", "wrist_image"):
                        writers[key].write(observed[key])
                    write_json(folder / "final_state.json", {
                        "simulation_seconds": physics_steps*env.unwrapped.step_dt,
                        "joint_position": observed["joint_position"],
                        "gripper_position": observed["gripper_position"],
                        "object_positions_world": {name: obj.data.root_pos_w[0].detach().cpu().tolist()
                            for name, obj in env.unwrapped.scene.rigid_objects.items()},
                        "object_quaternions_wxyz": {name: obj.data.root_quat_w[0].detach().cpu().tolist()
                            for name, obj in env.unwrapped.scene.rigid_objects.items()},
                        "object_velocities_world": {name: obj.data.root_vel_w[0].detach().cpu().tolist()
                            for name, obj in env.unwrapped.scene.rigid_objects.items()},
                        "auto_reset": False})
                client.client.reset({})  # flush server prediction video
                np.save(folder / "actions.npy", np.stack(actions))
                copied = []
                if a.artifact_root and a.artifact_root.exists():
                    for path in a.artifact_root.rglob("*.mp4"):
                        if before.get(path.resolve()) != path.stat().st_mtime_ns:
                            dest = folder / "result_video" / path.relative_to(a.artifact_root)
                            dest.parent.mkdir(parents=True, exist_ok=True)
                            shutil.copy2(path, dest)
                            copied.append(dest.relative_to(folder).as_posix())
                write_json(folder / "alignment.json", {"chunks": chunks, "executed_actions": "actions.npy",
                    "same_policy_rollout": True, "model_action_prefix_verified": record["executed_actions_match_official_prefix"], "hold_steps": hold_steps, "pixel_alignment_verified": False,
                    "note": "Selected action prefixes with gripper binarization; held-target physics also runs during inference. Include wait_trace when comparing physical trajectories. Predicted futures are not ground truth aligned."})
                record.update(status="completed", future_videos=copied, inference_latencies=latencies,
                              latency_seconds=float(np.mean(latencies)) if latencies else None,
                              full_official_episode=a.episode_seconds is None and len(actions) == int(env.unwrapped.max_episode_length))
                if record["success"] is None:
                    record["warnings"].append("No explicit task-success signal; timeouts are not success labels. Manual rollout annotation required.")
            except BaseException as exc:
                record.update(status="interrupted" if isinstance(exc, (InterruptedError, KeyboardInterrupt)) else "failed",
                              error=f"{type(exc).__name__}: {exc}")
                raise
            finally:
                client.client.infer = original_infer
                for writer in writers.values():
                    try:
                        writer.close()
                    except Exception as exc:
                        record["warnings"].append(f"Video finalization: {exc}")
                        record["status"] = "failed"
                if actions:
                    np.save(folder / "actions.npy", np.stack(actions))
                record.update(finished_at_utc=datetime.now(timezone.utc).isoformat(),
                              executed_steps=len(actions), inference_requests=len(chunks),physics_steps=physics_steps,hold_steps=hold_steps,
                              video_frames={key: writer.frames for key, writer in writers.items()})
                for key, value in observed.items():
                    if key.endswith("_image"):
                        Image.fromarray(value).save(folder / "input_images" / f"last_observed_{key}.png")
                write_json(folder / "result.json", record)
                from wam.common.visualization import render_run
                render_run(folder)
            summaries.append(record)
        write_json(a.output / "scene_summary.json", summaries)
        if live: live.hold(env.unwrapped.sim.render)
    except BaseException as exc:
        # Kit shutdown may suppress the pending exception and return exit code 0.
        # Persist startup/connection failures before closing the application.
        import traceback
        write_json(a.output / "worker_error.json", {
            "error": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc(),
        })
        traceback.print_exc()
        sys.stderr.flush()
        raise
    finally:
        if env is not None:
            env.close()
        launcher.app.close()


if __name__ == "__main__":
    main()
