
from pathlib import Path as _RunPath
import sys as _run_sys
_run_sys.path.insert(0, str(next(p for p in _RunPath(__file__).resolve().parents if (p / "course_runs.py").is_file())))
from course_runs import new_output, latest_output


# Direct-file execution and editable installs share one project root.
from pathlib import Path as _WamPath
import sys as _wam_sys
_wam_root = next(p for p in _WamPath(__file__).resolve().parents if (p / "pyproject.toml").is_file() and (p / "configs").is_dir())
_wam_sys.path.insert(0, str(_wam_root / "src"))
"""Five-trial Stove evaluation using the pinned official policy and LIBERO loop.

Adds recording, not a different controller. This is not the official 50-trial score.
"""
import argparse
import os
import sys
import time
import subprocess
from importlib.metadata import version
from pathlib import Path

ROOT = _wam_root
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "external/openwam"))
sys.path.insert(0, str(ROOT / "external/openwam/benchmarks/libero"))
import numpy as np
import yaml
from PIL import Image
from wam.common.io import write_json, environment, sha256
from wam.common.stream_video import StreamVideo
from wam.common.clock_audit import audit_clock, clock_is_usable
from single_eval import _write_libero_config, _make_env_with_randomization_retries
from openwam2libero_interface import OpenWAMLiberoPolicy


class RecordingPolicy(OpenWAMLiberoPolicy):
    def _maybe_debug(self, obs, payload, model_action, action):
        self.records.append({"step": self._step, "state_eef10": payload["state"],
            "model_action_eef10": model_action, "executed_action7": action,
            "request_wall_time_ns": time.time_ns()})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--port", type=int, default=8848)
    p.add_argument("--trials", type=int, default=5)
    p.add_argument("--inference-horizon",type=int,choices=range(1,11),default=10)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--clock-host", help="'local' when server shares this host; otherwise its SSH alias")
    p.add_argument("--live",action="store_true")
    p.add_argument("--record-video",action="store_true")
    a = p.parse_args()
    if not a.smoke and not a.clock_host:
        p.error("Specify --clock-host local or the model server SSH alias")
    root = a.output.resolve(); root = new_output(root)
    if not a.smoke:
        clock = audit_clock(a.clock_host)
        write_json(root / "clock_audit.json", clock)
        if not clock_is_usable(clock):
            raise ValueError("Clock offset/uncertainty too large for artifact association")
    os.environ["LIBERO_PATH"] = str(ROOT / "external/libero")
    os.environ["LIBERO_CONFIG_ROOT"] = str(root / "runtime/libero_config")
    sys.path.insert(0, os.environ["LIBERO_PATH"])
    _write_libero_config()
    from libero.libero import benchmark
    cfg = yaml.safe_load((ROOT / "external/openwam/benchmarks/libero/policy_config.yml").read_text())
    suite = benchmark.get_benchmark_dict()["libero_10"]()
    ids = [i for i in range(suite.n_tasks) if suite.get_task(i).language == "turn on the stove and put the moka pot on it"]
    if len(ids) != 1:
        raise ValueError(f"Exact O2 instruction not uniquely found: {ids}")
    task_id = ids[0]; task = suite.get_task(task_id)
    if a.live:
        if not os.environ.get("DISPLAY"):p.error("Open the course desktop first")
        from libero.libero import get_libero_path
        from libero.libero.envs.env_wrapper import ControlEnv
        env=ControlEnv(bddl_file_name=str(Path(get_libero_path("bddl_files"))/task.problem_folder/task.bddl_file),
            camera_heights=256,camera_widths=256,has_renderer=True,has_offscreen_renderer=True,render_camera="agentview")
    else: env = _make_env_with_randomization_retries(task, cfg)
    env.seed(42)
    states = suite.get_task_init_states(task_id)
    if not 1 <= a.trials <= len(states):p.error("trials outside available initial states")
    write_json(root / "protocol.json", {"environment": environment(), "task_id": task_id,
        "simulator_packages": {name: version(name) for name in ("mujoco", "robosuite", "numpy", "torch", "opencv-python", "websockets")},
        "libero_commit": subprocess.check_output(["git", "-C", str(ROOT / "external/libero"), "rev-parse", "HEAD"], text=True).strip(),
        "openwam_commit": subprocess.check_output(["git", "-C", str(ROOT / "external/openwam"), "rev-parse", "HEAD"], text=True).strip(),
        "libero_patch": subprocess.check_output(["git", "-C", str(ROOT / "external/libero"), "diff"], text=True),
        "suite": "libero_10", "instruction": task.language, "trials": a.trials,
        "seed": 42, "inference_horizon":a.inference_horizon, "max_steps": 700, "settle_steps": 30, "smoke": a.smoke,
        "relation_to_O2": "Same task/checkpoint; starts at official init states, NOT recorded O2 frame101",
        "controller": "Unmodified pinned OpenWAMLiberoPolicy; official state/action conversions",
        "official_full_benchmark": False})
    policy = None if a.smoke else RecordingPolicy(port=a.port)
    if policy:
        contract = policy._client.ping()
        write_json(root / "server_contract.json", contract)
        if contract.get("lab_runtime_inference", {}).get("inference_horizon") != a.inference_horizon:
            policy.close(); env.close()
            raise ValueError(f"Server horizon differs from selected {a.inference_horizon}; restart with --inference-horizon {a.inference_horizon}")
    results = []
    try:
        for trial in range(1 if a.smoke else a.trials):
            folder = root / f"episode_{trial:03d}"; folder.mkdir()
            np.save(folder / "initial_sim_state.npy", states[trial])
            obs = env.reset(); obs = env.set_init_state(states[trial])
            for _ in range(30):
                obs, _, _, _ = env.step(np.array([0,0,0,0,0,0,-1], dtype=np.float32))
            if policy:
                policy.reset()
                policy.records = []
            fps = float(env.env.control_freq)
            paused=True
            writers = {}; actions = []; trace = []; started = time.perf_counter()
            success = False; error = None; start_ns = time.time_ns()
            def record(observation, step):
                views = []
                for name, key in (("head", "agentview_image"), ("wrist", "robot0_eye_in_hand_image")):
                    im = np.ascontiguousarray(observation[key][::-1, ::-1])
                    if a.record_video and name not in writers:
                        writers[name] = StreamVideo(folder / "input_video" / f"observed_{name}.mp4", im.shape, fps)
                    if a.record_video: writers[name].write(im)
                    views.append(im)
                    for tag in (["initial"] if step == 0 else ["last_observed"]):
                        dest = folder / "input_images" / f"{tag}_{name}.png"; dest.parent.mkdir(exist_ok=True)
                        Image.fromarray(im).save(dest)
                composite = np.concatenate(views, axis=1)
                if a.record_video and "rollout" not in writers:
                    writers["rollout"] = StreamVideo(folder / "rollout_video/executed_two_views.mp4", composite.shape, fps)
                if a.record_video: writers["rollout"].write(composite)
                trace.append({"step": step, "time_seconds": step/fps,
                    "eef_pos": observation["robot0_eef_pos"], "gripper_qpos": observation["robot0_gripper_qpos"],
                    "sim_state": env.get_sim_state(), "success": bool(env.check_success()),
                    "goal_predicates": [{"predicate": goal, "satisfied": bool(env.env._eval_predicate(goal))}
                        for goal in env.env.parsed_problem["goal_state"]]})
            try:
                record(obs, 0)
                for step in range(2 if a.smoke else 700):
                    if a.live:
                        import cv2
                        while True:
                            frame=np.concatenate([obs[k][::-1,::-1] for k in ["agentview_image","robot0_eye_in_hand_image"]],axis=1).copy()
                            cv2.putText(frame,"Space: start | Esc: stop",(8,22),cv2.FONT_HERSHEY_SIMPLEX,.45,(0,255,0),1)
                            cv2.imshow("Stove live",cv2.cvtColor(frame,cv2.COLOR_RGB2BGR));env.env.render()
                            key=cv2.waitKey(20)&255
                            if key==27:raise KeyboardInterrupt("Student stopped")
                            if key==32:paused=False
                            if not paused:break
                    action = policy.act(obs, task.language) if policy else np.array([0,0,0,0,0,0,-1], dtype=np.float32)
                    actions.append(action)
                    obs, reward, done, _ = env.step(action)
                    record(obs, step + 1)
                    success = bool(env.check_success())
                    if bool(done) != success:
                        raise RuntimeError("LIBERO done differs from success predicate")
                    if done: break
            except BaseException as exc:
                error = repr(exc)
                raise
            finally:
                for writer in writers.values(): writer.close()
                np.save(folder / "actions.npy", np.asarray(actions))
                write_json(folder / "state_trace.json", trace)
                if policy: write_json(folder / "policy_trace.json", policy.records)
                result = {"episode": trial, "status": "error" if error else "completed",
                    "success": None if error or a.smoke else success, "error": error,
                    "policy_steps": len(actions), "video_frames": len(trace) if a.record_video else 0, "fps": fps,
                    "wall_seconds": time.perf_counter()-started,
                    "start_wall_time_ns": start_ns, "end_wall_time_ns": time.time_ns(),
                    "last_frame": "Post-action final observation included", "smoke": a.smoke}
                write_json(folder / "result.json", result); results.append(result)
                write_json(root / "results.json", results)
                write_json(folder / "media_manifest.json", [{"path": str(v.path.relative_to(folder)),
                    "sha256": sha256(v.path), "frames": v.frames, "fps": fps} for v in writers.values()])
                print(result, flush=True)
    finally:
        if a.live:
            import cv2
            cv2.destroyAllWindows()
        env.close()
        if policy: policy.close()


if __name__ == "__main__":
    main()
