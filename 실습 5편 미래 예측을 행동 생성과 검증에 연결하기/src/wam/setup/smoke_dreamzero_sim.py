
from pathlib import Path as _RunPath
import sys as _run_sys
_run_sys.path.insert(0, str(next(p for p in _RunPath(__file__).resolve().parents if (p / "course_runs.py").is_file())))
from course_runs import new_output, latest_output


# Direct-file execution and editable installs share one project root.
from pathlib import Path as _WamPath
import sys as _wam_sys
_wam_root = next(p for p in _WamPath(__file__).resolve().parents if (p / "pyproject.toml").is_file() and (p / "configs").is_dir())
_wam_sys.path.insert(0, str(_wam_root / "src"))
"""Render/step the official DROID scene without a model, before renting GPUs.

Holds the initial robot joint positions. This is a simulator installation check,
not a DreamZero policy evaluation or a task success result.
"""
import argparse
import sys
from pathlib import Path

ROOT = _wam_root
sys.path.insert(0, str(ROOT))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", type=int, choices=[1, 2, 3], default=1)
    parser.add_argument("--steps", type=int, default=16)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not 1 <= args.steps < 450:
        parser.error("smoke steps must be in [1,449]")
    args.output = new_output(args.output)
    from wam.common.io import environment, write_json
    record = {"status": "starting", "model_inference": False, "scene": args.scene,
              "control": "hold initial joint position; NOT a policy result",
              "environment": environment()}
    write_json(args.output / "smoke.json", record)
    # Load the pinned Warp wheel before Kit can select its bundled Warp 1.7.1.
    # Warp >=1.8.1 fixes cuDeviceGetUuid on R580 and newer CUDA drivers.
    import warp
    warp.init()
    from isaaclab.app import AppLauncher
    launcher = AppLauncher(headless=True, enable_cameras=True)
    env = None
    try:
        import torch
        import numpy as np
        import gymnasium as gym
        import sim_evals.environments
        from isaaclab_tasks.utils import parse_env_cfg
        from PIL import Image
        from wam.common.video_utils import write_video
        cfg = parse_env_cfg("DROID", device="cuda:0", num_envs=1, use_fabric=True)
        cfg.set_scene(args.scene)
        env = gym.make("DROID", cfg=cfg)
        obs, _ = env.reset(seed=0)
        obs, _ = env.reset(seed=0)
        action = torch.cat([obs["policy"]["arm_joint_pos"].reshape(1, 7),
                            torch.zeros((1, 1), device=env.unwrapped.device)], dim=-1)
        views = ("external_cam", "external_cam_2", "wrist_cam")
        frames, stats = [], {}
        for step in range(args.steps):
            tiles = []
            for view in views:
                image = obs["policy"][view][0].detach().cpu().numpy()
                if step == 0:
                    Image.fromarray(image).save(args.output / f"input_{view}.png")
                    stats[view] = {"shape": list(image.shape), "std": float(image.std())}
                    if not np.isfinite(image).all() or image.std() < 1:
                        raise RuntimeError(f"Camera is blank/invalid: {view}")
                tiles.append(np.asarray(Image.fromarray(image).resize((384, 216))))
            frames.append(np.concatenate(tiles, axis=1))
            obs, _, term, trunc, _ = env.step(action)
            if bool(term) or bool(trunc):
                raise RuntimeError("Unexpected termination in the short simulator check")
        write_video(args.output / "simulator_hold_check.mp4", np.stack(frames), 15)
        record.update(status="passed", steps=args.steps, cameras=stats,
                      policy_evaluation_completed=False,
                      control_dt=float(env.unwrapped.step_dt))
    except Exception as exc:
        record.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        print(record["error"], flush=True)
        raise
    finally:
        write_json(args.output / "smoke.json", record)
        if env is not None:
            env.close()
        launcher.app.close()


if __name__ == "__main__":
    main()
