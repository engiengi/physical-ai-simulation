"""Validate successful G1 Quest demonstrations without importing Isaac Sim."""
import argparse
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np


def validate(path, expected=1, rgb=False):
    errors, episodes = [], []
    with h5py.File(path, "r") as f:
        data = f.get("data")
        if not isinstance(data, h5py.Group):
            return {"valid": False, "errors": ["Missing /data group"], "episodes": []}
        for name, group in data.items():
            if not isinstance(group, h5py.Group) or not name.startswith("demo_"):
                continue
            actions = group.get("actions")
            n = actions.shape[0] if isinstance(actions, h5py.Dataset) and actions.ndim else 0
            success = bool(group.attrs.get("success", False))
            if not success:
                errors.append(f"{name}: success is not true")
            if not n or actions.ndim != 2 or actions.shape[1] != 23:
                errors.append(f"{name}: expected nonempty (T,23) actions")
            elif any(not np.isfinite(actions[start:start + 1024]).all() for start in range(0, n, 1024)):
                errors.append(f"{name}: non-finite actions")
            if int(group.attrs.get("num_samples", -1)) != n:
                errors.append(f"{name}: num_samples/action length mismatch")
            if "initial_state" not in group or "states" not in group:
                errors.append(f"{name}: missing replay state")
            frames = group.get("camera_obs/robot_head_cam_rgb")
            has_rgb = isinstance(frames, h5py.Dataset)
            if rgb and not has_rgb:
                errors.append(f"{name}: RGB requested but not recorded")
            if has_rgb and (frames.ndim != 4 or frames.shape[0] != n or frames.shape[-1] != 3):
                errors.append(f"{name}: expected RGB (T,H,W,3) aligned with actions")
            episodes.append({"name": name, "frames": n, "success": success,
                             "actions_shape": list(actions.shape) if actions is not None else None,
                             "rgb_shape": list(frames.shape) if has_rgb else None})
    if len(episodes) != expected:
        errors.append(f"Expected {expected} successful episodes, got {len(episodes)}")
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return {"dataset": str(path), "sha256": digest.hexdigest(), "bytes": Path(path).stat().st_size,
            "valid": not errors, "errors": errors, "episode_count": len(episodes), "episodes": episodes,
            "note": "Structural check only; also replay and visually verify the task. RGB is optional for the Mimic seed."}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset")
    parser.add_argument("--expected", type=int, default=1)
    parser.add_argument("--rgb", type=int, choices=[0, 1], default=0)
    args = parser.parse_args()
    if args.expected < 1:
        parser.error("--expected must be positive")
    try:
        report = validate(args.dataset, args.expected, bool(args.rgb))
    except (OSError, ValueError, TypeError) as error:
        report = {"valid": False, "errors": [str(error)]}
    print(json.dumps(report, ensure_ascii=False, indent=2))
    raise SystemExit(0 if report["valid"] else 1)
