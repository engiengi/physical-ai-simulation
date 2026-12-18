
from pathlib import Path as _RunPath
import sys as _run_sys
_run_sys.path.insert(0, str(next(p for p in _RunPath(__file__).resolve().parents if (p / "course_runs.py").is_file())))
from course_runs import new_output, latest_output


# Direct-file execution and editable installs share one project root.
from pathlib import Path as _WamPath
import sys as _wam_sys
_wam_root = next(p for p in _WamPath(__file__).resolve().parents if (p / "pyproject.toml").is_file() and (p / "configs").is_dir())
_wam_sys.path.insert(0, str(_wam_root / "src"))
"""Prepare measured G2 arm-frame observations; never substitute chassis-frame poses.

The gripper mapping must be specified from the source embodiment, not inferred
from per-episode min/max. It is a normalized joint-position proxy, not an exact
conversion to jaw width or an official Tau dataset adapter.
"""
import argparse
import os
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq

from wam.common.io import read_json, sha256, write_json
from wam.common.observation import load_observation
from wam.models.adapters import build_payload


def convert_state(raw, fields, open_rad, closed_rad):
    if open_rad == closed_rad or not np.isfinite([open_rad, closed_rad]).all():
        raise ValueError("Distinct, finite physical gripper endpoints required")
    def field(name, count):
        ids = fields[name]["indices"]
        if len(ids) != count:
            raise ValueError(f"Invalid field definition: {name}")
        value = np.asarray(raw)[ids].astype(np.float32)
        if not np.isfinite(value).all():
            raise ValueError(f"Non-finite observation: {name}")
        return value
    pos = field("state/end/arm_position", 6).reshape(2, 3)
    quat = field("state/end/arm_orientation", 8).reshape(2, 4)
    if not np.allclose(np.linalg.norm(quat, axis=1), 1, atol=1e-3):
        raise ValueError("Measured arm orientations are not unit quaternions")
    grip = np.concatenate([field("state/left_effector/position", 1),
                           field("state/right_effector/position", 1)])
    ratio = (grip - open_rad) / (closed_rad - open_rad)
    if np.any(ratio < -0.01) or np.any(ratio > 1.01):
        raise ValueError("Measured gripper outside declared embodiment limits")
    return np.concatenate([pos, quat], axis=1).reshape(-1), np.clip(ratio, 0, 1)*120, grip


def prepare(root, episode, frame, output, open_rad, closed_rad, evidence):
    root, output = Path(root).resolve(), Path(output).resolve()
    info = read_json(root / "meta/info.json")
    if info["robot_type"].lower() != "g2a":
        raise ValueError("This adapter is restricted to the inspected G2A source")
    parquet = root / info["data_path"].format(episode_chunk=episode//info["chunks_size"], episode_index=episode)
    table = pq.read_table(parquet)
    if not 0 <= frame < len(table):
        raise ValueError("Frame outside recorded episode")
    raw = np.asarray(table["observation.state"][frame].as_py())
    state, grips, native_grips = convert_state(raw, info["features"]["observation.state"]["field_descriptions"], open_rad, closed_rad)
    task_index = table["task_index"][frame].as_py()
    import json
    tasks = [json.loads(line) for line in (root / "meta/tasks.jsonl").read_text().splitlines() if line.strip()]
    instruction = next(row["task"] for row in tasks if row["task_index"] == task_index)
    output = new_output(output)
    cameras, checks = {}, {}
    for camera, key in (("head", "observation.images.top_head"),
                        ("left_wrist", "observation.images.hand_left"),
                        ("right_wrist", "observation.images.hand_right")):
        video = root / info["video_path"].format(episode_chunk=episode//info["chunks_size"],
                                                episode_index=episode, video_key=key)
        cap = cv2.VideoCapture(str(video))
        count, fps = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), cap.get(cv2.CAP_PROP_FPS)
        cap.release()
        if count != len(table) or abs(fps-info["fps"]) > .01:
            raise ValueError(f"Video/state alignment mismatch for {camera}: {count}/{len(table)}, fps={fps}")
        cameras[camera] = {"path": os.path.relpath(video, output), "frame": frame}
        checks[camera] = {"frames": count, "fps": fps, "sha256": sha256(video)}
    provenance = {"dataset": "agibot-world/AgiBotWorldChallenge-2026",
                  "revision": "2d162c170a46333f14f489f74dc334775a573c43",
                  "subset": "Reasoning2Action-RealRobot/9134/task_7187",
                  "episode": episode, "frame": frame,
                  "timestamp_seconds": table["timestamp"][frame].as_py(),
                  "state_convention": "Measured state/end/arm_position + arm_orientation (xyzw), left then right; no guessed base transform",
                  "gripper_mapping": {"formula": "120*(measured_joint-open_rad)/(closed_rad-open_rad)",
                                      "open_rad": open_rad, "closed_rad": closed_rad,
                                      "evidence": evidence, "native_measured_radians": native_grips,
                                      "limitation": "Joint-position proxy, not calibrated jaw width; custom cross-embodiment adapter"},
                  "parquet_sha256": sha256(parquet), "metadata_sha256": sha256(root / "meta/info.json"),
                  "calibration_independently_certified": False,
                  "use": "Exploratory real-data inference, not official Tau benchmark reproduction"}
    manifest = {"schema_version": 1, "synthetic": False, "instruction": instruction,
                "cameras": cameras, "state": state, "state_layout": "dual_eef_xyz_xyzw",
                "extra": {"gripper_states": grips, "provenance": provenance}}
    target = output / "observation.json"
    write_json(target, manifest)
    write_json(output / "source_checks.json", checks)
    np.save(output / "source_state_183.npy", raw)
    obs = load_observation(target)
    build_payload("tau0_vam", obs, {"camera_order": ["head", "left_wrist", "right_wrist"], "inference": {}})
    return target


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--episode", type=int, required=True)
    p.add_argument("--frame", type=int, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--gripper-open-rad", type=float, required=True)
    p.add_argument("--gripper-closed-rad", type=float, required=True)
    p.add_argument("--gripper-evidence", required=True)
    a = p.parse_args()
    print(prepare(a.root, a.episode, a.frame, a.output, a.gripper_open_rad,
                  a.gripper_closed_rad, a.gripper_evidence))
