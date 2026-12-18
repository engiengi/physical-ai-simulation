from __future__ import annotations

import numpy as np


def quaternion_to_axis_angle(quat: np.ndarray) -> np.ndarray:
    quat = np.asarray(quat, dtype=np.float32)
    if quat.shape != (4,):
        raise ValueError(f"Expected quaternion shape (4,), got {quat.shape}")
    w = float(np.clip(quat[3], -1.0, 1.0))
    den = np.sqrt(max(0.0, 1.0 - w * w))
    if den <= 1e-10:
        return np.zeros(3, dtype=np.float32)
    return (quat[:3] / den * (2.0 * np.arccos(w))).astype(np.float32)


def policy_state(observation: dict) -> np.ndarray:
    state = observation["robot_state"]
    result = np.concatenate(
        [
            np.asarray(state["eef"]["pos"]),
            quaternion_to_axis_angle(np.asarray(state["eef"]["quat"])),
            np.asarray(state["gripper"]["qpos"]),
        ]
    ).astype(np.float32)
    if result.shape != (8,):
        raise ValueError(f"π0.5 LIBERO state must be 8-D, got {result.shape}")
    return result


def policy_observation(observation: dict, task: str) -> dict:
    images = observation["pixels"]
    return {
        "observation.images.image": np.ascontiguousarray(images["image"][::-1, ::-1]),
        "observation.images.image2": np.ascontiguousarray(images["image2"][::-1, ::-1]),
        "observation.state": policy_state(observation),
        "task": task,
    }

