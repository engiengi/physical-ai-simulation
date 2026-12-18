
# Direct-file execution and editable installs share one project root.
from pathlib import Path as _WamPath
import sys as _wam_sys
_wam_root = next(p for p in _WamPath(__file__).resolve().parents if (p / "pyproject.toml").is_file() and (p / "configs").is_dir())
_wam_sys.path.insert(0, str(_wam_root / "src"))
"""Tau rotations use col0+col1, reference-local translations, xyzw quaternions."""
import numpy as np
from scipy.spatial.transform import Rotation


def action_array(value, dimension=None):
    x = np.asarray(value, dtype=np.float32)
    if x.ndim == 1:
        x = x[None]
    if x.ndim != 2 or not x.shape[0] or not x.shape[1] or not np.isfinite(x).all():
        raise ValueError("Actions must be finite nonempty [T,D]")
    if dimension and x.shape[1] != dimension:
        raise ValueError(f"Expected {dimension} action channels, got {x.shape[1]}")
    return x


def rot6_matrix(x):
    x = np.asarray(x)
    a, b = x[..., :3], x[..., 3:]
    n = np.linalg.norm(a, axis=-1, keepdims=True)
    if np.any(n < 1e-6):
        raise ValueError("Degenerate rot6d first axis")
    a = a / n
    b = b - np.sum(a * b, axis=-1, keepdims=True) * a
    n = np.linalg.norm(b, axis=-1, keepdims=True)
    if np.any(n < 1e-6):
        raise ValueError("Degenerate rot6d second axis")
    b = b / n
    return np.stack([a, b, np.cross(a, b)], axis=-1)


def matrix_rot6(r):
    return np.concatenate([r[..., :, 0], r[..., :, 1]], axis=-1)


def tau_absolute16(actions):
    """Official pinned server returns absolute rot6d 20D despite README's 16D claim."""
    a = action_array(actions)
    if a.shape[1] == 16:
        # Validate each quaternion; do not silently turn an invalid pose into identity.
        for offset in (0, 8):
            Rotation.from_quat(a[:, offset + 3:offset + 7])
        return a
    if a.shape[1] != 20:
        raise ValueError("Tau VAM accepts only absolute 16D xyzw or 20D rot6d outputs")
    arms = []
    for offset in (0, 10):
        q = Rotation.from_matrix(rot6_matrix(a[:, offset + 3:offset + 9])).as_quat()
        arms.extend([a[:, offset:offset + 3], q, a[:, offset + 9:offset + 10]])
    return np.concatenate(arms, axis=-1).astype(np.float32)


def tau_relative20(actions, state):
    a = tau_absolute16(actions)
    state = np.asarray(state)
    if state.shape != (14,) or not np.isfinite(state).all():
        raise ValueError("Reference state must be 14D dual-arm absolute xyz+xyzw")
    arms = []
    for ai, si in ((0, 0), (8, 7)):
        ref = Rotation.from_quat(state[si + 3:si + 7]).as_matrix()
        rot = Rotation.from_quat(a[:, ai + 3:ai + 7]).as_matrix()
        pos = (a[:, ai:ai + 3] - state[si:si + 3]) @ ref
        arms.extend([pos, matrix_rot6(ref.T @ rot), a[:, ai + 7:ai + 8]])
    return np.concatenate(arms, axis=-1).astype(np.float32)


def tau_channels(actions):
    a = tau_absolute16(actions)
    return {f"{arm}_{part}": a[:, start:stop] for arm, parts in (
        ("left", (("xyz", 0, 3), ("quaternion_xyzw", 3, 7), ("gripper", 7, 8))),
        ("right", (("xyz", 8, 11), ("quaternion_xyzw", 11, 15), ("gripper", 15, 16))))
        for part, start, stop in parts}
