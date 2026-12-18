
# Direct-file execution and editable installs share one project root.
from pathlib import Path as _WamPath
import sys as _wam_sys
_wam_root = next(p for p in _WamPath(__file__).resolve().parents if (p / "pyproject.toml").is_file() and (p / "configs").is_dir())
_wam_sys.path.insert(0, str(_wam_root / "src"))
import base64
import io
import uuid

import numpy as np
from PIL import Image

from wam.common.observation import finite_vector
from wam.common.action_utils import action_array, tau_relative20


def cameras(obs, names, size=None):
    images = []
    for key in names:
        if key not in obs.cameras:
            raise ValueError(f"Required camera {key!r} not in {list(obs.cameras)}")
        im = Image.fromarray(obs.cameras[key])
        if size:
            im = im.resize(tuple(size), Image.Resampling.BILINEAR)
        images.append(np.asarray(im))
    return images


def build_payload(model, obs, cfg, actions=None, server_artifacts=None):
    names = cfg["camera_order"]
    if model.startswith("tau0"):
        if obs.state_layout != "dual_eef_xyz_xyzw":
            raise ValueError("Tau pretrain requires dual_eef_xyz_xyzw, not joints or DROID state")
        finite_vector(obs.state, "tau state", 14)
        grippers = finite_vector(obs.extra.get("gripper_states"), "tau gripper_states", 2)
        if np.any(grippers < 0) or np.any(grippers > 120):
            raise ValueError("Tau input grippers must be in [0,120]")
        images = np.stack(cameras(obs, names, cfg.get("image_size", [256, 192])))
        p = {"obs": (images.astype(np.float32) / 127.5 - 1).transpose(0, 3, 1, 2),
             "prompt": "<reset>" + obs.instruction, **cfg.get("inference", {})}
        if model == "tau0_vam":
            p.update(state=obs.state, gripper_states=grippers, reset_context=True)
            if p.get("joint_denoising"):
                if not server_artifacts:
                    raise ValueError("joint_denoising requires --server-artifacts (server filesystem path)")
                p["video_save_folder"] = str(server_artifacts)
        else:
            if actions is None:
                raise ValueError("Simulator requires an action candidate")
            relative = tau_relative20(actions, obs.state)
            if len(relative) > 33:
                raise ValueError("Tau pretrained Simulator accepts at most 33 steps")
            p.update(actions=relative, execution_step=len(relative), save_sim_video=bool(server_artifacts))
            if server_artifacts:
                p["sim_path"] = str(server_artifacts).rstrip("/") + "/predicted_future.mp4"
        return p
    if model == "dreamzero":
        if obs.state_layout != "droid_cartesian6_gripper1_joint7":
            raise ValueError("DreamZero needs DROID cartesian(6), gripper(1), joints(7)")
        finite_vector(obs.state, "DROID state", 14)
        keys = ["observation/exterior_image_0_left", "observation/exterior_image_1_left", "observation/wrist_image_left"]
        images = cameras(obs, names, cfg.get("image_size", [320, 180]))
        if len(images) != 3:
            raise ValueError("DreamZero requires exactly three ordered views")
        return {**dict(zip(keys, images)), "observation/cartesian_position": obs.state[:6],
                "observation/gripper_position": obs.state[6:7], "observation/joint_position": obs.state[7:],
                "prompt": obs.instruction, "session_id": str(uuid.uuid4())}
    if model == "openwam":
        if obs.state_layout != cfg["state_layout"] or len(obs.state) != cfg["state_dim"]:
            raise ValueError("OpenWAM state layout/dimension must match the deployed checkpoint")
        encoded = []
        for im in cameras(obs, names):
            buf = io.BytesIO()
            Image.fromarray(im).save(buf, format="PNG")
            encoded.append(base64.b64encode(buf.getvalue()).decode("ascii"))
        if len(encoded) > 3:
            raise ValueError("OpenWAM accepts at most three cameras")
        keys = ["head_camera", "left_wrist_camera", "right_wrist_camera"]
        return {"images": dict(zip(keys, encoded + [None] * (3 - len(encoded)))),
                "prompt": obs.instruction, "state": obs.state.tolist()}
    raise ValueError(model)


def parse_response(model, response):
    if model == "tau0_simulator":
        result = response.get("results")
        if not isinstance(result, (list, tuple)) or len(result) != 2:
            raise ValueError("Tau Simulator returns results=[final_frame, reward_trajectory]")
        final, reward = map(np.asarray, result)
        if final.ndim != 4 or final.shape[1] != 3 or not np.isfinite(final).all():
            raise ValueError("Simulator final frame must be [views,3,H,W]")
        if reward.size == 0 or not np.isfinite(reward).all():
            raise ValueError("Missing or invalid simulator progress trajectory")
        return {"actions": None, "final_frames": final, "progress": reward.reshape(-1),
                "progress_score": float(reward.reshape(-1)[-1])}
    key = "action" if model == "openwam" else "actions"
    value = response.get(key) if isinstance(response, dict) else response
    a = action_array(value, 8 if model == "dreamzero" else None)
    if model == "tau0_vam" and a.shape[1] not in (16, 20):
        raise ValueError("Unexpected Tau pretrain action dimension")
    return {"actions": a, "progress_score": None}
