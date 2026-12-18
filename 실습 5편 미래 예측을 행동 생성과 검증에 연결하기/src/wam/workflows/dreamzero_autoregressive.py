"""Four-chunk imagined rollout using the pinned DreamZero latent-feedback API.

Only the initial cameras and measured state are observed. Later state anchors
are the preceding predicted joint/gripper targets, under a perfect-tracking
assumption. No robot or simulator executes these targets in this experiment.
"""

from pathlib import Path as _RunPath
import sys as _run_sys
_run_sys.path.insert(0, str(next(p for p in _RunPath(__file__).resolve().parents if (p / "course_runs.py").is_file())))
from course_runs import new_output, latest_output

from pathlib import Path
import sys

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "pyproject.toml").is_file())
sys.path.insert(0, str(ROOT / "src"))

import argparse
import copy
import hashlib
import importlib.util
import json
import os
import subprocess
import time
from datetime import datetime, timezone

import numpy as np


def state_from_actions(actions):
    """Use absolute predicted targets as the next imagined state, without clipping."""
    actions = np.asarray(actions)
    if actions.shape != (24, 8) or not np.isfinite(actions).all():
        raise ValueError("Expected 24 finite joint-position7 + gripper1 targets")
    return {"state.joint_position": actions[-1:, :7].copy(),
            "state.gripper_position": actions[-1:, 7:].copy()}


def next_observation(initial, actions):
    obs = copy.deepcopy(initial)
    obs.update(state_from_actions(actions))
    # Four image slots keep upstream from resetting the AR cache. Their pixels
    # are NOT future evidence: latent_video replaces their VAE encoding. CLIP
    # and first-frame conditioning remain fixed at the original observation.
    for key in obs:
        if key.startswith("video."):
            if obs[key].shape[0] != 1:
                raise ValueError("Initial observation must have one frame per camera")
            obs[key] = np.repeat(obs[key], 4, axis=0)
    return obs


def array(value):
    return value.detach().float().cpu().numpy() if hasattr(value, "detach") else np.asarray(value)


def pack_actions(joints, gripper):
    joints, gripper = array(joints), array(gripper)
    if joints.shape != (24, 7) or gripper.shape not in ((24,), (24, 1)):
        raise ValueError(f"Unexpected action fields: {joints.shape}, {gripper.shape}")
    actions = np.concatenate([joints, gripper.reshape(24, 1)], axis=-1)
    state_from_actions(actions)
    return actions


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def main():
    os.environ["PATH"] = str(Path(sys.executable).parent) + os.pathsep + os.environ["PATH"]
    os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", str(ROOT / ".cache/torchinductor"))
    os.environ.setdefault("TRITON_CACHE_DIR", str(ROOT / ".cache/triton"))
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-path", type=Path, required=True)
    p.add_argument("--cases", type=Path, required=True, help="JSON list of {name, observation}")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--chunks", type=int, choices=range(1, 5), default=4)
    p.add_argument("--seed", type=int, default=1140)
    args = p.parse_args()
    args.model_path = args.model_path.resolve()
    args.cases = args.cases.resolve()
    args.output = args.output.resolve()
    os.environ["ENABLE_DIT_CACHE"] = "true"
    os.environ["ATTENTION_BACKEND"] = "TE"
    import torch
    import torch.distributed as dist
    import imageio.v2 as imageio
    from PIL import Image
    from wam.common.observation import load_observation
    from wam.models.adapters import build_payload

    repo = ROOT / "external/dreamzero"
    sys.path.insert(0, str(repo))
    os.chdir(repo)
    spec = importlib.util.spec_from_file_location("official_ar", repo / "socket_test_optimized_AR.py")
    official = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = official
    spec.loader.exec_module(official)
    from tianshou.data import Batch
    torch._dynamo.config.recompile_limit = 800
    mesh = official.init_mesh()
    rank = dist.get_rank()
    policy = official.GrootSimPolicy(embodiment_tag=official.EmbodimentTag("oxe_droid"),
        model_path=str(args.model_path), device="cuda", device_mesh=mesh)
    head = policy.trained_model.action_head
    if head.num_frame_per_block != 2 or head.action_horizon != 24:
        raise ValueError("This experiment requires DROID 2 latent / 24 action chunks")
    cases = json.loads(args.cases.read_text())
    for case in cases:
        output = args.output / case["name"]
        if rank == 0:
            output = new_output(output)
            (output / "input_image").mkdir()
            (output / "result_video").mkdir()
        dist.barrier()
        observation = Path(case["observation"])
        obs = load_observation(observation if observation.is_absolute() else ROOT / observation)
        cfg = {"camera_order": ["exterior_1", "exterior_2", "wrist"], "image_size": [320, 180]}
        payload = build_payload("dreamzero", obs, cfg)
        wrapper = official.ARDroidRoboarenaPolicy(policy, None)
        initial = wrapper._convert_observation(payload)
        head.seed = args.seed
        head.current_start_frame = 0
        if rank == 0:
            hashes = {}
            for key, value in initial.items():
                if key.startswith("video."):
                    Image.fromarray(value[0]).save(output / "input_image" / (key + ".png"))
                    hashes[key] = hashlib.sha256(value.tobytes()).hexdigest()
            write_json(output / "input.json", {"source": obs.manifest,
                "prompt": obs.instruction, "initial_images_sha256": hashes,
                "initial_state": {k: v.tolist() for k, v in initial.items() if k.startswith("state.")}})
        current = copy.deepcopy(initial)
        latent = None
        videos, actions_all, records = [], [], []
        started = time.perf_counter()
        for i in range(args.chunks):
            head.seed = args.seed
            input_state = {k: v.tolist() for k, v in current.items() if k.startswith("state.")}
            tick = time.perf_counter()
            with torch.inference_mode():
                result, video = policy.lazy_joint_forward_causal(Batch(obs=copy.deepcopy(current)), latent_video=latent)
            expected_latents = 3 if i == 0 else 2
            assert video.ndim == 5 and video.shape[2] == expected_latents, video.shape
            assert head.current_start_frame == 1 + 2 * (i + 1), head.current_start_frame
            action = pack_actions(getattr(result.act, "action.joint_position"),
                                  getattr(result.act, "action.gripper_position"))
            state_from_actions(action)  # Shape, semantics, finiteness contract.
            latent = video[:, :, -head.num_frame_per_block:].detach()
            videos.append(video.detach())
            actions_all.append(action)
            row = {"chunk": i + 1, "future_time_start": i * 1.6,
                "future_time_end": (i + 1) * 1.6, "future_frame_start": 1 + i * 8,
                "future_frame_end_exclusive": 1 + (i + 1) * 8,
                "action_start": i * 24, "action_end_exclusive": (i + 1) * 24,
                "input_state": input_state, "state_source": "measured_initial" if i == 0 else "previous_predicted_final_target",
                "visual_source": "initial_three_cameras" if i == 0 else "previous_generated_latents",
                "latent_feedback_shape": None if i == 0 else list(latent.shape),
                "output_latent_shape": list(video.shape), "seed": args.seed,
                "elapsed_seconds": time.perf_counter() - tick,
                "actions_sha256": hashlib.sha256(action.tobytes()).hexdigest()}
            records.append(row)
            if rank == 0:
                np.save(output / f"actions_chunk_{i + 1:02d}.npy", action)
                torch.save(video.cpu(), output / f"latents_chunk_{i + 1:02d}.pt")
                write_json(output / "chunks.json", records)
                print(json.dumps({"case": case["name"], **row}), flush=True)
            current = next_observation(initial, action)
            dist.barrier()
        if rank == 0:
            combined = torch.cat(videos, dim=2)
            with torch.inference_mode():
                decoded = head.vae.decode(combined, tiled=head.tiled,
                    tile_size=(head.tile_size_height, head.tile_size_width),
                    tile_stride=(head.tile_stride_height, head.tile_stride_width))
            frames = ((decoded[0].permute(1, 2, 3, 0).float() + 1) * 127.5).clamp(0, 255).cpu().numpy().astype(np.uint8)
            assert len(frames) == 1 + 8 * args.chunks, frames.shape
            imageio.mimwrite(output / "result_video/predicted_future_native.mp4", frames, fps=5,
                codec="libx264", macro_block_size=None)
            np.save(output / "actions.npy", np.concatenate(actions_all))
            Image.fromarray(frames[-1]).save(output / "final_frame.png")
            summary = {"status": "completed", "case": case["name"],
                "completed_at_utc": datetime.now(timezone.utc).isoformat(),
                "mode": "open_loop_latent_feedback", "chunks": args.chunks,
                "predicted_horizon_seconds": args.chunks * 1.6, "video_frames": len(frames),
                "video_fps": 5, "action_shape": list(np.concatenate(actions_all).shape),
                "action_hz": 15, "seed": args.seed, "state_update": "previous_predicted_final_target",
                "state_assumption": "Perfect joint/gripper target tracking; no physical execution",
                "future_ground_truth_frames_used": 0, "future_ground_truth_states_used": 0,
                "initial_observation_count": 1, "elapsed_seconds": time.perf_counter() - started,
                "upstream_commit": subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip(),
                "model_path": str(args.model_path), "success": None}
            write_json(output / "result.json", summary)
            print(json.dumps(summary), flush=True)
        dist.barrier()
        del videos, latent
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
