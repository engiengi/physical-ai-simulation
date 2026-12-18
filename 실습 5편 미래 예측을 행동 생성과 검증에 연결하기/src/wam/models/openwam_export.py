
# Direct-file execution and editable installs share one project root.
from pathlib import Path as _WamPath
import sys as _wam_sys
_wam_root = next(p for p in _WamPath(__file__).resolve().parents if (p / "pyproject.toml").is_file() and (p / "configs").is_dir())
_wam_sys.path.insert(0, str(_wam_root / "src"))
"""Launch official server with an engine-output recorder (no upstream file edits).

The official WebSocket returns ONE action; this hook preserves the generated
chunk and decoded future before the executor buffers them. Use sync inference.
"""
import argparse
import os
import sys
import time
from pathlib import Path

ROOT = _wam_root
sys.path.insert(0, str(ROOT))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--artifacts", type=Path, required=True)
    p.add_argument("--video-fps", type=float, default=8., help="Declare dataset FPS/video stride, or use 8fps presentation default")
    a, server_args = p.parse_known_args()
    a.artifacts = a.artifacts.resolve()
    repo = ROOT / "external/openwam"
    os.chdir(repo)
    sys.path.insert(0, str(repo))
    from openwam.deploy.engine import JointInferenceEngine
    import numpy as np
    from wam.common.io import environment, write_json, sha256
    from wam.common.video_utils import write_video
    a.artifacts = a.artifacts.resolve()
    a.artifacts.mkdir(parents=True, exist_ok=True)
    write_json(a.artifacts / "server_environment.json", environment())
    original = JointInferenceEngine.generate

    def recording_generate(self, conditions):
        import torch
        torch.cuda.reset_peak_memory_stats()
        result = original(self, conditions)
        folder = a.artifacts / str(time.time_ns())
        folder.mkdir()
        for i, frame in enumerate(conditions.get("first_frame_image") or []):
            if hasattr(frame, "save"):
                frame.save(folder / f"model_input_canvas_{i}.png")
        actions = result.get("actions")
        if actions is not None:
            actions = actions.detach().cpu().numpy() if hasattr(actions, "detach") else np.asarray(actions)
            np.save(folder / "action_chunk_engine.npy", actions)
        video = result.get("video")
        if video is not None and len(video):
            # Official engine's documented output is list[PIL.Image].
            frames = np.stack([np.asarray(f) for f in video])
            write_video(folder / "predicted_future.mp4", frames, a.video_fps)
        write_json(folder / "export.json", {"video_fps": a.video_fps, "fps_semantics": "presentation playback FPS; not a calibrated physical clock",
                   "seed": int(conditions.get("seed", 42)),
                   "action_semantics": "engine output; check checkpoint normalization; WebSocket returns one step",
                   "peak_memory_mb": torch.cuda.max_memory_allocated() / 1024**2})
        return result

    JointInferenceEngine.generate = recording_generate
    from openwam.deploy.server import PolicyServer, main as official_main
    # Advertise checkpoint identity so comparison clients can verify actual deployment.
    checkpoint_arg = server_args[server_args.index("--ckpt-dir") + 1]
    checksum = sha256(Path(checkpoint_arg) / "config.yaml")
    original_contract = PolicyServer._ckpt_contract
    def recorded_contract(self):
        from omegaconf import OmegaConf
        runtime = OmegaConf.to_container(self.cfg.inference, resolve=True)
        return {**original_contract(self), "lab_checkpoint_config_sha256": checksum,
                "lab_runtime_inference": runtime,
                "lab_runtime_optimization": OmegaConf.to_container(self.cfg.optimization, resolve=True)}
    PolicyServer._ckpt_contract = recorded_contract
    official_main(server_args)


if __name__ == "__main__":
    main()
