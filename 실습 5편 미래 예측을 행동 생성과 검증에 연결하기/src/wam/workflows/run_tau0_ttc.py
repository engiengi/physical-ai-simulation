
from pathlib import Path as _RunPath
import sys as _run_sys
_run_sys.path.insert(0, str(next(p for p in _RunPath(__file__).resolve().parents if (p / "course_runs.py").is_file())))
from course_runs import new_output, latest_output


# Direct-file execution and editable installs share one project root.
from pathlib import Path as _WamPath
import sys as _wam_sys
_wam_root = next(p for p in _WamPath(__file__).resolve().parents if (p / "pyproject.toml").is_file() and (p / "configs").is_dir())
_wam_sys.path.insert(0, str(_wam_root / "src"))
"""Run the official taco_play post-trained TTC policy locally in env_tau0."""
import argparse
import os
import random
import sys
import time
from pathlib import Path
import numpy as np
from PIL import Image
from wam.common.io import ROOT, environment, sha256, write_json
from wam.common.observation import load_observation
from wam.common.ttc import TTCRecorder, validate_ttc_config


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--observation", type=Path, required=True)
    p.add_argument("--deployment-config", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--num-proposals", type=int, choices=[1, 2, 4, 8], default=1)
    p.add_argument("--rcs", action="store_true")
    p.add_argument("--sim-refine", action="store_true")
    p.add_argument("--decode-futures", action="store_true", help="Additional VAE decoding for initial candidates only")
    p.add_argument("--camera-order", nargs=2, default=["static", "gripper"])
    p.add_argument("--execution-step", type=int, default=30)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--execute", action="store_true")
    a = p.parse_args()
    a.deployment_config = a.deployment_config.resolve()
    if a.num_proposals > 1 and not a.rcs:
        p.error("Official N>1 path always uses RCS; acknowledge with --rcs")
    if a.num_proposals == 1 and (a.sim_refine or a.rcs):
        p.error("Official N=1 baseline bypasses RCS and simulator refinement")
    if not 1 <= a.execution_step <= 100:
        p.error("execution-step must be in [1,100]")
    if a.decode_futures and not a.sim_refine:
        p.error("Candidate future decoding requires --sim-refine")
    cfg = validate_ttc_config(a.deployment_config, require_assets=a.execute)
    obs = load_observation(a.observation)
    if obs.state_layout != "taco_absolute_joint6_gripper7" or len(obs.state) != 7:
        p.error("Input must be taco_play joint7, not the pretrained dual-arm EEF14 observation")
    frames = np.stack([np.asarray(Image.fromarray(obs.cameras[k]).resize(tuple(reversed(cfg["img_size"])))) for k in a.camera_order])
    request = {"obs": frames, "state": obs.state, "prompt": obs.instruction,
               "N_proposals": a.num_proposals, "sim_refine": a.sim_refine, "execution_step": a.execution_step,
               "num_inference_steps": 5, "sample_solver": "euler", "shift": 1.0}
    output = a.output.resolve()
    output = new_output(output)
    result = {"model": "tau0_ttc", "status": "planned", "synthetic": bool(obs.manifest.get("synthetic")),
              "instruction": obs.instruction, "environment": environment(), "seed_requested": a.seed,
              "action_layout": "taco_absolute_joint6_gripper7", "config": cfg,
              "observation_sha256": sha256(a.observation), "deployment_sha256": sha256(a.deployment_config),
              "success": None, "num_proposals": a.num_proposals, "warnings": []}
    from wam.common.websocket_client import pack
    (output / "request.msgpack").write_bytes(pack(request))
    for i, frame in enumerate(frames):
        target = output / "input" / f"camera_{i:02}.png"
        target.parent.mkdir(exist_ok=True)
        Image.fromarray(frame).save(target)
    write_json(output / "input/observation.json", {**obs.manifest, "cameras": {k: f"camera_{i:02}.png" for i, k in enumerate(a.camera_order)}})
    write_json(output / "result.json", result)
    try:
        if not a.execute:
            print("Plan saved. Requires matching post-trained VAM + Simulator weights; use --execute in env_tau0.")
            return
        repo = ROOT / "external/tau0"
        from wam.common.process import verify_upstream
        result["upstream_commit"] = verify_upstream("tau0")
        sys.path.insert(0, str(repo))
        os.chdir(repo)
        import torch
        from web_infer_utils.posttrain_taco_play_withTTC.TauPolicyTTC import TauPolicy
        random.seed(a.seed)
        np.random.seed(a.seed)
        torch.manual_seed(a.seed)
        torch.cuda.manual_seed_all(a.seed)
        result["server_seed_controlled"] = True
        policy = TauPolicy(config_file=str(a.deployment_config.resolve()), attention_impl="sdpa")
        torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        with TTCRecorder(policy, output) as recorder:
            actions = policy.play(**request)
        torch.cuda.synchronize()
        result["latency_seconds"] = time.perf_counter() - started
        result["peak_memory_mb"] = torch.cuda.max_memory_allocated()/1024**2
        np.save(output / "actions_native.npy", actions)
        np.save(output / "actions.npy", actions)
        result["action_shape"] = list(actions.shape)
        info = recorder.save(actions, a.decode_futures, len(frames))
        result["future_videos"] = [v for row in info["candidates"] for v in row["future_videos"]]
        result["status"] = "completed"
    except Exception as exc:
        result.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        write_json(output / "result.json", result)
        from wam.common.visualization import render_run
        render_run(output)


if __name__ == "__main__":
    main()
