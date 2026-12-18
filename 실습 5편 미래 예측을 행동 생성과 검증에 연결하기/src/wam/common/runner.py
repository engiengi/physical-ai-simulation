
from pathlib import Path as _RunPath
import sys as _run_sys
_run_sys.path.insert(0, str(next(p for p in _RunPath(__file__).resolve().parents if (p / "course_runs.py").is_file())))
from course_runs import new_output, latest_output


# Direct-file execution and editable installs share one project root.
from pathlib import Path as _WamPath
import sys as _wam_sys
_wam_root = next(p for p in _WamPath(__file__).resolve().parents if (p / "pyproject.toml").is_file() and (p / "configs").is_dir())
_wam_sys.path.insert(0, str(_wam_root / "src"))
import argparse
import os
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import yaml
from PIL import Image

from wam.common.action_utils import action_array, tau_absolute16
from wam.common.io import ROOT, environment, read_json, sha256, write_json
from wam.common.observation import load_observation
from wam.common.video_utils import labeled
from wam.common.visualization import render_run
from wam.common.websocket_client import PolicyClient, pack
from wam.models.adapters import build_payload, parse_response
from wam.common.media_archive import archive_inputs, archive_result_videos


def snapshot(root):
    if not root or not Path(root).exists():
        return {}
    return {p.resolve(): (p.stat().st_mtime_ns, p.stat().st_size) for p in Path(root).rglob("*")
            if p.is_file() and p.suffix in (".mp4", ".npy", ".json", ".png")}


def run(model, observation, config, output=None, url=None, actions=None, dry_run=False,
        server_artifacts=None, artifact_root=None, timeout=600, seed=0):
    cfg = yaml.safe_load(Path(config).read_text()) if not isinstance(config, dict) else dict(config)
    observation = latest_output(observation)
    obs = load_observation(observation)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    output = Path(output) if output else ROOT / "outputs/runs" / model / stamp
    output = new_output(output)
    report = {"schema_version": 1, "model": model, "status": "running", "started_at_utc": stamp,
              "instruction": obs.instruction, "observation_sha256": sha256(observation),
              "config": cfg, "environment": environment(), "latency_seconds": None,
              "seed_requested": seed, "server_seed_controlled": False, "success": None,
              "synthetic": bool(obs.manifest.get("synthetic", False)), "warnings": [],
              "server_artifacts": str(server_artifacts) if server_artifacts else None,
              "action_layout": cfg.get("action_layout"), "progress_score": None}
    write_json(output / "result.json", report)
    try:
        np.random.seed(seed)
        report["original_media"] = archive_inputs(obs, output)
        write_json(output / "input" / "source_observation.json", obs.manifest)
        write_json(output / "input" / "state.json", {"state": obs.state, "layout": obs.state_layout, "extra": obs.extra})
        for i, (name, im) in enumerate(obs.cameras.items()):
            Image.fromarray(im).save(output / "input" / f"camera_{i:02}.png")
        saved_observation = {**obs.manifest, "cameras": {
            name: f"camera_{i:02}.png" for i, name in enumerate(obs.cameras)}}
        saved_observation.pop("ground_truth", None)
        write_json(output / "input" / "observation.json", saved_observation)
        report["input_image_sha256"] = {name: sha256(output / "input" / f"camera_{i:02}.png")
                                       for i, name in enumerate(obs.cameras)}
        write_json(output / "input" / "camera_order.json", list(obs.cameras))
        payload = build_payload(model, obs, cfg, actions, server_artifacts)
        (output / "request.msgpack").write_bytes(pack(payload))
        if dry_run:
            report["status"] = "dry_run"
        else:
            endpoint = url or cfg["server_url"]
            before = snapshot(artifact_root)
            with PolicyClient(endpoint, "tau0" if model.startswith("tau0") else model, timeout,
                              os.environ.get("WAM_API_KEY")) as client:
                report["server_metadata"] = client.metadata
                if client.metadata.get("synthetic"):
                    report["synthetic"] = True
                for key, expected in cfg.get("expected_server_contract", {}).items():
                    if client.metadata.get(key) != expected:
                        raise ValueError(f"Deployed server {key} does not match requested checkpoint")
                client.reset()
                started = time.perf_counter()
                raw = client.infer(payload)
                report["latency_seconds"] = time.perf_counter() - started
                (output / "response.msgpack").write_bytes(pack(raw))
                parsed = parse_response(model, raw)
                client.reset()  # DreamZero flushes its predicted video on reset.
            if parsed["actions"] is not None:
                native = parsed["actions"]
                if cfg.get("action_dim"):
                    action_array(native, cfg["action_dim"])
                np.save(output / "actions_native.npy", native)
                a = tau_absolute16(native) if model == "tau0_vam" else native
                np.save(output / "actions.npy", a)
                report["native_action_shape"] = list(native.shape)
                report["action_shape"] = list(a.shape)
            elif actions is not None:
                np.save(output / "actions.npy", tau_absolute16(actions))
            report["progress_score"] = parsed["progress_score"]
            if "progress" in parsed:
                np.save(output / "progress.npy", parsed["progress"])
                np.save(output / "final_frames.npy", parsed["final_frames"])
                frames = np.clip((parsed["final_frames"].transpose(0, 2, 3, 1) + 1) * 127.5, 0, 255).astype(np.uint8)
                Image.fromarray(np.concatenate([labeled(f, f"Predicted final view {i}") for i, f in enumerate(frames)], axis=1)).save(output / "final_frames.png")
            after = snapshot(artifact_root)
            copied = []
            for path, identity in after.items():
                if before.get(path) != identity:
                    dest = output / "artifacts" / path.relative_to(Path(artifact_root).resolve())
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(path, dest)
                    copied.append(dest.relative_to(output).as_posix())
            report["collected_artifacts"] = copied
            rng_records = [read_json(output / p) for p in copied
                           if Path(p).name.startswith("inference_") and p.endswith(".json")]
            if rng_records and all(r.get("rng_reset_per_request") for r in rng_records):
                report["server_seed_controlled"] = True
                report["server_seeds"] = sorted({r["seed"] for r in rng_records})
                report["bitwise_determinism_guaranteed"] = False
            report["future_videos"] = [p for p in copied if p.endswith(".mp4")]
            report["result_videos"] = archive_result_videos(output, report["future_videos"])
            engine_chunks = [p for p in copied if p.endswith("/action_chunk_engine.npy")]
            if model == "openwam" and len(engine_chunks) == 1:
                chunk = action_array(np.load(output / engine_chunks[0], allow_pickle=False), cfg.get("action_dim"))
                np.save(output / "engine_actions.npy", chunk)
                report["engine_action_shape"] = list(chunk.shape)
                report["engine_action_semantics"] = "Full engine chunk; use checkpoint action units/normalization"
            if not report["future_videos"]:
                report["warnings"].append("Full predicted video not collected. See server_artifacts; final frames are not a video.")
            report["status"] = "completed"
    except Exception as exc:
        report.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        write_json(output / "result.json", report)
        render_run(output)
    return output


def main(model):
    p = argparse.ArgumentParser(description=f"Official {model} inference; --dry-run prepares request only")
    p.add_argument("--observation", type=Path, required=True)
    p.add_argument("--config", type=Path, default=ROOT / "configs/models" / f"{model}.yaml")
    p.add_argument("--output", type=Path)
    p.add_argument("--server")
    p.add_argument("--actions", type=Path)
    p.add_argument("--server-artifacts", help="Path on inference server to save video; use a dedicated empty folder")
    p.add_argument("--artifact-root", type=Path, help="Same folder mounted on this client; changed MP4 files are collected")
    p.add_argument("--timeout", type=float, default=600)
    p.add_argument("--seed", type=int, default=0, help="Client seed; upstream server seed is separately configured")
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()
    actions = np.load(a.actions, allow_pickle=False) if a.actions else None
    print(run(model, a.observation, a.config, a.output, a.server, actions, a.dry_run,
              a.server_artifacts, a.artifact_root, a.timeout, a.seed))
