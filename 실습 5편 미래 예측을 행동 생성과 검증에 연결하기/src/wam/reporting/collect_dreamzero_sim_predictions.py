
from pathlib import Path as _RunPath
import sys as _run_sys
_run_sys.path.insert(0, str(next(p for p in _RunPath(__file__).resolve().parents if (p / "course_runs.py").is_file())))
from course_runs import new_output, latest_output


# Direct-file execution and editable installs share one project root.
from pathlib import Path as _WamPath
import sys as _wam_sys
_wam_root = next(p for p in _WamPath(__file__).resolve().parents if (p / "pyproject.toml").is_file() and (p / "configs").is_dir())
_wam_sys.path.insert(0, str(_wam_root / "src"))
"""Associate backed-up native predictions with completed D4 sessions conservatively.

Requires preserved source mtimes (rsync -a), UTC cloud clock and exactly one
native reset video per episode. Ambiguous matches stop instead of guessing.
This does not contact or delete cloud resources and does not re-encode video.
"""
import argparse
import hashlib
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = _wam_root
sys.path.insert(0, str(ROOT))
from wam.common.io import read_json, write_json
from wam.reporting.build_dreamzero_sim_materials import video_info


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def expected_native_frames(requests, max_chunk_size=4):
    # Pinned checkpoint max_chunk_size=4, num_frame_per_block=2, local_attn_size=9.
    # The context restarts every 4 requests and returns an extra conditioning
    # latent at each restart. VAE decoding gives 4*(latent_count-1)+1 frames.
    if requests < 1 or max_chunk_size < 1:
        raise ValueError("Positive request count and context size required")
    return 8*requests + 1 + 4*((requests-1)//max_chunk_size)


def verify_request_evidence(backup, episode, record):
    import numpy as np
    from PIL import Image
    safe_session = hashlib.sha256(record["session_id"].encode()).hexdigest()[:20]
    directories = list((backup / "server_dreamzero_d4").glob(f"**/request_evidence/{safe_session}"))
    if len(directories) != 1:
        raise ValueError(f"Expected one recorded server session: {safe_session}")
    chunks = read_json(episode / "chunks.json")
    metadata = sorted(directories[0].glob("request_*/metadata.json"))
    if len(metadata) != len(chunks):
        raise ValueError("Server/client request counts differ")
    noise_seeds = set()
    matched_images = 0
    for i, (meta_path, chunk) in enumerate(zip(metadata, chunks)):
        meta = read_json(meta_path)
        if "noise_seed" in meta:
            noise_seeds.add(meta["noise_seed"])
        server_action = np.load(meta_path.parent / "actions.npy")
        client_action = np.load(episode / "input_frames" / chunk["folder"] / "predicted_actions.npy")
        if (meta["session_id"] != record["session_id"] or meta["request_index"] != i
                or not np.array_equal(server_action, client_action)
                or hashlib.sha256(client_action.tobytes()).hexdigest() != meta["action_sha256"]):
            raise ValueError(f"Request evidence mismatch at {i}")
        if "instruction" in record and meta.get("prompt") != record["instruction"]:
            raise ValueError(f"Request prompt mismatch at {i}")
        for key, expected_hash in meta.get("observation_image_sha256", {}).items():
            name = key.rsplit("/", 1)[-1] + ".png"
            pixels = np.asarray(Image.open(episode / "input_frames" / chunk["folder"] / name))
            if hashlib.sha256(pixels.tobytes()).hexdigest() != expected_hash:
                raise ValueError(f"Request input image mismatch at {i}: {key}")
            matched_images += 1
    if len(noise_seeds) > 1:
        raise ValueError("Model sampler seed changed within the episode")
    return {"session_id": record["session_id"], "matched_requests": len(chunks),
            "actions_identical_server_client": True, "server_evidence": str(directories[0]),
            "matched_input_images": matched_images,
            "recorded_model_noise_seeds": sorted(noise_seeds)}


def collect(backup, results, require_request_evidence=False):
    backup=latest_output(backup);results=latest_output(results)
    videos = sorted((backup / "server_dreamzero_d4").rglob("*.mp4"))
    assigned = set()
    rows = []
    skipped = []
    for result_path in sorted(results.glob("scene_*/episode_*/result.json")):
        record = read_json(result_path)
        if record["status"] != "completed":
            skipped.append({"result": str(result_path), "status": record["status"], "reason": "preserved incomplete episode; no prediction association"})
            continue
        if not videos:
            raise ValueError("No backed-up native predictions for completed episode")
        start = datetime.fromisoformat(record["started_at_utc"]).timestamp()
        end = datetime.fromisoformat(record["finished_at_utc"]).timestamp()
        matches = [p for p in videos if start <= p.stat().st_mtime <= end]
        if len(matches) != 1 or matches[0] in assigned:
            raise ValueError(f"Ambiguous native-video/session association: {result_path}: {matches}")
        source = matches[0]
        info = video_info(source)
        # Include conditioning latents at the official sliding-context restarts.
        if info["decoded_frames"] != expected_native_frames(record["inference_requests"]) or info["fps"] != 5:
            raise ValueError("Native export shape differs from the pinned server; inspect manually")
        dest = result_path.parent / "result_video" / source.name
        dest.parent.mkdir(exist_ok=True)
        if dest.exists() and sha256(dest) != sha256(source):
            raise FileExistsError(f"Refusing to overwrite different native video: {dest}")
        if not dest.exists():
            shutil.copy2(source, dest)
        if sha256(dest) != info["sha256"]:
            raise ValueError("Copied prediction checksum mismatch")
        row = {"session_id": record["session_id"], "scene": record["scene"],
               "episode": result_path.parent.name, "source_backup_path": str(source.resolve()),
               "saved_path": dest.relative_to(result_path.parent).as_posix(), **info,
               "source_modified_at_utc": datetime.fromtimestamp(source.stat().st_mtime, timezone.utc).isoformat(),
               "association": "Single reset-export file within this session's start/finish window; native frame count checked",
               "reencoded": False, "retimed": False,
               "warning": "Accumulated model predictions, not a recording of robot motion of the MP4's duration; native 5 FPS is not physical-time alignment."}
        if require_request_evidence:
            row["per_request_verification"] = verify_request_evidence(backup, result_path.parent, record)
        write_json(result_path.parent / "native_prediction_provenance.json", row)
        record["future_videos"] = [row["saved_path"]]
        record["future_collection"] = "Checksum-verified copy from cloud backup; see native_prediction_provenance.json"
        write_json(result_path, record)
        assigned.add(source)
        rows.append(row)
    write_json(results / "native_prediction_skipped.json", skipped)
    write_json(results / "native_prediction_collection.json", rows)
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--backup", type=Path, required=True)
    p.add_argument("--results", type=Path, required=True)
    p.add_argument("--require-request-evidence", action="store_true")
    a = p.parse_args()
    for row in collect(a.backup.resolve(), a.results.resolve(), a.require_request_evidence):
        print(row["scene"], row["saved_path"], row["sha256"])
