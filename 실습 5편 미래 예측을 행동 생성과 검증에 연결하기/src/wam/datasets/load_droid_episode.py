
from pathlib import Path as _RunPath
import sys as _run_sys
_run_sys.path.insert(0, str(next(p for p in _RunPath(__file__).resolve().parents if (p / "course_runs.py").is_file())))
from course_runs import new_output, latest_output


# Direct-file execution and editable installs share one project root.
from pathlib import Path as _WamPath
import sys as _wam_sys
_wam_root = next(p for p in _WamPath(__file__).resolve().parents if (p / "pyproject.toml").is_file() and (p / "configs").is_dir())
_wam_sys.path.insert(0, str(_wam_root / "src"))
"""Extract one official DreamZero LeRobot v2 episode into a portable observation."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from wam.common.io import read_json, write_json
from wam.common.video_utils import read_frame, write_video


def extract(root, episode, frame, output, horizon=24):
    import pyarrow.parquet as pq
    root, output = Path(root).resolve(), Path(output).resolve()
    info = read_json(root / "meta/info.json")
    if not str(info.get("codebase_version", "v2")).startswith("v2"):
        raise ValueError("This loader targets DreamZero's official LeRobot v2 export; v3 needs timestamp/file-offset mapping")
    if episode < 0 or frame < 0 or horizon < 1:
        raise ValueError("episode/frame >= 0 and horizon > 0 required")
    chunk = episode // int(info.get("chunks_size", 1000))
    fields = dict(episode_chunk=chunk, episode_index=episode)
    parquet = root / info.get("data_path", "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet").format(**fields)
    table = pq.read_table(parquet)
    if frame >= table.num_rows:
        raise ValueError(f"Frame {frame} exceeds episode length {table.num_rows}")
    row = table.slice(frame, 1).to_pylist()[0]
    if int(row.get("episode_index",episode)) != episode or int(row.get("frame_index",frame)) != frame:
        raise ValueError("Requested episode/frame does not match stored row")
    if not np.isfinite(float(row["timestamp"])) or abs(float(row["timestamp"])-frame/float(info["fps"])) > 1/float(info["fps"]):
        raise ValueError("Stored timestamp differs from selected frame by more than one frame")
    instruction = row.get("language_instruction")
    if not instruction:
        tasks = [json.loads(line) for line in (root / "meta/tasks.jsonl").read_text().splitlines() if line.strip()]
        instruction = next((x["task"] for x in tasks if int(x["task_index"]) == int(row["task_index"])), None)
    if not instruction:
        raise ValueError("Episode lacks a language instruction")
    state = np.asarray(row["observation.state"], dtype=np.float32)
    if state.shape != (14,) or not np.isfinite(state).all():
        raise ValueError("Expected official DreamZero DROID 14D state")
    names = info["features"]["observation.state"].get("names")
    if names != ["cartesian_position", "gripper_position", "joint_position"]:
        raise ValueError(f"Verify dataset state ordering before use: {names}")
    output = new_output(output)
    cameras = {}
    source_videos = []
    mapping = {"exterior_1": "exterior_image_1_left", "exterior_2": "exterior_image_2_left", "wrist": "wrist_image_left"}
    for short, original in mapping.items():
        key = "observation.images." + original
        template = info.get("video_path", "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4")
        source = root / template.format(**fields, video_key=key)
        source_videos.append({"path": str(source), "view": short, "role": "recorded_episode_source; model consumes selected frame only"})
        rgb = read_frame(source, timestamp=float(row["timestamp"]))
        Image.fromarray(rgb).save(output / f"{short}.png")
        cameras[short] = {"path": f"{short}.png"}
        future_rows = table.slice(frame + 1, horizon).to_pylist()
        if future_rows:
            frames = [read_frame(source, timestamp=float(r["timestamp"])) for r in future_rows]
            write_video(output / f"actual_future_{short}.mp4", np.stack(frames), float(info["fps"]))
    obs = {"schema_version": 1, "instruction": instruction, "state": state,
           "state_layout": "droid_cartesian6_gripper1_joint7", "cameras": cameras,
           "source_videos": source_videos,
           "source": {"root": str(root), "episode": episode, "frame": frame, "timestamp": row["timestamp"]},
           "ground_truth": {"role": "recorded continuation only; excluded from model request"}}
    write_json(output / "observation.json", obs)
    return output / "observation.json"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", type=Path, required=True)
    p.add_argument("--episode", type=int, required=True)
    p.add_argument("--frame", type=int, default=0)
    p.add_argument("--horizon", type=int, default=24)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    print(extract(a.dataset, a.episode, a.frame, a.output, a.horizon))


if __name__ == "__main__":
    main()
