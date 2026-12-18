
# Direct-file execution and editable installs share one project root.
from pathlib import Path as _WamPath
import sys as _wam_sys
_wam_root = next(p for p in _WamPath(__file__).resolve().parents if (p / "pyproject.toml").is_file() and (p / "configs").is_dir())
_wam_sys.path.insert(0, str(_wam_root / "src"))
"""Fetch selected official LIBERO v3 episodes and preserve unmodified two-camera source videos."""
import argparse
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
from PIL import Image
from wam.common.io import ROOT, read_json, write_json
from wam.common.video_utils import read_frame


def prepare(root, episodes, frame_ratio=.35, download=False):
    root = Path(root).resolve()
    if download:
        from huggingface_hub import HfApi, snapshot_download
        revision = HfApi().dataset_info("OpenWAM/LIBERO").sha
        snapshot_download("OpenWAM/LIBERO", repo_type="dataset", revision=revision, local_dir=root, allow_patterns=["meta/*"])
        write_json(root / "lab_download_manifest.json", {"repo_id": "OpenWAM/LIBERO", "revision": revision})
    else:
        revision = read_json(root / "lab_download_manifest.json")["revision"]
    info = read_json(root / "meta/info.json")
    if read_json(root / "meta/conversion.json").get("output_representation") != "native_delta_eef10":
        raise ValueError("Expected official native EEF10 conversion")
    metadata = pq.read_table(root / "meta/episodes/chunk-000/file-000.parquet").to_pylist()
    tasks = pq.read_table(root / "meta/tasks.parquet").to_pylist()
    selections = []
    for episode in episodes:
        meta = next(row for row in metadata if row["episode_index"] == episode)
        data_path = info["data_path"].format(chunk_index=meta["data/chunk_index"], file_index=meta["data/file_index"])
        sources = {}
        for name, key in (("head", "observation.images.image"), ("left_wrist", "observation.images.image2")):
            prefix = f"videos/{key}"
            sources[name] = info["video_path"].format(video_key=key, chunk_index=meta[prefix+"/chunk_index"], file_index=meta[prefix+"/file_index"])
        if download:
            snapshot_download("OpenWAM/LIBERO", repo_type="dataset", revision=revision, local_dir=root,
                              allow_patterns=[data_path, *sources.values()])
        rows = [r for r in pq.read_table(root / data_path).to_pylist() if int(r["episode_index"]) == episode]
        index = min(len(rows)-1, int(len(rows)*frame_ratio))
        row = rows[index]
        task_index = int(row["task_index"])
        task = next((t for i, t in enumerate(tasks) if int(t.get("task_index", i)) == task_index), None)
        instruction = (task.get("task") or task.get("__index_level_0__")) if task else None
        if not isinstance(instruction, str):
            raise ValueError(f"Cannot resolve task {task_index}: {task}")
        output = ROOT / "data/prepared/libero_examples" / f"episode_{episode:04}"
        if (output / "observation.json").exists():
            selections.append({"episode": episode, "frame": index, "instruction": instruction, "observation": str(output / "observation.json")})
            continue
        output.mkdir(parents=True, exist_ok=True)
        cameras, source_videos = {}, []
        for name, source in sources.items():
            key = "observation.images.image" if name == "head" else "observation.images.image2"
            timestamp = float(meta[f"videos/{key}/from_timestamp"]) + float(row["timestamp"])
            rgb = read_frame(root / source, timestamp=timestamp)
            Image.fromarray(rgb).save(output / f"{name}.png")
            cameras[name] = f"{name}.png"
            source_videos.append({"path": str(root / source), "view": name,
                                  "role": "unmodified recorded source video; only selected frame is input",
                                  "selected_timestamp": timestamp})
        obs = {"schema_version": 1, "synthetic": False, "instruction": instruction,
               "cameras": cameras, "state": row["observation.state"],
               "state_layout": "libero_eef_xyz_rot6d_open_scale10", "source_videos": source_videos,
               "extra": {"provenance": {"dataset": "OpenWAM/LIBERO", "revision": revision,
                         "episode": episode, "frame": index, "timestamp": row["timestamp"], "fps": info["fps"]}}}
        np.save(output / "recorded_actions.npy", np.asarray([r["action"] for r in rows[index:index+32]], dtype=np.float32))
        write_json(output / "observation.json", obs)
        selections.append({"episode": episode, "frame": index, "instruction": instruction, "observation": str(output / "observation.json")})
    write_json(root.parent / "libero_examples/selection.json", selections)
    return selections


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", type=Path, default=ROOT / "data/raw/openwam_libero")
    p.add_argument("--episodes", nargs="+", type=int, default=[0, 50, 100])
    p.add_argument("--frame-ratio", type=float, default=.35)
    p.add_argument("--download", action="store_true")
    a = p.parse_args()
    if not 0 <= a.frame_ratio < 1:
        p.error("frame-ratio must be in [0,1)")
    print(prepare(a.dataset, a.episodes, a.frame_ratio, a.download))
