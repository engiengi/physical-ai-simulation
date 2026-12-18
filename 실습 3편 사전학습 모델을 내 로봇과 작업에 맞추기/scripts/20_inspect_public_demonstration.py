"""Inspect one released LIBERO episode without a simulator or policy weights.

Optional dependencies: pyarrow, pillow. Downloads are explicit (--download),
revision-pinned, and limited to one data shard plus its metadata (~101 MB).
"""

from __future__ import annotations

import argparse
import io
import json
import math
import urllib.request
from pathlib import Path

import pyarrow.compute as pc
import pyarrow.parquet as pq
from PIL import Image


REPO = "HuggingFaceVLA/libero"
REVISION = "86958911c0f959db2bbbdb107eb3e17c5f9c798e"
FILES = {
    "dataset-info.json": "meta/info.json",
    "dataset-tasks.parquet": "meta/tasks.parquet",
    "dataset-sample.parquet": "data/chunk-000/file-000.parquet",
}
CAMERAS = ("observation.images.image", "observation.images.image2")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, default=Path("outputs/public_data_review/source"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/public_data_review/episode_0"))
    parser.add_argument("--download", action="store_true", help="Download missing pinned source files.")
    parser.add_argument("--episode", type=int, default=0)
    parser.add_argument("--frames", type=int, nargs=3, help="Three frame indices to inspect")
    parser.add_argument("--data-file", type=Path, help="Local shard with the same LeRobot parquet schema")
    args = parser.parse_args()
    args.source_dir.mkdir(parents=True, exist_ok=True)
    for filename, remote_path in FILES.items():
        destination = args.source_dir / filename
        if destination.exists():
            continue
        if not args.download:
            parser.error(f"Missing {destination}; add --download to fetch the public sample.")
        url = f"https://huggingface.co/datasets/{REPO}/resolve/{REVISION}/{remote_path}"
        partial = destination.with_suffix(destination.suffix + ".partial")
        urllib.request.urlretrieve(url, partial)
        partial.replace(destination)

    info = json.loads((args.source_dir / "dataset-info.json").read_text())
    task_rows = pq.read_table(args.source_dir / "dataset-tasks.parquet").to_pylist()
    tasks = {row["task_index"]: row["__index_level_0__"] for row in task_rows}
    table = pq.read_table(args.data_file or args.source_dir / "dataset-sample.parquet")
    rows = table.filter(pc.equal(table["episode_index"], args.episode)).to_pylist()
    if not rows or [r["frame_index"] for r in rows] != list(range(len(rows))):
        raise ValueError(f"Episode {args.episode} is missing or has non-contiguous frame indices; select an episode present in this shard.")
    for row in rows:
        if len(row["observation.state"]) != 8 or len(row["action"]) != 7:
            raise ValueError("Unexpected state/action dimensions.")
        if not all(math.isfinite(v) for v in row["observation.state"] + row["action"]):
            raise ValueError("Non-finite state/action value.")
        if abs(row["timestamp"] - row["frame_index"] / info["fps"]) > 1e-4:
            raise ValueError("Frame index and stored timestamp disagree.")
    task_ids = {row["task_index"] for row in rows}
    if len(task_ids) != 1:
        raise ValueError("Episode contains inconsistent task IDs.")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    frame_indices = args.frames or [0, len(rows) // 2, len(rows) - 1]
    if any(not 0 <= i < len(rows) for i in frame_indices):raise ValueError("Selected frame outside episode")
    montage = Image.new("RGB", (768, 512))
    selected = []
    for column, frame_index in enumerate(frame_indices):
        row = rows[frame_index]
        selected.append({key: value for key, value in row.items() if key not in CAMERAS})
        for camera_index, camera_key in enumerate(CAMERAS):
            image = Image.open(io.BytesIO(row[camera_key]["bytes"])).convert("RGB")
            if image.size != (256, 256):
                raise ValueError(f"Unexpected image dimensions: {image.size}")
            image.save(args.output_dir / f"frame_{frame_index:03d}_camera_{camera_index}.png")
            montage.paste(image, (column * 256, camera_index * 256))
    montage.save(args.output_dir / "sample-six-frames.png")
    result = {
        "repo_id": REPO,
        "revision": REVISION,
        "data_file": str(args.data_file or args.source_dir / "dataset-sample.parquet"),
        "episode_index": args.episode,
        "task": tasks[next(iter(task_ids))],
        "episode_frames": len(rows),
        "fps": info["fps"],
        "dataset_episodes": info["total_episodes"],
        "dataset_frames": info["total_frames"],
        "selected_frames": selected,
        "note": "Recorded demonstrations, not policy evaluation. Action values are controller commands.",
    }
    (args.output_dir / "sample-analysis.json").write_text(json.dumps(result, ensure_ascii=False, indent=2))
    print(f"{REPO}@{REVISION}: Episode {args.episode}, {len(rows)} frames, {info['fps']} FPS")
    print(result["task"])
    print(f"Saved images and state/action records to {args.output_dir}")


if __name__ == "__main__":
    main()
