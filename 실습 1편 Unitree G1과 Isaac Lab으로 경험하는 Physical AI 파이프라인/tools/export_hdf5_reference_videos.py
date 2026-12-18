#!/usr/bin/env python3
"""Export evenly spaced HDF5 episodes as compact manuscript reference videos."""

from __future__ import annotations

import argparse
import json
import math
import subprocess
from pathlib import Path

import cv2
import h5py
import numpy as np


def natural_key(name: str) -> tuple[int, str]:
    suffix = name.rsplit("_", 1)[-1]
    return (int(suffix), name) if suffix.isdigit() else (2**31 - 1, name)


def select_indices(total: int, count: int) -> list[int]:
    if total <= count:
        return list(range(total))
    return sorted({int(round(value)) for value in np.linspace(0, total - 1, count)})


def open_writer(path: Path, fps: float, width: int, height: int) -> subprocess.Popen[bytes]:
    command = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s:v",
        f"{width}x{height}",
        "-r",
        str(fps),
        "-i",
        "-",
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        "fast",
        "-crf",
        "23",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(path),
    ]
    return subprocess.Popen(command, stdin=subprocess.PIPE)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--count", type=int, default=10)
    parser.add_argument("--fps", type=float, default=50.0)
    parser.add_argument("--camera-key", default="camera_obs/robot_head_cam_rgb")
    args = parser.parse_args()
    if args.count <= 0 or args.fps <= 0:
        raise SystemExit("--count and --fps must be positive")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    results: list[dict[str, object]] = []
    thumbnails: list[np.ndarray] = []

    with h5py.File(args.dataset, "r") as source:
        episodes = sorted(source["data"].keys(), key=natural_key)
        for index in select_indices(len(episodes), args.count):
            name = episodes[index]
            group = source[f"data/{name}"]
            frames = group[args.camera_key]
            height, width = map(int, frames.shape[1:3])
            # A single vectorized HDF5 read is substantially faster than
            # decompressing the gzip-backed dataset one frame at a time.
            frame_array = np.asarray(frames)
            video_path = args.output_dir / f"{index:03d}_{name}.mp4"
            writer = open_writer(video_path, args.fps, width, height)
            assert writer.stdin is not None
            try:
                for frame in frame_array:
                    writer.stdin.write(np.asarray(frame).tobytes())
            finally:
                writer.stdin.close()
            if writer.wait() != 0:
                raise RuntimeError(f"ffmpeg failed while writing {video_path}")

            middle = frame_array[len(frame_array) // 2]
            thumb = cv2.resize(cv2.cvtColor(middle, cv2.COLOR_RGB2BGR), (320, 240))
            cv2.rectangle(thumb, (0, 0), (320, 30), (0, 0, 0), thickness=-1)
            cv2.putText(thumb, name, (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
            thumbnails.append(thumb)
            results.append(
                {
                    "dataset_index": index,
                    "episode": name,
                    "success": bool(group.attrs.get("success", False)),
                    "num_frames": int(frames.shape[0]),
                    "duration_seconds": round(float(frames.shape[0]) / args.fps, 3),
                    "resolution": [width, height],
                    "codec": "h264/libx264",
                    "video": video_path.name,
                    "size_bytes": video_path.stat().st_size,
                }
            )

    columns = min(5, len(thumbnails))
    rows = math.ceil(len(thumbnails) / columns)
    blank = np.zeros_like(thumbnails[0])
    padded = thumbnails + [blank] * (rows * columns - len(thumbnails))
    montage = cv2.vconcat([cv2.hconcat(padded[row * columns : (row + 1) * columns]) for row in range(rows)])
    cv2.imwrite(str(args.output_dir / "selected_episodes_montage.jpg"), montage)
    summary = {
        "source_dataset": str(args.dataset),
        "source_episode_count": len(episodes),
        "exported_episode_count": len(results),
        "all_exported_successful": all(bool(item["success"]) for item in results),
        "episodes": results,
    }
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
