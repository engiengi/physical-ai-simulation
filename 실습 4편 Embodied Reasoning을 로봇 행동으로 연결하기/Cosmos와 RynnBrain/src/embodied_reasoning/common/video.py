from __future__ import annotations

from pathlib import Path
from typing import Any, Iterator

import cv2
import numpy as np

def probe_video(path: str | Path) -> dict[str, Any]:
    source = Path(path)
    capture = cv2.VideoCapture(str(source))
    if not capture.isOpened():
        raise ValueError(f"Could not decode video: {source}")
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    capture.release()
    if width <= 0 or height <= 0 or fps <= 0 or frame_count <= 0:
        raise ValueError(f"Invalid video metadata: {source}")
    return {
        "path": str(source.resolve()),
        "width": width,
        "height": height,
        "fps": fps,
        "frame_count": frame_count,
        "duration_seconds": frame_count / fps,
    }


def iter_frames(path: str | Path) -> Iterator[np.ndarray]:
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise ValueError(f"Could not decode video: {path}")
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            yield frame
    finally:
        capture.release()


def sample_video_frames_with_metadata(
    path: str | Path, count: int, output_dir: str | Path
) -> tuple[list[Path], list[dict[str, Any]]]:
    if count <= 0:
        raise ValueError("count must be positive")
    metadata = probe_video(path)
    frames = list(iter_frames(path))
    if not frames:
        raise ValueError(f"No frames decoded from: {path}")
    indices = np.linspace(0, len(frames) - 1, min(count, len(frames))).round().astype(int)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    mappings: list[dict[str, Any]] = []
    for sequence, index in enumerate(indices):
        destination = output_dir / f"frame_{sequence:03d}.jpg"
        if not cv2.imwrite(str(destination), frames[int(index)]):
            raise RuntimeError(f"Could not write frame: {destination}")
        paths.append(destination)
        mappings.append(
            {
                "model_frame_index": sequence,
                "source_frame_index": int(index),
                "source_time_seconds": int(index) / float(metadata["fps"]),
                "path": str(destination.resolve()),
            }
        )
    return paths, mappings
