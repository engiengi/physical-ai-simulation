from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


class VideoWriter:
    def __init__(self, path: str | Path, fps: int = 20):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.fps = fps
        self._writer = None

    def add(self, frame_rgb: np.ndarray) -> None:
        frame = np.asarray(frame_rgb, dtype=np.uint8)
        if self._writer is None:
            h, w = frame.shape[:2]
            self._writer = cv2.VideoWriter(
                str(self.path), cv2.VideoWriter_fourcc(*"mp4v"), self.fps, (w, h)
            )
            if not self._writer.isOpened():
                raise RuntimeError(f"Could not open video writer: {self.path}")
        self._writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))

    def close(self) -> None:
        if self._writer is not None:
            self._writer.release()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


def tiled_views(
    main: np.ndarray,
    wrist: np.ndarray,
    status: str | list[str] = "",
    *,
    status_mode: str = "overlay",
) -> np.ndarray:
    h = min(main.shape[0], wrist.shape[0])
    main = cv2.resize(main, (h, h))
    wrist = cv2.resize(wrist, (h, h))
    frame = np.concatenate([main, wrist], axis=1)
    if status:
        lines = [status] if isinstance(status, str) else status
        height = min(frame.shape[0], 12 + 23 * len(lines))
        if status_mode == "header":
            header = np.zeros((height, frame.shape[1], 3), dtype=np.uint8)
            frame = np.concatenate([header, frame], axis=0)
        elif status_mode == "overlay":
            overlay = frame.copy()
            cv2.rectangle(overlay, (0, 0), (frame.shape[1], height), (0, 0, 0), -1)
            frame = cv2.addWeighted(overlay, 0.58, frame, 0.42, 0)
        else:
            raise ValueError(f"Unknown status mode: {status_mode}")
        for index, line in enumerate(lines):
            rendered = str(line)
            if len(rendered) > 105:
                rendered = rendered[:102] + "..."
            cv2.putText(
                frame,
                rendered,
                (10, 22 + 23 * index),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (255, 255, 0),
                1,
                cv2.LINE_AA,
            )
    return frame
