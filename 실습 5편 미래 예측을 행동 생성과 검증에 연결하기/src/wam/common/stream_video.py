
# Direct-file execution and editable installs share one project root.
from pathlib import Path as _WamPath
import sys as _wam_sys
_wam_root = next(p for p in _WamPath(__file__).resolve().parents if (p / "pyproject.toml").is_file() and (p / "configs").is_dir())
_wam_sys.path.insert(0, str(_wam_root / "src"))
"""Lossless-in-time streaming MP4 writer: no interpolation, looping or speed edits."""
import shutil
import subprocess
from pathlib import Path

import numpy as np


class StreamVideo:
    def __init__(self, path, shape, fps):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.path.exists():
            raise FileExistsError(self.path)
        self.shape = tuple(shape)
        h, w, channels = self.shape
        if channels != 3 or h % 2 or w % 2 or fps <= 0:
            raise ValueError("RGB, even dimensions and positive FPS required")
        binary = shutil.which("ffmpeg")
        if not binary:
            raise RuntimeError("ffmpeg required before starting the rollout")
        self.log = self.path.with_suffix(".ffmpeg.log").open("w")
        self.process = subprocess.Popen([
            binary, "-nostdin", "-v", "error", "-n", "-f", "rawvideo",
            "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(fps),
            "-i", "pipe:0", "-an", "-c:v", "libx264", "-preset", "veryfast",
            "-crf", "18", "-threads", "2", "-pix_fmt", "yuv420p",
            "-movflags", "+faststart", str(self.path)],
            stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=self.log)
        self.frames = 0
        self.closed = False

    def write(self, frame):
        frame = np.asarray(frame)
        if self.closed or frame.dtype != np.uint8 or frame.shape != self.shape:
            raise ValueError("Writer closed or invalid RGB frame shape/dtype")
        self.process.stdin.write(frame.tobytes())
        self.frames += 1

    def close(self):
        if self.closed:
            return
        self.closed = True
        try:
            self.process.stdin.close()
            code = self.process.wait(timeout=60)
            if code:
                raise RuntimeError(f"Video encoding failed: {self.path} ({code})")
        finally:
            if self.process.poll() is None:
                self.process.terminate()
                self.process.wait(timeout=10)
            self.log.close()
