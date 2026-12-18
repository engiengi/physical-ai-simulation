
# Direct-file execution and editable installs share one project root.
from pathlib import Path as _WamPath
import sys as _wam_sys
_wam_root = next(p for p in _WamPath(__file__).resolve().parents if (p / "pyproject.toml").is_file() and (p / "configs").is_dir())
_wam_sys.path.insert(0, str(_wam_root / "src"))
from pathlib import Path
import shutil
import subprocess
import io

import cv2
import numpy as np
from PIL import Image, ImageDraw


def read_frame(path, frame=0, timestamp=None):
    path = Path(path)
    if path.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp"):
        if frame != 0 or timestamp is not None:
            raise ValueError("Still images have only frame 0")
        return np.asarray(Image.open(path).convert("RGB"))
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise ValueError(f"Cannot decode {path}")
        if timestamp is not None:
            frame = round(float(timestamp) * cap.get(cv2.CAP_PROP_FPS))
        if frame < 0:
            raise ValueError("Negative frame index")
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame)
        ok, image = cap.read()
        if not ok:
            if shutil.which("ffmpeg"):
                command = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-i", str(path),
                           "-vf", f"select=eq(n\\,{int(frame)})", "-frames:v", "1", "-f", "image2pipe", "-c:v", "png", "pipe:1"]
                result = subprocess.run(command, capture_output=True)
                if result.returncode == 0 and result.stdout:
                    return np.asarray(Image.open(io.BytesIO(result.stdout)).convert("RGB"))
            raise ValueError(f"Missing or undecodable frame {frame}: {path}")
        return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    finally:
        cap.release()


def read_video(path):
    """Decode all frames for bounded validation/material jobs, returning RGB and FPS."""
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    frames = []
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    finally:
        cap.release()
    if not frames or fps <= 0:
        raise ValueError(f"Invalid video: {path}")
    return np.stack(frames), fps


def write_video(path, frames, fps):
    frames = np.asarray(frames)
    if frames.ndim != 4 or frames.shape[-1] != 3 or len(frames) == 0 or fps <= 0:
        raise ValueError("Video requires nonempty THWC RGB and positive FPS")
    if frames.dtype != np.uint8:
        raise ValueError("Video must be uint8; convert explicit value ranges first")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    h, w = frames.shape[1:3]
    # Even dimensions are required by common video encoders.
    w, h = w - w % 2, h - h % 2
    if not w or not h:
        raise ValueError("Video dimensions must be at least 2x2")
    if shutil.which("ffmpeg"):
        # Browser-compatible H.264 so generated HTML can play the MP4 directly.
        command = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
                   "-f", "rawvideo", "-pix_fmt", "rgb24", "-s:v", f"{w}x{h}",
                   "-r", str(fps), "-i", "pipe:0", "-an", "-c:v", "libx264",
                   "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p",
                   "-movflags", "+faststart", str(path)]
        result = subprocess.run(command, input=frames[:, :h, :w].tobytes(), capture_output=True)
        if result.returncode:
            raise RuntimeError(f"ffmpeg encoding failed: {result.stderr.decode(errors='replace')}")
        read_frame(path)
        return
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    if not writer.isOpened():
        raise RuntimeError(f"Video encoder unavailable: {path}")
    try:
        for frame in frames:
            writer.write(cv2.cvtColor(frame[:h, :w], cv2.COLOR_RGB2BGR))
    finally:
        writer.release()
    read_frame(path)


def labeled(image, label, size=(480, 320)):
    out = Image.new("RGB", size, "#14243c")
    if image is not None:
        im = Image.fromarray(np.asarray(image, dtype=np.uint8))
        im.thumbnail((size[0], size[1] - 34))
        out.paste(im, ((size[0] - im.width) // 2, 34))
    ImageDraw.Draw(out).text((10, 10), label, fill="white")
    return np.asarray(out)


def triptych(current, predicted_path, actual_path, output, fps=8, max_frames=256):
    """Time-aligned presentation, not a quality metric. Missing inputs are labeled."""
    caps = [cv2.VideoCapture(str(p)) if p else None for p in (predicted_path, actual_path)]
    try:
        lengths = [c.get(cv2.CAP_PROP_FRAME_COUNT) / c.get(cv2.CAP_PROP_FPS)
                   for c in caps if c and c.isOpened() and c.get(cv2.CAP_PROP_FPS) > 0]
        n = min(max_frames, max(1, int(max(lengths, default=1) * fps)))
        frames = []
        for i in range(n):
            row = [labeled(current, "Current observation")]
            for cap, title in zip(caps, ("Predicted future", "Recorded future (not counterfactual GT)")):
                image = None
                if cap and cap.isOpened():
                    cap.set(cv2.CAP_PROP_POS_MSEC, i / fps * 1000)
                    ok, bgr = cap.read()
                    if ok:
                        image = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                row.append(labeled(image, title if image is not None else title + " : unavailable"))
            frames.append(np.concatenate(row, axis=1))
        write_video(output, np.stack(frames), fps)
    finally:
        for cap in caps:
            if cap:
                cap.release()
