"""Faithful 6.4-second prediction comparisons, source archive, and action plots."""

from pathlib import Path as _RunPath
import sys as _run_sys
_run_sys.path.insert(0, str(next(p for p in _RunPath(__file__).resolve().parents if (p / "course_runs.py").is_file())))
from course_runs import new_output, latest_output

from pathlib import Path
import argparse
import hashlib
import io
import json
import shutil
import subprocess

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

FONT = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
BG = (20, 36, 59)
RESAMPLING = getattr(Image, "Resampling", Image)


def load_frames(path):
    cap = cv2.VideoCapture(str(path))
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    cap.release()
    if not frames:
        raise ValueError(f"No decoded frames: {path}")
    return frames


def label(canvas, xy, text, size=22, color="white"):
    ImageDraw.Draw(canvas).text(xy, text, font=ImageFont.truetype(FONT, size), fill=color)


def fitted(canvas, image, box):
    image = Image.fromarray(image) if isinstance(image, np.ndarray) else image.copy()
    x, y, width, height = box
    image.thumbnail((width, height), RESAMPLING.LANCZOS)
    canvas.paste(image, (x + (width - image.width)//2, y + (height - image.height)//2))


def write_video(path, frames, fps=5):
    width, height = frames[0].size
    command = ["ffmpeg", "-nostdin", "-v", "error", "-n", "-f", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{width}x{height}", "-r", str(fps), "-i", "-", "-an", "-c:v", "libx264",
        "-crf", "18", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path)]
    process = subprocess.Popen(command, stdin=subprocess.PIPE)
    for frame in frames:
        process.stdin.write(frame.tobytes())
    process.stdin.close()
    if process.wait():
        raise RuntimeError("ffmpeg failed")


def graph(actions, initial_state, frame):
    fig, axes = plt.subplots(2, 1, figsize=(8, 2.6), dpi=100, sharex=True,
        gridspec_kw={"height_ratios": [2, 1]})
    times = (np.arange(len(actions)) + 1) / 15
    for j in range(7):
        axes[0].plot(times, actions[:, j] - initial_state[j], linewidth=1.2, label=f"J{j+1}")
    axes[0].set_ylabel("Joint delta (rad)", fontsize=8)
    axes[0].legend(ncol=7, fontsize=6, loc="upper left")
    axes[1].plot(times, actions[:, 7], color="#7c3aed", linewidth=1.8)
    axes[1].set_ylabel("Gripper", fontsize=8)
    axes[1].set_xlabel("Predicted time (s)", fontsize=8)
    for axis in axes:
        axis.axvline(frame / 5, color="#dc2626", linewidth=1.2)
        for boundary in [1.6, 3.2, 4.8]:
            axis.axvline(boundary, color="#94a3b8", linestyle="--", linewidth=.7)
        axis.set_xlim(0, 6.4)
        axis.tick_params(labelsize=7)
        axis.grid(alpha=.15)
    fig.tight_layout(pad=.5)
    buf = io.BytesIO()
    fig.savefig(buf, format="png")
    plt.close(fig)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--source-videos", type=Path, required=True,
        help="Original archived folder: 03/04/05_episode_000012.mp4")
    args = parser.parse_args()
    folder = latest_output(args.run)
    summary = json.loads((folder / "result.json").read_text())
    assert summary["status"] == "completed" and summary["chunks"] == 4
    source = json.loads((folder / "input.json").read_text())
    start_frame = int(source["source"]["source"]["frame"])
    archive = folder / "input_video"
    archive.mkdir(exist_ok=True)
    manifest = []
    for index, view in enumerate(["exterior_1", "exterior_2", "wrist"], 3):
        original = latest_output(args.source_videos) / f"{index:02d}_episode_000012.mp4"
        target = archive / f"{view}_episode_000012.mp4"
        if not target.exists():
            shutil.copy2(original, target)
        manifest.append({"view": view, "path": str(target.relative_to(folder)),
            "sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
            "role": "Original recorded episode; inference used only the selected initial frame"})
    (archive / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    predicted = load_frames(folder / "result_video/predicted_future_native.mp4")
    recorded = load_frames(archive / "wrist_episode_000012.mp4")
    assert len(predicted) == 33 and predicted[0].shape == (352, 640, 3)
    assert start_frame + 96 < len(recorded)
    actions = np.load(folder / "actions.npy", allow_pickle=False)
    assert actions.shape == (96, 8)
    initial_joints = np.asarray(source["initial_state"]["state.joint_position"])[0]
    cameras = [np.asarray(Image.open(folder / "input_image" / ("video." + key + ".png")))
        for key in ["exterior_image_1_left", "exterior_image_2_left", "wrist_image_left"]]
    materials = new_output(folder/'manuscript')
    first_chunk = Image.new("RGB", (1440, 640), BG)
    for j, (view, title) in enumerate(zip(cameras, ["입력: 외부 카메라 1", "입력: 외부 카메라 2", "입력: 손목 카메라"])):
        label(first_chunk, (j*480+16, 16), title, 25)
        fitted(first_chunk, view, (j*480, 60, 480, 235))
    for j, index in enumerate([0, 4, 8]):
        label(first_chunk, (j*480+16, 330), f"첫 묶음의 장면 · +{index/5:.1f}초", 25)
        fitted(first_chunk, predicted[index], (j*480, 374, 480, 264))
    first_chunk.save(materials / "first_chunk_input_prediction.png")
    full, comparisons = [], []
    for i, frame in enumerate(predicted):
        chunk = max(1, min(4, (max(i, 1)-1)//8 + 1))
        panel = Image.new("RGB", (1120, 766), BG)
        label(panel, (18, 12), f"토스터 Frame {start_frame} | 4개 묶음 연속 생성", 28)
        for j, camera in enumerate(cameras):
            label(panel, (18, 65+j*211), ["최초 입력: 외부 1", "최초 입력: 외부 2", "최초 입력: 손목"][j], 21)
            fitted(panel, camera, (18, 96+j*211, 360, 180))
        label(panel, (410, 64), f"생성 미래 +{i/5:.1f}초 | 묶음 {chunk}/4", 25)
        fitted(panel, frame, (410, 104, 690, 380))
        label(panel, (410, 491), "동시에 생성한 행동: 24개 × 4묶음 = 96개", 21)
        fitted(panel, graph(actions, initial_joints, i), (410, 526, 690, 180))
        label(panel, (18, 727), "실제 예측 6.4초 | 새 관측 없이 생성 영상·예측 목표 상태로 연결", 24)
        full.append(panel)
        compare = Image.new("RGB", (1440, 470), BG)
        label(compare, (20, 10), f"토스터 Frame {start_frame} | +{i/5:.1f}초 | 연속 생성 묶음 {chunk}/4", 28)
        for j, title in enumerate(["최초 입력 · 손목 카메라", "DreamZero 연속 생성", "DROID 후속 시연 · 사람 행동"]):
            label(compare, (j*480+15, 65), title, 25)
        # Undo only the model's documented 2x horizontal wrist-canvas stretch.
        wrist = Image.fromarray(frame[:176]).resize((320, 176), RESAMPLING.LANCZOS)
        for j, view in enumerate([cameras[2], wrist, recorded[start_frame+i*3]]):
            fitted(compare, view, (j*480, 110, 480, 270))
        label(compare, (20, 396), "32개 미래 프레임 + 최초 장면 1개 | 예측 6.4초 · 행동 96개", 25)
        label(compare, (20, 437), "후속 시연은 모델 입력에서 제외 · 생성 행동과 시연 행동은 서로 다름", 23)
        comparisons.append(compare)
    outputs = []
    for name, frames in [("future_action", full), ("wrist_comparison", comparisons)]:
        native = materials / f"{name}_native.mp4"
        write_video(native, frames)
        lecture = materials / f"{name}_lecture.mp4"
        playback = ("setpts=2*PTS,fps=30,tpad=stop_mode=clone:stop_duration=2,"
            f"drawtext=fontfile='{FONT}':text='2배 느림 · 끝 2초 정지':fontsize=20:"
            "fontcolor=white:x=w-tw-16:y=16:box=1:boxcolor=0x14243b")
        subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-n", "-i", str(native),
            "-vf", playback, "-an",
            "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(lecture)], check=True)
        outputs.append({"native": str(native.relative_to(folder)), "lecture": str(lecture.relative_to(folder)),
            "playback_slowdown": 2, "last_frame_hold_seconds": 2,
            "predicted_horizon_seconds": 6.4, "new_predicted_frames": 32, "interpolation": False})
    contact = Image.new("RGB", (1280, 5*218), BG)
    for row, index in enumerate([0, 8, 16, 24, 32]):
        label(contact, (12, row*218+4), f"+{index/5:.1f}초 | 생성 미래", 23)
        fitted(contact, predicted[index], (0, row*218+35, 640, 176))
        label(contact, (658, row*218+4), "같은 시점의 DROID 손목 기록", 23)
        fitted(contact, recorded[start_frame+index*3], (640, row*218+35, 640, 176))
    contact.save(materials / "temporal_review.png")
    (materials / "media_manifest.json").write_text(json.dumps(outputs, ensure_ascii=False, indent=2)+"\n")
    print(json.dumps({"run": str(folder), "video_frames": 33, "materials": outputs}, ensure_ascii=False))


if __name__ == "__main__":
    main()
