"""Align a fixed 96-action execution with its 32 generated future frames."""

from pathlib import Path as _RunPath
import sys as _run_sys
_run_sys.path.insert(0, str(next(p for p in _RunPath(__file__).resolve().parents if (p / "course_runs.py").is_file())))
from course_runs import new_output, latest_output

from pathlib import Path
import argparse
import csv
import hashlib
import json
import subprocess
import sys
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "pyproject.toml").is_file())
sys.path.insert(0, str(ROOT / "src"))
from wam.reporting.build_dreamzero_autoregressive_materials import load_frames, label, write_video, RESAMPLING


def fitted(canvas, image, box):
    """Fill the allotted presentation area, preserving camera aspect ratio."""
    image = Image.fromarray(image) if isinstance(image, np.ndarray) else image.copy()
    x, y, width, height = box
    scale = min(width / image.width, height / image.height)
    image = image.resize((round(image.width * scale), round(image.height * scale)), RESAMPLING.LANCZOS)
    canvas.paste(image, (x + (width-image.width)//2, y + (height-image.height)//2))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    a = p.parse_args()
    run = latest_output(a.run)
    actual = latest_output(run/'cube')
    prediction = latest_output(run/'predictions/cube_AR4')
    record = json.loads((actual / "result.json").read_text())
    predicted_record = json.loads((prediction / "result.json").read_text())
    assert record["status"] == predicted_record["status"] == "completed"
    model_input = json.loads((prediction / "input.json").read_text())
    for view, key in [("exterior_1", "video.exterior_image_1_left"),
                      ("exterior_2", "video.exterior_image_2_left"),
                      ("wrist", "video.wrist_image_left")]:
        assert record["input_hashes"][view] == model_input["initial_images_sha256"][key]
    np.testing.assert_allclose(np.asarray(model_input["initial_state"]["state.joint_position"]).reshape(-1),
                               record["initial_state"][7:], rtol=0, atol=1e-7)
    np.testing.assert_allclose(np.asarray(model_input["initial_state"]["state.gripper_position"]).reshape(-1),
                               record["initial_state"][6:7], rtol=0, atol=1e-7)
    actions = np.load(prediction / "actions.npy")
    executed = np.load(actual / "executed_actions.npy")
    np.testing.assert_array_equal(actions[:, :7], executed[:, :7])
    np.testing.assert_array_equal((actions[:, -1] > .5), executed[:, -1])
    frames = load_frames(prediction / "result_video/predicted_future_native.mp4")
    assert len(frames) == 33 and frames[0].shape == (352, 640, 3)
    trace = json.loads((actual / "state_trace.json").read_text())
    assert len(trace) == 97
    out = new_output(run/'manuscript')
    comparisons = []
    rows = []
    for i, frame in enumerate(frames):
        t = i / 5
        canvas = Image.new("RGB", (1280, 850), "#14243b")
        label(canvas, (20, 10), f"동일 행동 검증 | 큐브 → 그릇 | 경과 +{t:.1f}초", 30)
        label(canvas, (20, 55), "왼쪽: DreamZero 예측   /   오른쪽: 같은 96개 행동의 실제 실행", 25)
        pred_ext = frame[176:352, :320]
        pred_wrist = Image.fromarray(frame[:176]).resize((320, 176), RESAMPLING.LANCZOS)
        for row, (view, pred) in enumerate([("right_image", pred_ext), ("wrist_image", pred_wrist)]):
            y = 105 + row * 340
            label(canvas, (20, y), "외부 카메라" if row == 0 else "손목 카메라", 24)
            real = Image.open(actual / "aligned_frames" / view / f"frame_{i:03}.png")
            # The model's external canvas uses 176 rows; preserve view geometry.
            real = real.resize((320, 180), RESAMPLING.BILINEAR).crop((0, 2, 320, 178))
            fitted(canvas, pred, (20, y+38, 610, 290))
            fitted(canvas, real, (650, y+38, 610, 290))
        label(canvas, (20, 790), "같은 초기 상태 · 24개 × 4묶음 · 15Hz · 중간 재관측·재계획 없음", 24)
        label(canvas, (20, 823), "0.2초마다 같은 시각 비교 · 그리퍼는 공식 실행 규칙으로 이진화", 20)
        comparisons.append(canvas)
        if i:
            q = np.asarray(trace[i*3]["joint_position"]).reshape(7)
            target = actions[i*3-1, :7]
            rows.append({"seconds": t, "executed_actions": i*3,
                "joint_target_tracking_rmse_rad": float(np.sqrt(np.mean((q-target)**2))),
                "gripper_target": float(executed[i*3-1, -1]),
                "gripper_measured": float(np.asarray(trace[i*3]["gripper_position"]).reshape(-1)[0])})
    native = out / "same_action_comparison_native.mp4"
    write_video(native, comparisons)
    font = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
    subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-n", "-i", str(native),
        "-vf", "setpts=2*PTS,fps=30,tpad=stop_mode=clone:stop_duration=3,"+
        f"drawtext=fontfile='{font}':text='2배 느림 · 끝 3초 정지':fontsize=20:fontcolor=white:x=w-tw-18:y=58:box=1:boxcolor=0x14243b",
        "-an", "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        str(out / "same_action_comparison_lecture.mp4")], check=True)
    sheet = Image.new("RGB", (1280, 5*425), "white")
    for r, i in enumerate([0, 8, 16, 24, 32]):
        sheet.paste(comparisons[i].resize((640,425)), ((r%2)*640,(r//2)*425))
    sheet.crop((0,0,1280,1275)).save(out / "comparison_keyframes.png")
    comparisons[-1].save(out / "final_comparison.png")
    with (out / "joint_tracking.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    verification = {"three_initial_camera_hashes_match": True, "initial_robot_state_match": True,
        "same_joint_commands_verified": True, "gripper_official_threshold_verified": True,
        "initial_state_preserved_without_reset": record["initial_state_preserved_without_reset"],
        "simulator_steps_during_prediction": record["simulator_steps_during_prediction"],
        "generated_future_frames": 32, "prediction_file_frames": 33, "executed_actions": 96,
        "execution_video_frames": 97, "horizon_seconds": 6.4, "aligned_samples": 33,
        "predicted_actions_sha256": hashlib.sha256(actions.tobytes()).hexdigest(),
        "replan_count": 0, "task_success_evaluated": False,
        "tracking_metric": "Measured joints versus commanded targets, not visual prediction error",
        "lecture_slowdown": 2, "lecture_final_hold_seconds": 3, "interpolated": False}
    (out / "validation.json").write_text(json.dumps(verification, indent=2)+"\n")
    print(json.dumps(verification))


if __name__ == "__main__":
    main()
