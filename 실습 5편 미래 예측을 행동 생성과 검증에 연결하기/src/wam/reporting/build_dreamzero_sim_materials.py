
from pathlib import Path as _RunPath
import sys as _run_sys
_run_sys.path.insert(0, str(next(p for p in _RunPath(__file__).resolve().parents if (p / "course_runs.py").is_file())))
from course_runs import new_output, latest_output


# Direct-file execution and editable installs share one project root.
from pathlib import Path as _WamPath
import sys as _wam_sys
_wam_root = next(p for p in _WamPath(__file__).resolve().parents if (p / "pyproject.toml").is_file() and (p / "configs").is_dir())
_wam_sys.path.insert(0, str(_wam_root / "src"))
"""Build manuscript evidence from an actual recorded D4 rollout (no video retiming).

Task success is deliberately not inferred from episode completion or geometry.
Review the full unmodified rollout and annotate manual_review.json separately.
"""
import argparse
import csv
import hashlib
import html
import json
import os
import sys
from pathlib import Path

ROOT = _wam_root
sys.path.insert(0, str(ROOT))
os.environ.setdefault("MPLCONFIGDIR", "/tmp/wam-matplotlib")
import cv2
import numpy as np
from PIL import Image
from wam.common.io import read_json, write_json
from wam.common.video_utils import labeled, read_frame


def video_info(path):
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise ValueError(f"Video cannot be opened: {path}")
        fps = cap.get(cv2.CAP_PROP_FPS)
        count = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            count += 1
        if not count or fps <= 0:
            raise ValueError(f"Empty or invalid video: {path}")
        return {"decoded_frames": count, "fps": fps, "duration_seconds": count/fps,
                "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    finally:
        cap.release()


def build(folder):
    folder=latest_output(folder)
    folder = folder.resolve()
    result = read_json(folder / "result.json")
    if result.get("synthetic") or result["model"] != "dreamzero_sim":
        raise ValueError("Only actual DreamZero simulation evidence is accepted")
    if result.get("status") != "completed":
        raise ValueError("Incomplete episode: preserve logs; do not build completed-run materials")
    if not (folder / "rollout_video/executed_three_views.mp4").is_file():
        raise ValueError("No recorded rollout video; skip optional material building")
    actions = np.load(folder / "actions.npy", allow_pickle=False)
    traces = [read_json(p) for p in sorted((folder / "state_trace").glob("step_*.json"))][:len(actions)]
    chunks = read_json(folder / "chunks.json")
    if len(traces) != len(actions) or actions.shape != (result["executed_steps"], 8):
        raise ValueError("Executed actions / state count mismatch")
    for i, state in enumerate(traces):
        if state["control_step"] != i or not np.allclose(state["executed_action"], actions[i]):
            raise ValueError("State trace/action mismatch")
        chunk = chunks[state["chunk_index"]]
        predicted = np.load(folder / "input_frames" / chunk["folder"] / "predicted_actions.npy", allow_pickle=False)
        expected = predicted[state["chunk_offset"]].copy()
        expected[-1] = float(expected[-1] > .5)
        if not np.allclose(expected, actions[i], rtol=0, atol=1e-7):
            raise ValueError("Executed action differs from official 8-step prefix")
    material = new_output(folder/'manuscript')
    with (material / "executed_actions.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["control_step", "simulation_seconds", "chunk_index", "chunk_offset"] +
                        [f"command_joint_{i}_rad" for i in range(7)] + ["command_gripper_binary"] +
                        [f"observed_joint_{i}_rad" for i in range(7)] + ["observed_gripper"])
        for i, state in enumerate(traces):
            writer.writerow([i, state["simulation_seconds"], state["chunk_index"], state["chunk_offset"],
                             *actions[i], *np.asarray(state["joint_position"]).flatten(),
                             *np.asarray(state["gripper_position"]).flatten()])
    object_metrics = {}
    names = sorted(traces[0].get("object_positions_world", {}))
    with (material / "object_positions.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["control_step", "simulation_seconds", "object", "world_x_m", "world_y_m", "world_z_m"])
        for state in traces:
            for name in names:
                writer.writerow([state["control_step"], state["simulation_seconds"], name,
                                 *state["object_positions_world"][name]])
    for name in names:
        points = np.array([s["object_positions_world"][name] for s in traces])
        peak = int(np.argmax(points[:, 2]))
        object_metrics[name] = {"initial_world_xyz_m": points[0], "last_observed_world_xyz_m": points[-1],
            "net_displacement_m": float(np.linalg.norm(points[-1]-points[0])),
            "maximum_origin_z_m": float(points[peak, 2]), "maximum_z_control_step": peak,
            "warning": "Rigid-body origin positions are observations, not a task-success predicate"}
    write_json(material / "object_motion_summary.json", object_metrics)
    videos = {}
    for path in sorted(folder.rglob("*.mp4")):
        videos[path.relative_to(folder).as_posix()] = video_info(path)
    for key, info in videos.items():
        if key.startswith(("input_video/", "rollout_video/")):
            if info["decoded_frames"] != len(actions) or not np.isclose(info["fps"], 1/result["control_dt"]):
                raise ValueError("Actual observation stream does not match the executed timeline")
    write_json(material / "media_manifest.json", videos)
    indices = sorted(set(round(v) for v in np.linspace(0, len(actions)-1, 6)))
    strip = []
    for i in indices:
        frame = read_frame(folder / "input_video/observed_right_image.mp4", frame=i)
        Image.fromarray(frame).save(material / f"observed_step_{i:04}.png")
        strip.append(labeled(frame, f"Actual simulator | step {i} | t={i*result['control_dt']:.2f}s", (640, 394)))
    while len(strip) % 3:
        strip.append(np.zeros_like(strip[0]))
    Image.fromarray(np.concatenate([np.concatenate(strip[i:i+3], axis=1) for i in range(0, len(strip), 3)], axis=0)).save(material / "rollout_timeline.png")
    review_indices = sorted(set([*range(0, len(actions), max(1, round(1/result["control_dt"]))), len(actions)-1]))
    review_tiles = [labeled(read_frame(folder / "input_video/observed_right_image.mp4", frame=i),
                           f"Observed t={i*result['control_dt']:.2f}s | step {i}", (384, 240)) for i in review_indices]
    while len(review_tiles) % 5:
        review_tiles.append(np.zeros_like(review_tiles[0]))
    Image.fromarray(np.concatenate([np.concatenate(review_tiles[i:i+5], axis=1)
                                   for i in range(0, len(review_tiles), 5)], axis=0)).save(material / "review_contact_sheet_1s.png")
    views = [labeled(read_frame(folder / "input_images" / f"{name}_image.png"),
                     f"Initial actual observation: {name}", (640, 394)) for name in ("right", "wrist", "left")]
    Image.fromarray(np.concatenate(views, axis=1)).save(material / "initial_three_views.png")
    start_end = [labeled(read_frame(folder / "input_images" / f"{prefix}right_image.png"), title, (960, 580))
                 for prefix, title in (("", "Initial observation | t=0.00s"),
                                       ("last_observed_", f"Last PRE-action observation | t={(len(actions)-1)*result['control_dt']:.2f}s"))]
    Image.fromarray(np.concatenate(start_end, axis=1)).save(material / "initial_vs_last_observed.png")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    times = np.arange(len(actions))*result["control_dt"]
    joints = np.stack([np.asarray(s["joint_position"]).flatten() for s in traces])
    fig, axes = plt.subplots(2, 1, figsize=(12, 7))
    for i in range(7):
        line, = axes[0].plot(times, actions[:, i], label=f"q{i} command")
        axes[0].plot(times, joints[:, i], "--", color=line.get_color(), alpha=.6)
    axes[0].set(title="Executed commands (solid) and observed joints (dashed)", ylabel="radians")
    axes[0].legend(ncol=4, fontsize=8)
    axes[1].step(times, actions[:, 7], where="post", label="Official binarized gripper command")
    axes[1].set(xlabel="Simulation time (s), not wall-clock inference time", ylabel="gripper command")
    axes[1].legend()
    for ax in axes:
        ax.grid(alpha=.25)
    fig.tight_layout()
    fig.savefig(material / "commands_vs_observed_joints.png", dpi=150)
    plt.close(fig)
    manual_path = material / "manual_review.json"
    if not manual_path.exists():
        write_json(manual_path, {"task_outcome": "not_yet_reviewed", "review_type": "manual_visual_review",
            "official_automatic_success": result.get("success"), "evidence": [],
            "note": "Review the complete actual video. Episode completion/timeout is not a task-success label."})
    report = {
        "scene": result["scene"], "instruction": result["instruction"], "status": result["status"],
        "executed_steps": len(actions), "simulation_seconds": len(actions)*result["control_dt"],
        "inference_requests": len(chunks), "action_steps": result.get("action_steps"), "official_prefix_match": True,
        "full_official_episode": result.get("full_official_episode", False),
        "automatic_task_success": result.get("success"), "model_future_videos": [p for p in videos if p.startswith("result_video/")],
        "warning": "Generated video is a prediction, not simulator recording. Its native 5 FPS is not GT alignment. Last frame is pre-terminal to exclude auto-reset."}
    write_json(material / "summary.json", report)
    (material / "README.md").write_text(
        f"# D4 Scene {result['scene']} — {result['instruction']}\n\n"
        f"실제 시뮬레이터 {len(actions)} step / {report['simulation_seconds']:.2f}초, 모델 요청 {len(chunks)}회.\n\n"
        "- `../input_video/`: 시뮬레이터 카메라 원본 크기 관측 스트림(15 FPS). 데이터셋 입력 영상이 아님.\n"
        "- `../rollout_video/executed_three_views.mp4`: 공식 client 3-view 시각화, 보간·감속 없음.\n"
        "- `../result_video/`: 원격 서버가 저장한 생성 미래 원본. 실제 실행 영상과 구분.\n"
        "- `rollout_timeline.png`, `initial_vs_last_observed.png`: 원고용 실제 진행/전후 사진.\n"
        "- `executed_actions.csv`, `commands_vs_observed_joints.png`: 실제 명령과 관측 상태.\n"
        "- `object_positions.csv`, `object_motion_summary.json`: 물체 기준점의 실제 world 위치(m). 성공 판정식이 아님.\n"
        "- `media_manifest.json`: 모든 MP4 실제 디코딩 프레임 수·FPS·SHA-256.\n"
        "- `manual_review.json`: 수동 결과 판정 및 시각적 근거. 공식 자동 성공률은 제공되지 않음.\n\n"
        f"원본 predicted chunk 중 실행 길이(action_steps) {result.get('action_steps', '미기록')}의 앞부분을 실행한 후 재관측했습니다. "
        "마지막 저장 장면은 종료 직전 관측입니다. 종료 후 자동 reset 장면은 제외했습니다. "
        "생성 미래 영상과 실제 관측의 픽셀/시간 정렬을 검증한 지표는 아닙니다.\n", encoding="utf-8")
    cards = ''.join(f'<h2>{html.escape(p)}</h2><video controls width="95%" src="../{html.escape(p)}"></video>' for p in videos)
    (material / "index.html").write_text('<!doctype html><meta charset="utf-8"><title>D4 recorded rollout</title>' +
        f'<h1>Scene {result["scene"]}: {html.escape(result["instruction"])}</h1>' +
        '<p>Actual execution and generated predictions are distinct. No automatic success label.</p>' +
        '<img width="95%" src="rollout_timeline.png"><img width="95%" src="commands_vs_observed_joints.png">' + cards, encoding="utf-8")
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--episode", type=Path, required=True)
    args = p.parse_args()
    print(json.dumps(build(args.episode), indent=2))
