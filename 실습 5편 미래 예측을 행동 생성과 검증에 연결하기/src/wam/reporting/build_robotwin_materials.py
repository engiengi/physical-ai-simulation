
# Direct-file execution and editable installs share one project root.
from pathlib import Path as _WamPath
import sys as _wam_sys
_wam_root = next(p for p in _WamPath(__file__).resolve().parents if (p / "pyproject.toml").is_file() and (p / "configs").is_dir())
_wam_sys.path.insert(0, str(_wam_root / "src"))
"""Archive actual rollout observations separately from predicted and executed futures."""
import argparse
import csv
import html
import shutil
from pathlib import Path

import numpy as np
import cv2
from PIL import Image
from wam.common.io import read_json, write_json, sha256
from wam.common.video_utils import labeled, read_frame, write_video


def build(folder, artifacts):
    folder, artifacts = Path(folder), Path(artifacts)
    rows = read_json(folder / "robotwin_summary.json")
    if not rows or any(r["status"] != "completed" for r in rows):
        raise ValueError("Completed measured rollouts required")
    assets, episodes = [], []
    for row in rows:
        if len(row.get("episodes", [])) != row["trials"]:
            raise ValueError("Missing per-episode seed and measured success records")
        task = folder / row["task"]
        out = task / "manuscript"
        out.mkdir(exist_ok=True)
        video_files = sorted((task / "runtime/eval_result").rglob("episode*.mp4"))
        if len(video_files) != row["trials"]:
            raise ValueError("Missing native executed rollout videos")
        for src in video_files:
            dest = task / "rollout_video" / src.name
            dest.parent.mkdir(exist_ok=True)
            shutil.copy2(src, dest)
            assets.append({"path": str(dest.relative_to(folder)), "sha256": sha256(dest),
                           "role": "native actual executed simulator rollout; not model-generated"})
        for record in row["episodes"]:
            ep = record["episode"]
            steps = sorted((task / "input_frames" / f"ep{ep:04d}").glob("step_*"))
            if not steps:
                raise ValueError("Missing actual model input frames")
            initial = task / "input_images" / f"episode{ep}"
            initial.mkdir(parents=True, exist_ok=True)
            for view in ("head", "left", "right"):
                shutil.copy2(steps[0] / f"{view}.png", initial / f"{view}.png")
            # The original per-step PNGs remain untouched. This MP4 is a playback
            # encoding of the observed stream, not a pre-existing dataset video.
            frames, values = [], []
            for step in steps:
                values.append(read_json(step / "meta.json"))
                frames.append(np.concatenate([labeled(read_frame(step / f"{view}.png"), view, (256, 224))
                                              for view in ("head", "left", "right")], axis=1))
            target = task / "input_video" / f"episode{ep}_observed_three_views.mp4"
            target.parent.mkdir(exist_ok=True)
            write_video(target, np.stack(frames), 10)
            assets.append({"path": str(target.relative_to(folder)), "sha256": sha256(target),
                           "role": "actual model observations, re-encoded for playback at 10 FPS"})
            Image.fromarray(frames[0]).save(out / f"episode{ep}_input.png")
            Image.fromarray(frames[-1]).save(out / f"episode{ep}_last_observed.png")
            with (out / f"episode{ep}_actions.csv").open("w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["observation_index", *[f"action_{i}" for i in range(len(values[0]["action"]))]])
                writer.writerows([i, *v["action"]] for i, v in enumerate(values))
            episodes.append({"task": row["task"], "mode": row["attention_mode"], **record,
                             "observations": len(steps), "observed_stream": str(target.relative_to(folder)),
                             "response_latency_ms_sum": sum(float(v.get("latency_ms") or 0) for v in values),
                             "input_playback_fps": 10,
                             "note": "Playback observation index is not calibrated physical time"})
    predictions = sorted(artifacts.rglob("predicted_future.mp4"))
    if not predictions:
        raise ValueError("No model-generated futures collected from server")
    for i, source in enumerate(predictions):
        dest = folder / "result_video" / f"chunk_{i:04d}_predicted.mp4"
        dest.parent.mkdir(exist_ok=True)
        shutil.copy2(source, dest)
        assets.append({"path": str(dest.relative_to(folder)), "sha256": sha256(dest),
                       "role": "model-generated future", "server_source": str(source)})
        canvas = source.parent / "model_input_canvas_0.png"
        if not canvas.exists():
            raise ValueError("Missing actual engine input canvas")
        cap = cv2.VideoCapture(str(source))
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        if count < 1:
            raise ValueError("Invalid model-generated video")
        tiles = [labeled(read_frame(canvas), "Actual model input canvas", (384, 360)),
                 labeled(read_frame(source, count//2), "Generated middle frame", (384, 360)),
                 labeled(read_frame(source, count-1), "Generated last frame", (384, 360))]
        preview = folder / "manuscript" / f"chunk_{i:04d}_input_and_prediction.png"
        preview.parent.mkdir(exist_ok=True)
        Image.fromarray(np.concatenate(tiles, axis=1)).save(preview)
    write_json(folder / "media_manifest.json", assets)
    engine_records = [read_json(p) for p in artifacts.rglob("export.json")]
    write_json(folder / "manuscript/metrics.json", {
        "generated_chunks": len(predictions),
        "measured_successes": sum(r["successes"] for r in rows),
        "measured_trials": sum(r["trials"] for r in rows),
        "peak_torch_allocated_mb": max((r.get("peak_memory_mb", 0) for r in engine_records), default=None),
        "engine_seeds": sorted({r["seed"] for r in engine_records if "seed" in r}),
        "latency_note": "Response latency includes buffered steps; do not call its mean one-chunk inference latency"})
    write_json(folder / "episode_results.json", episodes)
    with (folder / "episode_results.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(episodes[0]))
        writer.writeheader()
        writer.writerows(episodes)
    body = [f"<h1>OpenWAM: {html.escape(rows[0]['attention_mode'])}</h1>",
            "<p>Input streams, actual simulator rollouts, and model-generated futures are different artifacts.</p>"]
    for row in rows:
        body.append(f"<h2>{html.escape(row['task'])}: {row['successes']}/{row['trials']} successful</h2>")
        body.append(f"<img width='768' src='{html.escape(row['task'])}/manuscript/episode0_input.png'>")
    body.append("<h2>Actual engine input and generated future</h2><img width='1000' src='manuscript/chunk_0000_input_and_prediction.png'>")
    for asset in assets:
        body.append(f"<p>{html.escape(asset['role'])}</p><video controls preload='none' width='640' src='{html.escape(asset['path'], quote=True)}'></video>")
    (folder / "index.html").write_text("<!doctype html><meta charset='utf-8'>" + "\n".join(body))
    (folder / "원고용_결과정리.md").write_text("""# OpenWAM attention 실제 rollout

`episode_results.csv`의 success는 RoboTwin 환경의 실제 판정이며 Simulator predicted progress와 다르다.
5회씩의 소규모 비교이므로 1회가 20%p에 해당한다. 논문의 100회 benchmark 재현으로 표현하지 않는다.
각 task의 `input_frames/`는 원래 모델에 전달된 세 카메라 PNG·state·action이다.
`input_video/`는 이 실제 관측 이미지들을 10 FPS로 인코딩한 재생용 영상이며 원본 데이터셋 영상이 아니다.
`rollout_video/`는 RoboTwin이 직접 기록한 실행 영상, `result_video/`는 서버 모델이 생성한 미래다.
서버의 chunk별 원본 입력 캔버스·행동 배열·미래 영상은 별도 server artifacts에 보관한다.
실행 영상과 예측 영상은 자동으로 시간 정렬된 정답 쌍이 아니다.
Torch/CUDA, compile·cache 설정 차이는 server metadata와 environment 로그에 기록한다.
""", encoding="utf-8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, required=True)
    p.add_argument("--server-artifacts", type=Path, required=True)
    a = p.parse_args()
    build(a.folder, a.server_artifacts)
