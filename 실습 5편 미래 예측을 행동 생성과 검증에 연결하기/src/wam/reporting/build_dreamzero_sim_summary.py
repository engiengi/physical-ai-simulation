
# Direct-file execution and editable installs share one project root.
from pathlib import Path as _WamPath
import sys as _wam_sys
_wam_root = next(p for p in _WamPath(__file__).resolve().parents if (p / "pyproject.toml").is_file() and (p / "configs").is_dir())
_wam_sys.path.insert(0, str(_wam_root / "src"))
"""Aggregate D4 manuscript evidence without converting manual labels to benchmark scores."""
import argparse
import csv
import html
import sys
from pathlib import Path

ROOT = _wam_root
sys.path.insert(0, str(ROOT))
from wam.common.io import read_json, write_json


def build(root):
    rows = []
    for path in sorted(root.glob("scene_*/episode_*/result.json")):
        result = read_json(path)
        if result["status"] != "completed" or not result.get("full_official_episode"):
            raise ValueError("Only complete official episodes belong in the D4 result summary")
        folder = path.parent
        material = folder / "manuscript"
        summary = read_json(material / "summary.json")
        review = read_json(material / "manual_review.json")
        media = read_json(material / "media_manifest.json")
        futures = [info for name, info in media.items() if name.startswith("result_video/")]
        if len(futures) != 1 or not summary["official_prefix_match"]:
            raise ValueError("Collect the native reset video and verify the actual prefix before summarizing")
        rows.append({"scene": result["scene"], "episode": folder.name, "instruction": result["instruction"],
            "status": result["status"], "seed": result["seed"], "executed_steps": result["executed_steps"],
            "inference_requests": result["inference_requests"], "actual_video_seconds": summary["simulation_seconds"],
            "actual_video_frames": media["input_video/observed_right_image.mp4"]["decoded_frames"],
            "mean_request_latency_seconds": result["latency_seconds"], "rollout_wall_seconds": result["rollout_wall_seconds"],
            "official_prefix_match": summary["official_prefix_match"], "official_automatic_success": result["success"],
            "manual_task_outcome": review["task_outcome"], "native_prediction_videos": len(futures),
            "native_prediction_display_seconds": sum(v["duration_seconds"] for v in futures),
            "folder": folder.relative_to(root).as_posix()})
    if not rows:
        raise ValueError("No reviewed recorded episodes")
    with (root / "results.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    write_json(root / "summary.json", {"episodes": rows, "automatic_benchmark_success_rate": None,
        "note": "One seed per scene is a qualitative reproduction, not the paper's full benchmark. Manual task labels are not official success signals."})
    table = "| Scene | 작업 | 실제 실행 | 추론 요청 | 평균 요청 지연 | 수동 판정 |\n|---|---|---|---|---|---|\n"
    for r in rows:
        table += f"| {r['scene']} | {r['instruction']} | {r['executed_steps']} step / {r['actual_video_seconds']:.1f}s | {r['inference_requests']} | {r['mean_request_latency_seconds']:.2f}s | {r['manual_task_outcome']} |\n"
    text = "# D4 — DreamZero 공식 DROID 시뮬레이션 연속 실행 결과\n\n"
    text += "DreamZero 공식 정책과 sim-evals 환경에 기록용 wrapper를 붙여, 생성 action의 앞 8 step을 실제 실행한 뒤 새 관측으로 다시 추론했습니다. "
    text += "Isaac Sim과 DreamZero는 별도의 Python 환경에서 실행하며, 이번 실행의 실제 GPU·driver·패키지·모델 revision은 runtime 기록을 확인합니다.\n\n"
    text += table + "\n`success_manual` / `failure_manual` / `incomplete_manual`은 이 실행의 관측·상태를 검토한 수동 판정입니다. "
    text += "공식 환경에는 자동 task-success가 없어 `official_automatic_success`는 null입니다. timeout을 성공이나 실패로 바꾸지 않았습니다. "
    text += "scene당 seed 0 한 번의 사례이며 논문 성공률 재현이나 실물 로봇 검증이 아닙니다.\n\n"
    text += "## 원고에 사용할 자료\n\n"
    for r in rows:
        base = r["folder"]
        text += f"### Scene {r['scene']} — {r['instruction']}\n\n"
        text += f"- [실제 30초 실행 영상]({base}/input_video/observed_right_image.mp4), [3-view 실행]({base}/rollout_video/executed_three_views.mp4)\n"
        text += f"- [초기 입력 3개]({base}/manuscript/initial_three_views.png), [전후 이미지]({base}/manuscript/initial_vs_last_observed.png)\n"
        text += f"- [진행 타임라인]({base}/manuscript/rollout_timeline.png), [1초 간격 검토]({base}/manuscript/review_contact_sheet_1s.png)\n"
        text += f"- [실제 action CSV]({base}/manuscript/executed_actions.csv), [명령/관측 그래프]({base}/manuscript/commands_vs_observed_joints.png)\n"
        text += f"- [물체 위치]({base}/manuscript/object_positions.csv), [수동 판정 근거]({base}/manuscript/manual_review.json)\n"
        text += f"- [모델 생성 미래 원본]({base}/result_video/), [원본 checksum/출처]({base}/native_prediction_provenance.json), [통합 보기]({base}/manuscript/index.html)\n\n"
    text += "## 해석할 때 주의할 점\n\n"
    text += "- 실제 영상은 450프레임 / 15 FPS / 30초입니다. 보간·반복·감속 없이 저장했습니다. `input_video`는 실시간 simulator 관측 스트림이며 미리 녹화된 데이터셋 원본이 아닙니다.\n"
    text += "- 모델은 매 8 step마다 선택된 3-camera 관측을 받습니다. 정확한 모델 요청은 `input_frames/chunk_NNN/`에 따로 있습니다.\n"
    text += "- 생성 MP4는 공식 서버가 예측 latent들을 이어 저장한 5 FPS 원본입니다. 57회 요청에는 context restart의 conditioning frame도 포함되어 513프레임 / 102.6초로 저장됩니다. **로봇이 102.6초 동작했다거나 그만큼의 미래를 한 번에 예측했다는 뜻이 아닙니다.** 실제 30초 영상과 픽셀·시간 정렬된 GT 비교가 아닙니다.\n"
    text += "- 마지막 관측은 step 449, 29.93초이며 종료 후 자동 reset 장면을 제외했습니다.\n"
    text += "- 16-step pilot와 설치·shader 검사는 본 평가와 별도 폴더에 보존하며 이 표의 분모에 넣지 않습니다.\n"
    text += "- 실행 명령은 실습5편_실행매뉴얼.pdf 3.2절을 참고합니다. 환경·공식 commit·모델 revision은 해당 실행의 runtime 기록으로 확인합니다.\n"
    (root / "README.md").write_text(text, encoding="utf-8")
    body = '<!doctype html><meta charset="utf-8"><title>DreamZero closed-loop results</title><style>body{font-family:sans-serif;max-width:1400px;margin:30px auto}video,img{max-width:100%}section{border-top:1px solid #bbb;padding:20px 0}</style>'
    body += '<h1>DreamZero — Actual closed-loop execution</h1><p>Official policy / simulator, one episode per scene. Manual review, not official benchmark success.</p>'
    for r in rows:
        base = r["folder"]
        body += f'<section><h2>Scene {r["scene"]} — {html.escape(r["instruction"])}</h2>'
        body += f'<p>{r["executed_steps"]} steps / {r["actual_video_seconds"]:.1f}s / {r["inference_requests"]} requests / manual: {html.escape(r["manual_task_outcome"])}</p>'
        body += f'<h3>Actual simulator observation (15 FPS, no retiming)</h3><video controls preload="metadata" width="100%" src="{base}/input_video/observed_right_image.mp4"></video>'
        body += f'<img src="{base}/manuscript/rollout_timeline.png"><p><a href="{base}/manuscript/index.html">All cameras / generated prediction / action plot</a> — <a href="{base}/manuscript/manual_review.json">Manual evidence</a></p></section>'
    (root / "index.html").write_text(body, encoding="utf-8")
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, required=True)
    args = p.parse_args()
    for r in build(args.results.resolve()):
        print(r["scene"], r["manual_task_outcome"], r["actual_video_seconds"])
