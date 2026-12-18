
# Direct-file execution and editable installs share one project root.
from pathlib import Path as _WamPath
import sys as _wam_sys
_wam_root = next(p for p in _WamPath(__file__).resolve().parents if (p / "pyproject.toml").is_file() and (p / "configs").is_dir())
_wam_sys.path.insert(0, str(_wam_root / "src"))
"""Make a small measured success table and actual-rollout contact sheets."""
import argparse
import csv
from pathlib import Path
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from wam.common.io import read_json, write_json, sha256
from wam.common.video_utils import labeled, read_frame
from wam.common.attention_results import summarize_attention
from wam.evaluation.compare_openwam import ATTENTION_MODES


def build(root, output):
    root, output = Path(root), Path(output)
    paired_inputs = []
    # A common task/seed is insufficient: upstream samples paraphrases using
    # unseeded Python random. Verify actual language and initial proprioception.
    base_rows = read_json(root / "action_sees_video/robotwin_summary.json")
    for row in base_rows:
        for ep in row["episodes"]:
            metas = {}
            camera_hashes = {}
            for mode in ATTENTION_MODES:
                paths = sorted((root / mode / row["task"] / "input_frames" / f"ep{ep['episode']:04d}").glob("step_*/meta.json"))
                if not paths:
                    raise ValueError("Missing actual initial model input")
                metas[mode] = read_json(paths[0])
                camera_hashes[mode] = {v: sha256(paths[0].parent / f"{v}.png") for v in ("head", "left", "right")}
            base = metas["action_sees_video"]
            if any(m["prompt"] != base["prompt"] for m in metas.values()):
                raise ValueError("Actual prompts differ across modes; not a controlled attention comparison")
            deltas = {mode: float(np.max(np.abs(np.array(m["state"])-base["state"]))) for mode, m in metas.items()}
            if any(delta > 1e-5 for delta in deltas.values()):
                raise ValueError("Initial states differ beyond 1e-5")
            paired_inputs.append({"task": row["task"], "episode": ep["episode"], "seed": ep["seed"],
                                  "prompt": base["prompt"], "initial_state_max_abs_delta": deltas,
                                  "initial_camera_hashes": camera_hashes,
                                  "all_initial_camera_hashes_match": all(h == camera_hashes["action_sees_video"] for h in camera_hashes.values())})
    table = summarize_attention(root, output, ATTENTION_MODES)
    write_json(output / "paired_input_audit.json", paired_inputs)
    tasks = [k for k in table[0] if k not in ("attention_mode", "Avg")]
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.bar([r["attention_mode"] for r in table], [r["Avg"] for r in table])
    ax.set(ylim=(0, 1.15), ylabel="Measured RoboTwin success rate",
           title="Small-sample evaluation; five trials per task/mode")
    for i, row in enumerate(table):
        ax.text(i, row["Avg"]+.025, f"{row['Avg']:.0%}", ha="center")
    fig.tight_layout()
    fig.savefig(output / "measured_success.png", dpi=180)
    plt.close(fig)
    evidence = []
    for task in tasks:
        for ep in range(5):
            tiles = []
            for mode in ATTENTION_MODES:
                folder = root / mode
                rows = read_json(folder / "episode_results.json")
                record = next(r for r in rows if r["task"] == task and r["episode"] == ep)
                video = folder / task / "rollout_video" / f"episode{ep}.mp4"
                cap = cv2.VideoCapture(str(video))
                count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                cap.release()
                if count < 1:
                    raise ValueError(f"Missing executed video: {video}")
                state = "SUCCESS" if record["success"] else "FAILURE"
                frames = [labeled(read_frame(video, frame), f"{mode} | {state} | frame {frame}", (480, 340))
                          for frame in (0, count//2, count-1)]
                tiles.append(np.concatenate(frames, axis=1))
                evidence.append({"task": task, "episode": ep, "seed": record["seed"],
                                 "mode": mode, "success": record["success"],
                                 "video": str(video), "frames": count})
            Image.fromarray(np.concatenate(tiles, axis=0)).save(output / f"{task}_episode{ep}_executed.png")
    write_json(output / "evidence.json", evidence)
    for task in tasks:
        selected = [e for e in evidence if e["task"] == task]
        seeds = sorted({e["seed"] for e in selected})
        matrix = np.array([[int(next(e["success"] for e in selected if e["mode"] == mode and e["seed"] == seed))
                            for seed in seeds] for mode in ATTENTION_MODES])
        with (output / f"{task}_episode_success.csv").open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["attention_mode", *[f"seed_{s}" for s in seeds]])
            writer.writerows([mode, *values] for mode, values in zip(ATTENTION_MODES, matrix))
        fig, ax = plt.subplots(figsize=(9, 4))
        ax.imshow(matrix, cmap="Blues", vmin=0, vmax=1, aspect="auto")
        ax.set(xticks=range(len(seeds)), xticklabels=seeds,
               yticks=range(len(ATTENTION_MODES)), yticklabels=ATTENTION_MODES,
               xlabel="Matched scene seed", title=f"{task}: actual success/failure per scene")
        for y in range(len(ATTENTION_MODES)):
            for x in range(len(seeds)):
                ax.text(x, y, "OK" if matrix[y, x] else "FAIL", ha="center", va="center",
                        color="white" if matrix[y, x] else "black")
        fig.tight_layout()
        fig.savefig(output / f"{task}_episode_success.png", dpi=180)
        plt.close(fig)
    lines = ["# OpenWAM attention: 실제 RoboTwin 실행 비교", "",
             "동일 작업/환경/episode seed/추론 설정으로 각 5회 실행했다. 성공 판정은 RoboTwin 원문 로그에서 추출했다.",
             "", "| Mode | " + " | ".join(tasks) + " |", "|---|" + "---|"*len(tasks)]
    for row in table:
        lines.append("| " + row["attention_mode"] + " | " + " | ".join(f"{row[t]*5:.0f}/5 ({row[t]:.0%})" for t in tasks) + " |")
    lines += ["", "각 PNG는 같은 episode에서 모델별 실제 실행 영상의 시작/중간/마지막 프레임이다. 서로 다른 실행 길이를 정규화한 영상 시간 정렬이 아니다.",
              "입력은 각 mode/task/input_video, 실제 실행은 rollout_video, 모델 생성은 mode/result_video에 분리했다.",
              "5회 표본에서 1회는 20%p다. checkpoint 간 학습/가중치 차이까지 포함되므로 attention mask만의 인과효과를 입증한 결과는 아니다.",
              "고정된 소스·checkpoint와 별도 simulator 환경을 사용한 소규모 강의 실험이며 공식 100회 benchmark 재현이 아니다. GPU·패키지·shader·denoiser는 이번 실행의 runtime과 task별 plan.json을 확인한다."]
    lines += ["", "표는 완료된 본 실험만 집계한다. 별도 pilot이나 설치 진단은 분모에 포함하지 않는다. paired_input_audit.json에서 실제 지시문·초기 state·카메라 hash의 일치 여부를 확인한다."]
    (output / "원고용_결과정리.md").write_text("\n".join(lines)+"\n", encoding="utf-8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    build(args.root, args.output)
