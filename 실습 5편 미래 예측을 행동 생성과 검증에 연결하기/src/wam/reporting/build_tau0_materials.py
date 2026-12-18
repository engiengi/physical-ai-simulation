
# Direct-file execution and editable installs share one project root.
from pathlib import Path as _WamPath
import sys as _wam_sys
_wam_root = next(p for p in _WamPath(__file__).resolve().parents if (p / "pyproject.toml").is_file() and (p / "configs").is_dir())
_wam_sys.path.insert(0, str(_wam_root / "src"))
"""Package measured Tau inference: source views, future video, actions and progress."""
import argparse
import csv
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from wam.common.io import read_json, write_json
from wam.common.video_utils import labeled, read_frame, write_video


def build(folder):
    folder = Path(folder)
    result = read_json(folder / "result.json")
    if result.get("synthetic") or result["status"] != "completed":
        raise ValueError("Only completed real model inference can be packaged")
    if result["model"] not in ("tau0_vam", "tau0_simulator"):
        raise ValueError("Expected Tau VAM or Simulator")
    output = folder / "manuscript"
    output.mkdir(exist_ok=True)
    order = read_json(folder / "input/camera_order.json")
    current = np.concatenate([labeled(read_frame(folder / "input" / f"camera_{i:02}.png"),
                                     name, (256, 224)) for i, name in enumerate(order)], axis=1)
    Image.fromarray(current).save(output / "input_views.png")
    videos = []
    for i, path in enumerate(result.get("result_videos", [])):
        cap = cv2.VideoCapture(str(folder / path))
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
            raise ValueError(f"Invalid generated video: {path}")
        indices = sorted(set((0, len(frames)//2, len(frames)-1)))
        tiles = [labeled(current, "Actual input views", (768, 256))]
        for index in indices:
            Image.fromarray(frames[index]).save(output / f"future_{i:02}_frame_{index:03}.png")
            tiles.append(labeled(frames[index], f"Generated frame {index}", (768, 256)))
        Image.fromarray(np.concatenate(tiles, axis=0)).save(output / f"input_and_prediction_{i:02}.png")
        comparison = [np.concatenate([labeled(current, "Input observation (fixed)", (768, 256)),
                                     labeled(frame, f"Model-generated future | frame {j}", (768, 256))], axis=0)
                      for j, frame in enumerate(frames)]
        write_video(output / f"input_vs_prediction_{i:02}.mp4", np.stack(comparison), fps)
        videos.append({"path": path, "frames": len(frames), "container_fps": fps,
                       "note": "Encoding FPS is not proof of physical rollout time alignment"})
    if not videos:
        raise ValueError("No generated video collected; final frames alone are insufficient")
    actions = np.load(folder / "actions.npy", allow_pickle=False)
    names = [f"{arm}_{name}" for arm in ("left", "right")
             for name in ("x", "y", "z", "qx", "qy", "qz", "qw", "gripper")]
    if actions.ndim != 2 or actions.shape[1] != len(names):
        raise ValueError("Expected absolute 16D action layout")
    with (output / "actions.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["step", *names])
        writer.writerows([i, *row] for i, row in enumerate(actions))
    progress = None
    if (folder / "progress.npy").exists():
        progress = np.load(folder / "progress.npy", allow_pickle=False).reshape(-1)
        with (output / "progress.csv").open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["prediction_index", "predicted_progress"])
            writer.writerows(enumerate(progress.tolist()))
        fig, ax = plt.subplots(figsize=(8, 3))
        ax.plot(progress, marker="o")
        ax.set(xlabel="Prediction index", ylabel="Predicted progress",
               title="Simulator estimate — not measured task success")
        fig.tight_layout()
        fig.savefig(output / "progress.png", dpi=160)
        plt.close(fig)
    observation = read_json(folder / "input/source_observation.json")
    provenance = observation.get("extra", {}).get("provenance", {})
    records = [read_json(p) for p in (folder / "artifacts").rglob("inference_*.json")]
    metrics = {"experiment": folder.name, "model": result["model"],
               "instruction": result["instruction"], "source": provenance,
               "action_shape": list(actions.shape), "videos": videos,
               "latency_seconds": result["latency_seconds"],
               "progress_score": result.get("progress_score"), "server_records": records,
               "measured_success": None}
    write_json(output / "summary.json", metrics)
    (output / "원고용_결과정리.md").write_text(f"""# {folder.name}: {result['model']} 실제 추론

- 지시문: `{result['instruction']}`
- 입력: 동일 시점의 head/left wrist/right wrist 이미지와 관측 상태. 원본 영상은 `../input_video/`, 실제 입력 이미지는 `../input_images/`.
- 출처·변환 조건: `{provenance}`
- 출력: absolute 양팔 행동 `{list(actions.shape)}`, 생성 영상 {len(videos)}개.
- 클라이언트 응답 시간: {result['latency_seconds']:.3f}초.
- 마지막 predicted progress: `{result.get('progress_score')}`. VAM에는 이 값이 없고 Simulator에서만 제공한다.

## 삽입 자료

- `input_views.png`: 실제 입력 카메라 이미지.
- `input_and_prediction_*.png`: 입력과 생성 영상 처음·중간·마지막 프레임.
- `input_vs_prediction_*.mp4`: 입력과 생성 결과 비교 편집 영상.
- `../result_video/`: 모델이 생성한 원본 결과 영상.
- `actions.csv`: 좌표·쿼터니언·그리퍼 수치. Simulator 입력은 서버 전송 전에 relative20으로 변환된다.
- Simulator에 한해 `progress.csv`, `progress.png`: 예측 progress 변화.

## 해석 범위

실제 가중치로 실행한 오프라인 추론이며 실제 로봇 성공률이나 공식 TTC 결과가 아니다.
원본 기록 영상은 생성 행동을 실행한 정답 영상이 아니다. 행동 perturbation의 결과는 모델 내부 예측의 민감도를 보여준다.
입력 출처의 좌표계·그리퍼 변환 가정은 summary.json의 source에 보존했다. 검증되지 않은 변환을 공식 호환성이나 로봇 실행 안전성으로 주장하지 않는다.
영상 컨테이너 FPS를 실제 행동 시간 정렬의 근거로 사용하지 않는다.
""", encoding="utf-8")
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", nargs="+", type=Path)
    for folder in parser.parse_args().folders:
        print(build(folder))
