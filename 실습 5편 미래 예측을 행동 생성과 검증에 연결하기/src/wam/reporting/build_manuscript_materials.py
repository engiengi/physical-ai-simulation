
# Direct-file execution and editable installs share one project root.
from pathlib import Path as _WamPath
import sys as _wam_sys
_wam_root = next(p for p in _WamPath(__file__).resolve().parents if (p / "pyproject.toml").is_file() and (p / "configs").is_dir())
_wam_sys.path.insert(0, str(_wam_root / "src"))
"""Package real OpenWAM runs without confusing offline generation with robot success."""
import argparse
import csv
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from wam.common.io import read_json, write_json
from wam.common.video_utils import labeled, read_frame, write_video


def build(folder):
    folder = Path(folder)
    result = read_json(folder / "result.json")
    if result.get("synthetic") or result["status"] != "completed":
        raise ValueError("Manuscript materials require completed, non-synthetic inference")
    if result["model"] != "openwam":
        raise ValueError("This layout currently describes OpenWAM only")
    video = folder / result["result_videos"][0]
    cap = cv2.VideoCapture(str(video))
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
        raise ValueError("Generated video must decode")
    canvases = sorted((folder / "artifacts").rglob("model_input_canvas_*.png"))
    if not canvases:
        raise ValueError("Exact native model input canvas was not captured")
    current = read_frame(canvases[0])
    output = folder / "manuscript"
    output.mkdir(exist_ok=True)
    Image.fromarray(current).save(output / "model_input_canvas.png")
    indices = sorted(set([0, len(frames) // 2, len(frames) - 1]))
    tiles = [labeled(current, "Actual model input canvas", (384, 480))]
    for index in indices:
        Image.fromarray(frames[index]).save(output / f"predicted_frame_{index:02}.png")
        tiles.append(labeled(frames[index], f"Prediction frame {index} | +{index / fps:.1f}s", (384, 480)))
    Image.fromarray(np.concatenate(tiles, axis=1)).save(output / "input_and_prediction.png")
    comparison = [np.concatenate([labeled(current, "Input observation (fixed)", (384, 480)),
                  labeled(frame, f"Generated future | +{i / fps:.1f}s", (384, 480))], axis=1)
                  for i, frame in enumerate(frames)]
    write_video(output / "input_vs_prediction.mp4", np.stack(comparison), fps)
    actions = np.load(folder / "engine_actions.npy", allow_pickle=False)
    with (output / "action_chunk.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["step", "dx", "dy", "dz", "rot6d_0", "rot6d_1", "rot6d_2", "rot6d_3", "rot6d_4", "rot6d_5", "gripper"])
        for i, row in enumerate(actions):
            writer.writerow([i, *row.tolist()])
    obs = read_json(folder / "input/source_observation.json")
    provenance = obs.get("extra", {}).get("provenance", {})
    exports = list((folder / "artifacts").rglob("export.json"))
    export = read_json(exports[0]) if len(exports) == 1 else {}
    metrics = {"experiment": folder.name, "instruction": result["instruction"],
               "provenance": provenance, "video_frames": len(frames), "video_fps": fps,
               "action_shape": list(actions.shape), "latency_seconds": result["latency_seconds"],
               "peak_torch_memory_mb": export.get("peak_memory_mb"), "measured_task_success": None}
    write_json(output / "summary.json", metrics)
    (output / "원고용_결과정리.md").write_text(f"""# {folder.name}: 현재 관측에서 미래 영상과 행동을 함께 생성하기

## 실제 입력과 출력

- 모델: OpenWAM/OpenWAM-Alpha-Sim-LIBERO, 공식 체크포인트를 DGX Spark에서 실행.
- 지시문: `{result['instruction']}`
- 공식 기록 데이터: `{provenance}`
- 입력은 기록 영상 전체가 아니라 선택 시점의 두 카메라 이미지와 실제 10D 로봇 상태다.
- 원본 두 카메라 영상은 `../input_video/`에 바이트 그대로 보관했다. 체크섬과 선택 시점은 `../media_manifest.json`에 있다.
- 생성 영상: {len(frames)}프레임, {fps:g} FPS. 영상 첫 프레임에서 마지막 프레임까지 {(len(frames)-1)/fps:g}초 간격이다.
- 엔진 행동 청크: `{list(actions.shape)}`. WebSocket이 반환한 한 스텝과 전체 생성 청크를 구분해 저장했다.
- 클라이언트 추론 응답 시간: {result['latency_seconds']:.2f}초. 초기 호출은 워밍업을 포함할 수 있으며 실시간 성능 벤치마크가 아니다.
- PyTorch 최대 할당 메모리: `{export.get('peak_memory_mb')}` MiB. 시스템 전체 통합 메모리 사용량과 다르다.

## 원고에 넣을 자료

- `input_and_prediction.png`: 실제 전처리된 입력과 생성 영상의 처음·중간·마지막 프레임.
- `input_vs_prediction.mp4`: 입력 관측을 고정해서 생성 미래와 나란히 표시한 편집 영상.
- `../result_video/`: 모델이 생성한 원본 결과 영상.
- `../input_views.png`: 두 카메라 입력 이미지.
- `../engine_actions.png`, `action_chunk.csv`: 생성 행동 청크의 그래프와 수치.

## 해석 범위

실제 공개 모델이 영상과 행동 수치를 생성했다는 것을 확인하는 오프라인 실험이다.
생성 행동을 시뮬레이터나 실제 로봇에서 실행하지 않았으므로 성공률, 충돌 회피, 작업 완료를 검증한 결과가 아니다.
입력 출처의 기록 영상은 해당 생성 행동을 실행한 정답 영상이 아니다. 시각적 유사성만으로 행동의 정확성을 판단하지 않는다.
LIBERO 체크포인트와 LIBERO 예시를 사용하므로 미학습 데이터 일반화 평가로 표현하지 않는다.
입력 캔버스의 비어 있는 카메라 영역과 영상 첫 조건 프레임은 모델의 입출력 형식을 반영한다.
공식 환경과 달리 Spark에서는 Python 3.13 / Torch 2.10 CUDA 13 환경, SDPA, compile·DiT cache 비활성 설정을 사용했다.
""", encoding="utf-8")
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", nargs="+", type=Path)
    args = parser.parse_args()
    for folder in args.folders:
        print(build(folder))
