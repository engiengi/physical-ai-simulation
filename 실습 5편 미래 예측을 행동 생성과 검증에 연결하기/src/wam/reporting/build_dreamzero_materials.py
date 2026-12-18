
# Direct-file execution and editable installs share one project root.
from pathlib import Path as _WamPath
import sys as _wam_sys
_wam_root = next(p for p in _WamPath(__file__).resolve().parents if (p / "pyproject.toml").is_file() and (p / "configs").is_dir())
_wam_sys.path.insert(0, str(_wam_root / "src"))
"""Manuscript assets from genuine DreamZero output; retain native camera canvas."""
import argparse
import csv
from pathlib import Path
import cv2
import numpy as np
from PIL import Image
from wam.common.io import read_json, write_json
from wam.common.video_utils import read_frame, labeled, write_video


def build(folder):
    folder = Path(folder)
    result = read_json(folder / "result.json")
    if result.get("synthetic") or result["status"] != "completed" or result["model"] != "dreamzero":
        raise ValueError("Requires a real completed DreamZero experiment")
    videos = result["result_videos"]
    if len(videos) != 1:
        raise ValueError("Expected one native generated video for this independent observation")
    cap = cv2.VideoCapture(str(folder / videos[0]))
    frames, fps = [], cap.get(cv2.CAP_PROP_FPS)
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    finally:
        cap.release()
    if not frames or fps <= 0:
        raise ValueError("Generated video failed decoding")
    output = folder / "manuscript"
    output.mkdir(exist_ok=True)
    camera_names = read_json(folder / "input/camera_order.json")
    cameras = [read_frame(folder / "input" / f"camera_{i:02}.png") for i in range(len(camera_names))]
    top = np.concatenate([labeled(im, f"Input: {name}", (480, 320)) for name, im in zip(camera_names, cameras)], axis=1)
    indices = [0, len(frames)//2, len(frames)-1]
    bottom = np.concatenate([labeled(frames[i], f"Generated canvas: frame {i}, +{i/fps:.1f}s", (480, 320)) for i in indices], axis=1)
    Image.fromarray(np.concatenate([top, bottom], axis=0)).save(output / "input_and_prediction.png")
    input_panel = np.concatenate([labeled(im, f"Input: {name}", (480, 220)) for name, im in zip(camera_names, cameras)], axis=0)
    comparison = [np.concatenate([input_panel, labeled(frame, f"Generated future: +{i/fps:.1f}s", (640, 660))], axis=1) for i, frame in enumerate(frames)]
    write_video(output / "input_vs_prediction.mp4", np.stack(comparison), fps)
    for i in indices:
        Image.fromarray(frames[i]).save(output / f"predicted_frame_{i:02}.png")
    actions = np.load(folder / "actions.npy", allow_pickle=False)
    with (output / "action_chunk.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["step", *[f"joint_{i}" for i in range(7)], "gripper"])
        for i, row in enumerate(actions):
            writer.writerow([i, *row.tolist()])
    source = read_json(folder / "input/source_observation.json").get("source", {})
    # Pinned upstream DreamZeroCotrainTransform._prepare_video: wrist spans
    # the top row; exterior_1/exterior_2 are bottom-left/bottom-right.
    # Preserve the native MP4; only presentation derivatives are cropped.
    if frames[0].shape != (352, 640, 3):
        raise ValueError("Revalidate official camera layout before cropping another resolution")
    video_inputs = {item["view"]: folder / item["saved_path"] for item in result["original_media"]
                    if item["saved_path"].startswith("input_video/")}
    source_timestamp = float(source["timestamp"])
    rows = []
    for name, current in zip(camera_names, cameras):
        predicted, actual = [], []
        for i, frame in enumerate(frames):
            if name == "wrist":
                # Undo the official top-row 2x horizontal stretch for display.
                crop = np.asarray(Image.fromarray(frame[:176]).resize((320, 176)))
            else:
                crop = frame[176:, :320] if name == "exterior_1" else frame[176:, 320:]
            predicted.append(crop)
            actual.append(read_frame(video_inputs[name], timestamp=source_timestamp + i/fps))
        panels = [np.concatenate([labeled(current, f"{name}: current"),
                  labeled(predicted[i], f"Generated +{i/fps:.1f}s"),
                  labeled(actual[i], f"Recorded +{i/fps:.1f}s (different actions)")], axis=1)
                  for i in range(len(frames))]
        write_video(output / f"comparison_{name}.mp4", np.stack(panels), fps)
        rows.append(panels[-1])
    Image.fromarray(np.concatenate(rows, axis=0)).save(output / "same_view_comparison.png")
    summary = {"experiment": folder.name, "instruction": result["instruction"], "source": source,
               "video_frames": len(frames), "video_fps": fps, "video_shape": list(frames[0].shape),
               "action_shape": list(actions.shape), "latency_seconds": result["latency_seconds"],
               "measured_task_success": None}
    write_json(output / "summary.json", summary)
    (output / "원고용_결과정리.md").write_text(f"""# {folder.name} — DreamZero의 미래 영상·행동 동시 생성

- 공식 모델: `GEAR-Dreams/DreamZero-DROID` 14B, Brev H200 141GB × 1.
- 지시문: `{result['instruction']}`
- 실제 입력: 공식 DROID episode {source.get('episode')}, frame {source.get('frame')}, 시각 {source.get('timestamp')}초의 카메라 3개 + 실제 로봇 상태.
- 원본 카메라 영상 3개: `../input_video/`. 실제 모델에는 선택된 현재 프레임만 입력했다.
- 생성 결과: {len(frames)}프레임 MP4({fps:g} FPS) + `{list(actions.shape)}` 행동 청크(관절 위치 7개와 그리퍼 1개).
- 추론 응답 시간: {result['latency_seconds']:.3f}초. 첫 요청은 초기 컴파일·워밍업을 포함할 수 있다.
- 공식 서버가 reset 과정에서 수행하는 최종 영상 디코딩·저장은 위 응답 시간에 포함되지 않는다.

## 원고용 자료

- `input_and_prediction.png`: 위쪽은 실제 입력 카메라 3개, 아래쪽은 생성 캔버스의 처음·중간·마지막. 서로 다른 카메라를 같은 view처럼 잘라 비교하지 않았다.
- `input_vs_prediction.mp4`: 입력 관측과 생성 미래를 나란히 배치한 편집 영상.
- `comparison_exterior_1.mp4`, `comparison_exterior_2.mp4`, `comparison_wrist.mp4`: 같은 카메라·같은 경과 시간의 현재 / 생성 미래 / 기록된 후속 장면 비교. 기록 영상은 생성 행동의 정답이 아니다.
- `same_view_comparison.png`: 세 카메라에서 마지막 예측 시점을 비교한 그림.
- `../result_video/`: 공식 서버가 저장한 생성 영상 원본.
- `../recorded_continuation/`: 데이터셋의 기록된 후속 장면(카메라별).
- `../actions.png`, `action_chunk.csv`: 생성 행동 그래프와 수치.

## 해석 범위

이는 학습 데이터 출처의 관측을 사용한 오프라인 생성 확인이며, zero-shot 일반화나 실물 작업 성공 평가가 아니다.
생성 행동을 실제 로봇에 실행하지 않았다. 기록된 후속 장면은 다른 행동을 실행한 영상이므로 생성 행동의 정답으로 간주하지 않는다.
영상 첫 조건 프레임과 카메라별 공간 배치가 포함되어 있다. 재생 속도는 공식 저장 설정이며 실제 로봇 제어 성능을 뜻하지 않는다.
초기 관측과 진행 중 관측은 별도 reset으로 실행한 독립 실험이며, 모델이 앞 실험의 결과를 실행해서 뒤 관측에 도달한 것이 아니다.
카메라 분리는 고정 upstream의 `_prepare_video` 배치(위쪽 wrist, 아래 왼쪽 exterior_1, 아래 오른쪽 exterior_2)에 따른다. wrist의 가로 2배 늘림은 비교 편집본에서만 되돌렸고 원본 생성 영상은 변경하지 않았다.
""", encoding="utf-8")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", nargs="+", type=Path)
    args = parser.parse_args()
    for folder in args.folders:
        print(build(folder))
