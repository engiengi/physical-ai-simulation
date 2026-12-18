"""Package a new run from its own results, never from author-specific captions."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
from pathlib import Path

import _bootstrap  # noqa: F401
from embodied_reasoning.common.config import PROJECT_ROOT


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def package_run(root: Path) -> dict:
    root = root.resolve()
    if root == (PROJECT_ROOT / "outputs/experiments").resolve():
        raise ValueError("Use a new outputs/runs directory, not the preserved publication results")
    rows = []
    for result_file in sorted(root.glob("*/result.json")):
        result = json.loads(result_file.read_text())
        run = result["run"]
        directory = result_file.parent
        source = Path(run["input_path"])
        if not source.exists():
            raise FileNotFoundError(f"Package on the GPU server before transferring results: {source}")
        input_dir = directory / ("input_video" if source.suffix.lower() == ".mp4" else "input_original")
        input_dir.mkdir(exist_ok=True)
        target = input_dir / source.name
        if source.is_dir():
            shutil.copytree(source, target, dirs_exist_ok=True)
        else:
            shutil.copy2(source, target)
        rows.append({
            "experiment": directory.name, "model_id": run["model_id"], "task": run["task"],
            "latency_seconds": run.get("latency_seconds"), "peak_memory_mb": run.get("peak_memory_mb"),
            "parse_status": result["parse_status"], "input": str(target.relative_to(root)),
            "result": str(result_file.relative_to(root)),
        })
        (directory / "README.md").write_text(
            f"# {directory.name}\n\n"
            f"- 모델: `{run['model_id']}`\n- 실험: `{run['task']}`\n"
            f"- 입력 원본: [{source.name}]({input_dir.name}/{source.name})\n"
            "- 원문 응답: [raw_output.txt](raw_output.txt)\n"
            "- 설정·수치·파싱 결과: [result.json](result.json)\n"
            f"- 출력 형식 상태: `{result['parse_status']}` (장면 이해의 정확도 판정이 아님)\n"
            + ("- 좌표 오버레이: [overlay.png](overlay.png)\n" if (directory / "overlay.png").exists() else "")
            + ("- 시간 구간: [timeline.png](timeline.png)\n" if (directory / "timeline.png").exists() else ""),
            encoding="utf-8",
        )
    if not rows:
        raise ValueError("No direct experiment results found under the run directory")
    with (root / "results.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (root / "README.md").write_text(
        "# 실행 결과\n\n아래에서 실험을 선택해 해당 실행의 입력·원문 응답·시각화를 확인하세요. 결과표의 출력 형식 검사와 장면 이해의 정확도는 따로 살펴보세요.\n\n"
        + "\n".join(f"- [{row['experiment']}]({row['experiment']}/README.md)" for row in rows)
        + "\n\n[결과표](results.csv) · [형식 검사](validation_report.json)\n\n"
        "C/R 결과는 각각 자연어 추론과 2D 좌표 단서이며, 실행 가능한 로봇 제어 결과가 아닙니다.\n",
        encoding="utf-8",
    )
    manifest = {
        "experiment_count": len(rows), "experiments": rows,
        "files": [
            {"path": str(path.relative_to(root)), "bytes": path.stat().st_size, "sha256": digest(path)}
            for path in sorted(root.rglob("*")) if path.is_file() and path != root / "artifact_manifest.json"
        ],
    }
    (root / "artifact_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    args = parser.parse_args()
    manifest = package_run(args.root)
    print(json.dumps({"experiments": manifest["experiment_count"], "files": len(manifest["files"])}))
