#!/usr/bin/env python3
"""Match per-episode evaluation videos with success labels and build review sheets."""

from __future__ import annotations

import argparse
import csv
import json
import re
import subprocess
from pathlib import Path


EPISODE_PATTERN = re.compile(r"(?:episode-|episode_)(\d+)")


def episode_number(path: Path) -> int:
    match = EPISODE_PATTERN.search(path.stem)
    if match is None:
        raise ValueError(f"Cannot extract episode number from {path.name}")
    return int(match.group(1))


def probe_video(path: Path) -> dict[str, object]:
    command = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=width,height,avg_frame_rate,nb_frames:format=duration",
        "-of",
        "json",
        str(path),
    ]
    result = subprocess.run(command, check=True, capture_output=True, text=True)
    payload = json.loads(result.stdout)
    stream = payload["streams"][0]
    return {
        "width": int(stream["width"]),
        "height": int(stream["height"]),
        "fps": stream.get("avg_frame_rate", ""),
        "frames": int(stream.get("nb_frames") or 0),
        "duration_seconds": round(float(payload["format"]["duration"]), 3),
    }


def make_contact_sheet(video: Path, output: Path, duration: float) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    sample_rate = 6.0 / max(duration, 0.001)
    filter_graph = (
        f"fps={sample_rate:.10f},"
        "scale=426:240:force_original_aspect_ratio=decrease,"
        "pad=426:240:(ow-iw)/2:(oh-ih)/2:black,"
        "drawtext=text='%{pts\\:hms}':x=10:y=10:fontsize=20:"
        "fontcolor=white:box=1:boxcolor=black@0.6,"
        "tile=3x2"
    )
    subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-i",
            str(video),
            "-vf",
            filter_graph,
            "-frames:v",
            "1",
            str(output),
        ],
        check=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("video_dir", type=Path)
    parser.add_argument("episodes_csv", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--contact-sheets", action="store_true")
    args = parser.parse_args()

    with args.episodes_csv.open(newline="", encoding="utf-8") as source:
        episode_rows = {int(row["episode_index"]): row for row in csv.DictReader(source)}

    videos = sorted(args.video_dir.glob("*.mp4"), key=episode_number)
    if not videos:
        raise SystemExit(f"No per-episode MP4 files found in {args.video_dir}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, object]] = []
    seen: set[int] = set()
    for video in videos:
        index = episode_number(video)
        if index in seen:
            raise SystemExit(f"Duplicate video for episode {index}")
        seen.add(index)
        if index not in episode_rows:
            raise SystemExit(f"Video episode {index} has no row in {args.episodes_csv}")
        metadata = probe_video(video)
        result = episode_rows[index]
        rows.append(
            {
                "episode_index": index,
                "demo_name": result["demo_name"],
                "success": result["success"],
                # Keep the manifest portable between Brev, DGX Spark, and a
                # local checkout. The file lives directly in video_dir.
                "video": video.name,
                **metadata,
            }
        )
        if args.contact_sheets:
            make_contact_sheet(
                video,
                args.output_dir / "contact_sheets" / f"episode_{index:03d}.jpg",
                float(metadata["duration_seconds"]),
            )

    expected = set(episode_rows)
    if seen != expected:
        missing = ", ".join(str(index) for index in sorted(expected - seen))
        raise SystemExit(f"Missing videos for episode(s): {missing}")

    manifest = args.output_dir / "video_manifest.csv"
    with manifest.open("w", newline="", encoding="utf-8") as destination:
        writer = csv.DictWriter(destination, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"Matched {len(rows)} videos to {len(episode_rows)} episode labels: {manifest}")


if __name__ == "__main__":
    main()
