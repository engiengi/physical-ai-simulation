from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from embodied_reasoning.common.coordinates import normalized_to_pixels


def _draw_point(image, point: list[float], color: tuple[int, int, int], label: str) -> tuple[int, int]:
    height, width = image.shape[:2]
    pixel = normalized_to_pixels(point[0], point[1], width, height)
    cv2.circle(image, pixel, 7, color, -1, cv2.LINE_AA)
    cv2.putText(image, label, (pixel[0] + 8, pixel[1] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
    return pixel


def render_overlay(image_path: str | Path, parsed: dict[str, Any], output_path: str | Path) -> Path:
    image = cv2.imread(str(image_path))
    if image is None:
        raise ValueError(f"Could not read image: {image_path}")
    height, width = image.shape[:2]

    for index, item in enumerate(parsed.get("objects", [])):
        box = item["bbox_normalized"]
        first = normalized_to_pixels(box[0], box[1], width, height)
        second = normalized_to_pixels(box[2], box[3], width, height)
        cv2.rectangle(image, first, second, (0, 255, 0), 3)
        cv2.putText(
            image,
            f"object {index}",
            (first[0], max(20, first[1] - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2,
        )

    for index, item in enumerate(parsed.get("affordances", [])):
        _draw_point(image, item["point_normalized"], (0, 180, 255), f"affordance {index}")

    for index, item in enumerate(parsed.get("contact_points", [])):
        center = _draw_point(image, item["point_normalized"], (255, 0, 255), f"contact {index}")
        angle = math.radians(float(item["orientation_degrees"]))
        delta = (round(35 * math.cos(angle)), round(35 * math.sin(angle)))
        cv2.line(
            image,
            (center[0] - delta[0], center[1] - delta[1]),
            (center[0] + delta[0], center[1] + delta[1]),
            (255, 0, 255),
            3,
            cv2.LINE_AA,
        )
        cv2.putText(
            image,
            f"in-plane axis {float(item['orientation_degrees']):.1f} deg",
            (center[0] + 8, center[1] + 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (255, 0, 255),
            1,
            cv2.LINE_AA,
        )

    for index, item in enumerate(parsed.get("trajectories", [])):
        points = [normalized_to_pixels(*point, width, height) for point in item["points_normalized"]]
        for start, end in zip(points, points[1:]):
            cv2.arrowedLine(image, start, end, (255, 255, 0), 3, cv2.LINE_AA, tipLength=0.25)
        if points:
            cv2.putText(
                image,
                f"2D trajectory {index} (not execution-ready)",
                points[0],
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 0),
                2,
            )

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output_path), image):
        raise RuntimeError(f"Could not write overlay: {output_path}")
    return output_path


def render_timeline(
    segments: list[dict[str, Any]], duration_seconds: float, output_path: str | Path
) -> Path:
    if duration_seconds <= 0:
        raise ValueError("Timeline duration must be positive")
    width = 1400
    left = 150
    right = 40
    row_height = 72
    top = 75
    height = top + row_height * len(segments) + 70
    image = np.full((height, width, 3), 248, dtype=np.uint8)
    axis_width = width - left - right

    cv2.putText(image, "Temporal Localization", (left, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (30, 30, 30), 2)
    cv2.line(image, (left, 58), (left + axis_width, 58), (80, 80, 80), 2)
    for tick in range(6):
        seconds = duration_seconds * tick / 5
        x = left + round(axis_width * tick / 5)
        cv2.line(image, (x, 52), (x, 64), (80, 80, 80), 1)
        cv2.putText(image, f"{seconds:.1f}s", (x - 18, 82), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (50, 50, 50), 1)

    palette = [(59, 130, 246), (16, 185, 129), (245, 158, 11), (236, 72, 153), (139, 92, 246)]
    for index, segment in enumerate(segments):
        y = top + index * row_height + 24
        start = float(segment["start"])
        end = float(segment["end"])
        x1 = left + round(axis_width * start / duration_seconds)
        x2 = left + round(axis_width * end / duration_seconds)
        color = palette[index % len(palette)]
        cv2.putText(image, f"{index + 1}", (55, y + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (40, 40, 40), 2)
        cv2.rectangle(image, (x1, y - 17), (max(x1 + 3, x2), y + 13), color, -1)
        caption = str(segment["caption"])
        label = f"{start:.1f}-{end:.1f}s  {caption}"
        if len(label) > 125:
            label = label[:122] + "..."
        cv2.putText(image, label, (left, y + 36), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (45, 45, 45), 1)

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output_path), image):
        raise RuntimeError(f"Could not write timeline: {output_path}")
    return output_path
