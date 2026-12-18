from __future__ import annotations

import json
import re
from typing import Any

from embodied_reasoning.common.coordinates import bbox_is_valid, point_in_range


NUMBER = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)"
POINT_PATTERN = re.compile(rf"\(\s*({NUMBER})\s*,\s*({NUMBER})\s*\)")
FRAME_PATTERN = re.compile(r"<frame\s+(\d+)>", re.IGNORECASE)
TAG_PATTERN = re.compile(r"<(?P<tag>object|affordance|trajectory|grasp\s+pose)>(?P<body>.*?)</(?P=tag)>", re.I | re.S)


def _tag_body(text: str, expected: str) -> str:
    for match in TAG_PATTERN.finditer(text):
        if re.sub(r"\s+", " ", match.group("tag").lower()) == expected:
            return match.group("body")
    raise ValueError(f"Missing <{expected}> tag")


def _points(body: str) -> list[tuple[float, float]]:
    return [(float(match.group(1)), float(match.group(2))) for match in POINT_PATTERN.finditer(body)]


def parse_object(text: str) -> dict[str, Any]:
    points = _points(_tag_body(text, "object"))
    if len(points) < 2:
        raise ValueError("Object grounding requires two corner points")
    box = (*points[0], *points[1])
    if not bbox_is_valid(box):
        raise ValueError(f"Invalid normalized bounding box: {box}")
    return {"objects": [{"bbox_normalized": list(box)}]}


def parse_affordance(text: str) -> dict[str, Any]:
    body = _tag_body(text, "affordance")
    points = _points(body)
    if not points or not point_in_range(points[0]):
        raise ValueError("Missing or invalid affordance point")
    frame = FRAME_PATTERN.search(body)
    return {
        "affordances": [
            {
                "point_normalized": list(points[0]),
                "frame_index": int(frame.group(1)) if frame else None,
            }
        ]
    }


def parse_trajectory(text: str) -> dict[str, Any]:
    body = _tag_body(text, "trajectory")
    points = _points(body)
    if not points or any(not point_in_range(point) for point in points):
        raise ValueError("Missing or invalid trajectory points")
    frame = FRAME_PATTERN.search(body)
    return {
        "trajectories": [
            {
                "points_normalized": [list(point) for point in points],
                "frame_index": int(frame.group(1)) if frame else None,
            }
        ]
    }


def parse_contact_point(text: str) -> dict[str, Any]:
    body = _tag_body(text, "grasp pose")
    points = _points(body)
    if not points or not point_in_range(points[0]):
        raise ValueError("Missing or invalid contact point")
    suffix = body[POINT_PATTERN.search(body).end() :]  # type: ignore[union-attr]
    theta = re.search(NUMBER, suffix)
    if theta is None:
        raise ValueError("Missing contact orientation")
    return {
        "contact_points": [
            {
                "point_normalized": list(points[0]),
                "orientation_degrees": float(theta.group(0)) % 180,
            }
        ]
    }


def extract_json_value(text: str) -> dict[str, Any] | list[Any]:
    stripped = text.strip()
    fenced = re.search(r"```(?:json)?\s*(.*?)\s*```", stripped, re.I | re.S)
    candidates = [fenced.group(1)] if fenced else []
    candidates.append(stripped)
    decoder = json.JSONDecoder()
    for candidate in candidates:
        try:
            value = json.loads(candidate)
        except json.JSONDecodeError:
            openings = [index for index in (candidate.find("{"), candidate.find("[")) if index >= 0]
            if not openings:
                continue
            try:
                value, _ = decoder.raw_decode(candidate[min(openings) :])
            except json.JSONDecodeError:
                continue
        if isinstance(value, (dict, list)):
            return value
    raise ValueError("No JSON object or array found in Cosmos response")


def extract_json_object(text: str) -> dict[str, Any]:
    value = extract_json_value(text)
    if not isinstance(value, dict):
        raise ValueError("Cosmos response contains JSON, but its top level is not an object")
    return value


def parse_temporal_segments(text: str, duration_seconds: float | None = None) -> dict[str, Any]:
    repairs: list[str] = []
    try:
        value = extract_json_value(text)
    except ValueError:
        repaired_text, repair_count = re.subn(
            rf'("start"\s*:\s*{NUMBER})\s*,\s*({NUMBER})\s*,\s*("caption"\s*:)',
            r'\1, "end": \2, \3',
            text,
        )
        if repair_count != 1:
            raise
        repairs.append('Inserted one missing "end" key before a numeric temporal endpoint')
        try:
            value = extract_json_value(repaired_text)
        except ValueError:
            repaired_text, brace_count = re.subn(
                r'("caption"\s*:\s*"(?:[^"\\]|\\.)*")\s*\]',
                r"\1}\n]",
                repaired_text,
                count=1,
                flags=re.S,
            )
            if brace_count != 1:
                raise
            value = extract_json_value(repaired_text)
            repairs.append("Inserted one missing temporal segment closing brace")
    if not isinstance(value, list) or not value:
        raise ValueError("Temporal localization requires a non-empty top-level JSON array")
    segments: list[dict[str, Any]] = []
    previous_start = -1.0
    for index, item in enumerate(value):
        if not isinstance(item, dict):
            raise ValueError(f"Temporal segment {index} must be an object")
        missing = {"start", "end", "caption"} - item.keys()
        if missing:
            raise ValueError(f"Temporal segment {index} is missing: {', '.join(sorted(missing))}")
        if isinstance(item["start"], bool) or isinstance(item["end"], bool):
            raise ValueError(f"Temporal segment {index} times must be numeric")
        try:
            start = float(item["start"])
            end = float(item["end"])
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Temporal segment {index} times must be numeric") from exc
        caption = item["caption"]
        if start < 0 or end < start:
            raise ValueError(f"Temporal segment {index} has an invalid interval: {start}-{end}")
        if start < previous_start:
            raise ValueError("Temporal segments must be ordered by start time")
        if duration_seconds is not None and end > duration_seconds + 0.25:
            raise ValueError(
                f"Temporal segment {index} ends at {end}s, beyond the {duration_seconds:.3f}s video"
            )
        if not isinstance(caption, str) or not caption.strip():
            raise ValueError(f"Temporal segment {index} caption must be a non-empty string")
        segments.append({"start": start, "end": end, "caption": caption.strip()})
        previous_start = start
    parsed = {"segments": segments, "time_unit": "seconds", "video_duration_seconds": duration_seconds}
    if repairs:
        parsed["parser_repairs"] = repairs
    return parsed


def parse_plausibility_choice(text: str) -> dict[str, Any]:
    normalized = re.sub(r"[`*_]", "", text).strip()
    match = re.search(r"(?:^|\s|\()(A|B)(?:\)|\.|:|\s|$)", normalized, re.I)
    if match:
        choice = match.group(1).upper()
    elif re.search(r"\bimpossible\b", normalized, re.I):
        choice = "B"
    elif re.search(r"\bpossible\b", normalized, re.I):
        choice = "A"
    else:
        raise ValueError("Physical plausibility response must contain A/B or Possible/Impossible")
    return {"official_choice": choice, "verdict": "possible" if choice == "A" else "impossible"}


RYNN_PARSERS = {
    "object_grounding": parse_object,
    "affordance_image": parse_affordance,
    "affordance_video": parse_affordance,
    "trajectory_image": parse_trajectory,
    "trajectory_video": parse_trajectory,
    "contact_point": parse_contact_point,
}


def parse_rynnbrain(task: str, text: str) -> dict[str, Any]:
    try:
        parser = RYNN_PARSERS[task]
    except KeyError as exc:
        raise ValueError(f"Unsupported RynnBrain task: {task}") from exc
    return parser(text)
