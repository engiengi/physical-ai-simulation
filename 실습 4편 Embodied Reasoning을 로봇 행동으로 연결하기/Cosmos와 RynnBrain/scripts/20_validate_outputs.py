from __future__ import annotations

import argparse
import json
from collections import Counter

import _bootstrap  # noqa: F401
_bootstrap.PROJECT_ROOT
from embodied_reasoning.common.config import PROJECT_ROOT
from embodied_reasoning.common.coordinates import bbox_is_valid, point_in_range
from embodied_reasoning.common.io import read_json, write_json
from embodied_reasoning.common.schema import validate_result


def validate_coordinates(parsed: dict) -> list[str]:
    errors = []
    for item in parsed.get("objects", []):
        box = tuple(item.get("bbox_normalized", []))
        if len(box) != 4 or not bbox_is_valid(box):
            errors.append("invalid object bounding box")
    for key in ("affordances", "contact_points"):
        for item in parsed.get(key, []):
            point = tuple(item.get("point_normalized", []))
            if len(point) != 2 or not point_in_range(point):
                errors.append(f"invalid {key} point")
            if key == "contact_points":
                orientation = item.get("orientation_degrees")
                if not isinstance(orientation, (int, float)) or not 0 <= orientation < 180:
                    errors.append("invalid contact point in-plane orientation")
    for item in parsed.get("trajectories", []):
        if not item.get("points_normalized"):
            errors.append("empty trajectory")
        for point in item.get("points_normalized", []):
            if len(point) != 2 or not point_in_range(tuple(point)):
                errors.append("invalid trajectory point")
    for index, segment in enumerate(parsed.get("segments", [])):
        if not isinstance(segment, dict):
            errors.append(f"invalid temporal segment {index}")
            continue
        try:
            start = float(segment["start"])
            end = float(segment["end"])
        except (KeyError, TypeError, ValueError):
            errors.append(f"invalid temporal segment {index} times")
            continue
        if start < 0 or end < start or not str(segment.get("caption", "")).strip():
            errors.append(f"invalid temporal segment {index}")
    return errors


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate official model result JSON files.")
    parser.add_argument("--root", default="outputs/experiments")
    parser.add_argument("--expected-count", type=int)
    parser.add_argument("--report", help="Report path; defaults to ROOT/validation_report.json")
    args = parser.parse_args()
    if args.expected_count is not None and args.expected_count < 1:
        parser.error("--expected-count must be positive")
    root = PROJECT_ROOT / args.root
    records = []
    parse_status_counts = Counter()
    for path in sorted(root.rglob("result.json")):
        try:
            value = read_json(path)
        except (OSError, ValueError) as exc:
            records.append({"path": str(path), "kind": "result", "valid": False,
                            "errors": [f"Cannot read result JSON: {exc}"]})
            continue
        if not isinstance(value, dict) or not isinstance(value.get("parsed", {}), dict):
            records.append({"path": str(path), "kind": "result", "valid": False,
                            "errors": ["Result and parsed fields must be objects"]})
            continue
        errors = validate_result(value) + validate_coordinates(value.get("parsed", {}))
        parse_status_counts[str(value.get("parse_status"))] += 1
        media_manifest = path.parent / "media_manifest.json"
        if value.get("run", {}).get("model_id", "").startswith("Alibaba-DAMO-Academy/"):
            if not media_manifest.exists():
                errors.append("missing RynnBrain media_manifest.json")
            else:
                frames = read_json(media_manifest).get("frames", [])
                for key in ("affordances", "trajectories"):
                    for item in value.get("parsed", {}).get(key, []):
                        frame_index = item.get("frame_index")
                        if frame_index is not None and not 0 <= frame_index < len(frames):
                            errors.append(f"{key} frame index is outside the media manifest")
        records.append({"path": str(path), "kind": "result", "valid": not errors, "errors": errors})
    errors = []
    if not records:
        errors.append("No result.json files found; no experiment was validated")
    if args.expected_count is not None and len(records) != args.expected_count:
        errors.append(f"Expected {args.expected_count} results, found {len(records)}")
    report = {
        "schema_version": 1,
        "checked": len(records),
        "failed": sum(not item["valid"] for item in records),
        "parse_status_counts": dict(parse_status_counts),
        "scope": "Stored result schema and coordinate ranges only; model parsing and semantic success are separate.",
        "records": records,
        "errors": errors,
        "passed": bool(records) and not errors and all(item["valid"] for item in records),
    }
    destination = PROJECT_ROOT / args.report if args.report else root / "validation_report.json"
    write_json(destination, report)
    print(json.dumps({"checked": report["checked"], "failed": report["failed"],
                      "passed": report["passed"], "errors": errors, "report": str(destination)}, indent=2))
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
