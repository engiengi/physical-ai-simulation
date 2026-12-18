#!/usr/bin/env python3
"""Print a compact, lecture-friendly summary of Isaac Lab HDF5 datasets."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

try:
    import h5py
    import numpy as np
except ImportError as exc:
    raise SystemExit(
        "h5py is required. Run this tool with Isaac Sim Python inside the Arena "
        "container; see the README 'Dataset inspection' command."
    ) from exc


def json_value(value: Any) -> Any:
    """Convert common HDF5 attribute values to bounded JSON values."""
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    if isinstance(value, np.generic):
        return json_value(value.item())
    if isinstance(value, np.ndarray):
        if value.size <= 32:
            return json_value(value.tolist())
        return {"shape": list(value.shape), "dtype": str(value.dtype)}
    if isinstance(value, (list, tuple)):
        return [json_value(item) for item in value]
    if isinstance(value, dict):
        return {str(key): json_value(item) for key, item in value.items()}
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


def attrs_dict(obj: h5py.Group | h5py.Dataset) -> dict[str, Any]:
    return {str(key): json_value(value) for key, value in obj.attrs.items()}


def dataset_entries(group: h5py.Group) -> list[tuple[str, h5py.Dataset]]:
    entries: list[tuple[str, h5py.Dataset]] = []

    def collect(name: str, obj: h5py.Group | h5py.Dataset) -> None:
        if isinstance(obj, h5py.Dataset):
            entries.append((name, obj))

    group.visititems(collect)
    return sorted(entries, key=lambda item: item[0])


def episode_names(data_group: h5py.Group) -> list[str]:
    names = [name for name, obj in data_group.items() if isinstance(obj, h5py.Group)]

    def sort_key(name: str) -> tuple[int, int | str]:
        suffix = name.rsplit("_", 1)[-1]
        return (0, int(suffix)) if suffix.isdigit() else (1, name)

    return sorted(names, key=sort_key)


def episode_length(episode: h5py.Group) -> int | None:
    if "num_samples" in episode.attrs:
        return int(episode.attrs["num_samples"])

    preferred = ["actions", "processed_actions"]
    entries = dataset_entries(episode)
    for preferred_name in preferred:
        for name, dataset in entries:
            if name == preferred_name and dataset.ndim > 0:
                return int(dataset.shape[0])
    for _, dataset in entries:
        if dataset.ndim > 0:
            return int(dataset.shape[0])
    return None


def infer_fps(root: h5py.File, data_group: h5py.Group, override: float | None) -> tuple[float | None, str]:
    if override is not None:
        return override, "--fps"

    for obj_name, obj in (("file", root), ("data", data_group)):
        for key in ("fps", "step_hz", "frequency"):
            if key in obj.attrs:
                return float(obj.attrs[key]), f"{obj_name}.attrs.{key}"

    raw_env_args = data_group.attrs.get("env_args")
    if raw_env_args is not None:
        if isinstance(raw_env_args, bytes):
            raw_env_args = raw_env_args.decode("utf-8", errors="replace")
        try:
            env_args = json.loads(str(raw_env_args))
            sim_args = env_args.get("sim_args", {})
            dt = float(sim_args["dt"])
            decimation = int(sim_args.get("decimation", 1))
            if dt > 0 and decimation > 0:
                return 1.0 / (dt * decimation), "data.attrs.env_args.sim_args"
        except (KeyError, TypeError, ValueError, json.JSONDecodeError):
            pass
    return None, "not stored; pass --fps (official G1 workflow uses 50)"


def looks_like_camera(path: str, dataset: h5py.Dataset) -> bool:
    tokens = path.lower().replace("-", "_")
    named_camera = any(token in tokens for token in ("camera", "rgb", "image", "depth"))
    image_shaped = dataset.ndim >= 4 and dataset.shape[-1] in (1, 3, 4)
    return named_camera or image_shaped


def summarize(path: Path, fps_override: float | None) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(path)

    with h5py.File(path, "r") as root:
        if "data" not in root or not isinstance(root["data"], h5py.Group):
            raise ValueError(f"{path}: expected a top-level HDF5 group named 'data'")
        data_group = root["data"]
        names = episode_names(data_group)
        lengths = [length for name in names if (length := episode_length(data_group[name])) is not None]
        fps, fps_source = infer_fps(root, data_group, fps_override)

        report: dict[str, Any] = {
            "path": str(path.resolve()),
            "file_size_bytes": path.stat().st_size,
            "file_attributes": attrs_dict(root),
            "data_attributes": attrs_dict(data_group),
            "episode_count": len(names),
            "episode_names": names,
            "episode_lengths": lengths,
            "episode_length_summary": {
                "min": min(lengths) if lengths else None,
                "max": max(lengths) if lengths else None,
                "mean": (sum(lengths) / len(lengths)) if lengths else None,
                "total_frames": sum(lengths),
            },
            "fps": fps,
            "fps_source": fps_source,
        }

        if not names:
            report.update(
                {
                    "observation_keys": [],
                    "action_keys": [],
                    "state_shapes": {},
                    "action_shapes": {},
                    "camera_data_exists": False,
                    "camera_keys": [],
                    "representative_episode": None,
                }
            )
            return report

        representative_name = names[0]
        episode = data_group[representative_name]
        entries = dataset_entries(episode)
        observation_keys = [name.removeprefix("obs/") for name, _ in entries if name.startswith("obs/")]
        action_entries = [
            (name, dataset)
            for name, dataset in entries
            if name in ("actions", "processed_actions")
            or name.startswith("action/")
            or "action" in name.lower().split("/")[-1]
        ]
        state_entries = [
            (name, dataset)
            for name, dataset in entries
            if "state" in name.lower() or "joint_pos" in name.lower()
        ]
        camera_entries = [(name, dataset) for name, dataset in entries if looks_like_camera(name, dataset)]

        tree: dict[str, Any] = {"attributes": attrs_dict(episode), "datasets": {}}
        for name, dataset in entries:
            tree["datasets"][name] = {
                "shape": list(dataset.shape),
                "dtype": str(dataset.dtype),
                "compression": dataset.compression,
            }

        report.update(
            {
                "observation_keys": observation_keys,
                "action_keys": [name for name, _ in action_entries],
                "state_shapes": {name: list(dataset.shape) for name, dataset in state_entries},
                "action_shapes": {name: list(dataset.shape) for name, dataset in action_entries},
                "camera_data_exists": bool(camera_entries),
                "camera_keys": [name for name, _ in camera_entries],
                "camera_shapes": {name: list(dataset.shape) for name, dataset in camera_entries},
                "representative_episode": {"name": representative_name, **tree},
            }
        )
        return report


def build_report(paths: list[Path], fps: float | None) -> dict[str, Any]:
    datasets = [summarize(path, fps) for path in paths]
    report: dict[str, Any] = {"schema_version": 1, "datasets": datasets}
    if len(datasets) > 1:
        baseline = datasets[0]
        report["comparison"] = [
            {
                "path": dataset["path"],
                "episode_count": dataset["episode_count"],
                "episode_count_delta_from_first": dataset["episode_count"] - baseline["episode_count"],
                "mean_episode_length": dataset["episode_length_summary"]["mean"],
                "mean_episode_length_delta_from_first": (
                    dataset["episode_length_summary"]["mean"] - baseline["episode_length_summary"]["mean"]
                    if dataset["episode_length_summary"]["mean"] is not None
                    and baseline["episode_length_summary"]["mean"] is not None
                    else None
                ),
            }
            for dataset in datasets
        ]
    return report


def frame_report(path, episode_name, index, output):
    """Read one aligned row; never load an entire camera stream into memory."""
    import base64
    import html
    import io
    from PIL import Image
    with h5py.File(path, "r") as f:
        group = f["data"]
        if episode_name not in episode_names(group):
            raise ValueError(f"Unknown episode {episode_name}; choose from {episode_names(group)}")
        episode = group[episode_name]
        length = episode_length(episode)
        if length is None or not 0 <= index < length:
            raise ValueError(f"frame must be between 0 and {length - 1 if length else 0}")
        rows, images, mismatches, initial_state = {}, [], [], {}
        for name, ds in dataset_entries(episode):
            if not ds.ndim: continue
            if name.startswith("initial_state/"):
                initial_state[name] = json_value(ds[()])
                continue
            if ds.shape[0] != length:
                mismatches.append({"key": name, "length": ds.shape[0], "expected": length})
                continue
            value = ds[index]
            if value.ndim == 3 and value.shape[-1] in (3, 4) and value.dtype == np.uint8:
                buf = io.BytesIO(); Image.fromarray(value).save(buf, format="PNG")
                images.append(f'<figure><figcaption>{html.escape(name)}</figcaption><img width="480" src="data:image/png;base64,{base64.b64encode(buf.getvalue()).decode()}"></figure>')
            else:
                rows[name] = json_value(value)
        report = dict(dataset=str(path), episode=episode_name, frame=index, length=length,
                      length_mismatches=mismatches, values=rows, initial_state=initial_state,
                      note="Equal row counts do not prove sensor synchronization; inspect timestamps if stored.")
        output.parent.mkdir(parents=True, exist_ok=True)
        requested=output
        for number in range(1,1000000):
            output=requested if number==1 else requested.with_name(f'{requested.stem}__run{number:03d}{requested.suffix}')
            try:
                out=output.open('x')
                break
            except FileExistsError:
                continue
        else:raise RuntimeError('No available output name')
        print(f'이번 결과 저장 위치: {output}',file=sys.stderr)
        with out:
            out.write('<!doctype html><meta charset="utf-8"><title>시연의 같은 시점 확인</title><h1>시연의 같은 시점 확인</h1>' + ''.join(images) + '<pre>' + html.escape(json.dumps(report, ensure_ascii=False, indent=2)) + '</pre>')
        return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("datasets", nargs="+", type=Path, help="One or more Isaac Lab HDF5 files")
    parser.add_argument("--fps", type=float, default=None, help="Override FPS when it is absent from HDF5 metadata")
    parser.add_argument("-o", "--output", type=Path, help="Also save the JSON report to this path")
    parser.add_argument("--episode", help="Episode name, e.g. demo_0")
    parser.add_argument("--frame", type=int, default=0)
    parser.add_argument("--frame-html", type=Path, help="New HTML file with aligned camera/state/action")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.fps is not None and args.fps <= 0:
        raise SystemExit("--fps must be greater than zero")
    try:
        if args.episode or args.frame_html:
            if not args.episode or not args.frame_html or len(args.datasets) != 1:
                raise ValueError("Use one dataset with --episode and --frame-html")
            report = frame_report(args.datasets[0], args.episode, args.frame, args.frame_html)
        else:
            report = build_report(args.datasets, args.fps)
    except (FileNotFoundError, OSError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    rendered = json.dumps(report, ensure_ascii=False, indent=2)
    print(rendered)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
        print(f"Saved: {args.output}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
