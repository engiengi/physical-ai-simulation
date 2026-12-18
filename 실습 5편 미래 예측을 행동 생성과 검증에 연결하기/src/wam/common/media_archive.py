
# Direct-file execution and editable installs share one project root.
from pathlib import Path as _WamPath
import sys as _wam_sys
_wam_root = next(p for p in _WamPath(__file__).resolve().parents if (p / "pyproject.toml").is_file() and (p / "configs").is_dir())
_wam_sys.path.insert(0, str(_wam_root / "src"))
"""Preserve byte-identical source media separately from model frames and generated outputs."""
import shutil
from pathlib import Path
from PIL import Image
from wam.common.io import sha256, write_json

VIDEO_SUFFIXES = {".mp4", ".mov", ".avi", ".webm", ".mkv"}


def archive_inputs(obs, output):
    output = Path(output)
    records, seen = [], set()
    sources = []
    for view, spec in obs.manifest["cameras"].items():
        spec = {"path": spec} if isinstance(spec, str) else spec
        sources.append({"path": spec["path"], "view": view, "role": "model_observation_source"})
    sources.extend(obs.manifest.get("source_videos", []))
    for index, spec in enumerate(sources):
        spec = {"path": spec, "role": "recorded_source_not_full_model_input"} if isinstance(spec, str) else spec
        source = (obs.source.parent / spec["path"]).resolve()
        if source in seen:
            continue
        seen.add(source)
        if not source.is_file():
            raise FileNotFoundError(f"Cannot preserve original source: {source}")
        kind = "input_video" if source.suffix.lower() in VIDEO_SUFFIXES else "input_images"
        dest = output / kind / f"{index:02}_{source.name}"
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, dest)
        digest = sha256(dest)
        if digest != sha256(source):
            raise IOError("Source media copy checksum mismatch")
        records.append({**spec, "original_path": str(source), "saved_path": dest.relative_to(output).as_posix(),
                        "sha256": digest, "bytes": dest.stat().st_size})
    for i, (view, frame) in enumerate(obs.cameras.items()):
        target = output / "input_images" / f"model_frame_{i:02}.png"
        target.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(frame).save(target)
    write_json(output / "media_manifest.json", {"inputs": records,
               "note": "Source video is preserved unmodified. The model may consume selected frames only; see request.msgpack."})
    return records


def archive_result_videos(output, paths):
    output = Path(output)
    copied = []
    for i, path in enumerate(paths):
        source = output / path
        target = output / "result_video" / f"{i:02}_{source.name}"
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        copied.append(target.relative_to(output).as_posix())
    return copied
