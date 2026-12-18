"""Matched-input Edge/Super Reasoner evaluation, independent of the legacy runner.

Run ``prepare`` in the common environment, then ``run`` inside NVIDIA's
vllm/vllm-openai:cosmos3 container (the same image digest for both models).
Raw model output is never repaired when computing format-validity metrics.
"""
from __future__ import annotations

from pathlib import Path as _RunPath
import sys as _run_sys
_run_sys.path.insert(0, str(next(p for p in _RunPath(__file__).resolve().parents if (p / "course_runs.py").is_file())))
from course_runs import new_output, latest_output


import argparse
import fcntl
import hashlib
import json
import math
import platform
import re
import shutil
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


def dump_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def digest_file(path: Path) -> str:
    checksum = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            checksum.update(chunk)
    return checksum.hexdigest()


def frame_indices(total: int, fps: float, target_fps: float, multiple: int = 2) -> list[int]:
    if total < multiple or fps <= 0 or target_fps <= 0 or multiple < 1:
        raise ValueError("Invalid frame sampling parameters")
    count = min(total, math.floor(total / fps * target_fps))
    count -= count % multiple
    if count < multiple:
        raise ValueError("Video is too short for the configured sampling")
    return np.linspace(0, total - 1, count).round().astype(int).tolist()


def validate_segments(raw: str, duration: float) -> dict:
    """Allow a JSON code fence; do not silently fix syntax, keys, or timestamps."""
    text = raw.strip()
    if text.startswith("```"):
        match = re.fullmatch(r"```(?:json)?\s*\n?(.*?)\n?```", text, flags=re.DOTALL)
        if not match:
            return {"valid": False, "error": "Malformed JSON fence", "segments": []}
        text = match.group(1).strip()
    try:
        def reject_constant(value):
            raise ValueError(f"Invalid JSON number: {value}")
        value = json.loads(text, parse_constant=reject_constant)
        if not isinstance(value, list) or not value:
            raise ValueError("Expected a non-empty JSON array")
        previous_start = -1.0
        for item in value:
            if not isinstance(item, dict) or not {"start", "end", "caption"} <= item.keys():
                raise ValueError("Each segment needs start, end, caption")
            if any(isinstance(item[k], bool) or not isinstance(item[k], (int, float))
                   for k in ("start", "end")):
                raise ValueError("Segment boundaries must be numbers")
            start, end = float(item["start"]), float(item["end"])
            if not (0 <= start < end <= duration + 0.1):
                raise ValueError("Segment outside video duration or invalid interval")
            if start < previous_start:
                raise ValueError("Segments are not in time order")
            if not isinstance(item["caption"], str) or not item["caption"].strip():
                raise ValueError("Caption is empty")
            previous_start = start
        return {"valid": True, "error": None, "segments": value}
    except (ValueError, TypeError) as exc:
        return {"valid": False, "error": str(exc), "segments": []}


def prepare(video: Path, config_path: Path, output: Path) -> None:
    import cv2
    from PIL import Image, ImageDraw

    config = json.loads(config_path.read_text())
    if digest_file(video) != config["source_sha256"]:
        raise ValueError("Input video SHA256 does not match the fixed official source")
    output = new_output(output)
    shutil.copy2(config_path, output / "experiment_config.json")
    inputs = output / "inputs"
    originals = inputs / "input_video"
    originals.mkdir(parents=True)
    shutil.copy2(video, originals / "temporal_localization.mp4")
    cap = cv2.VideoCapture(str(video))
    try:
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        source_fps = float(cap.get(cv2.CAP_PROP_FPS))
        indices = frame_indices(total, source_fps, config["video_fps"], config["frame_count_multiple"])
        selected = set(indices)
        frames, records = [], []
        image_dir = inputs / "input_frames"
        image_dir.mkdir()
        decoded = 0
        for i in range(total):
            ok, frame = cap.read()
            if not ok:
                raise ValueError(f"Video decoding failed at frame {i}")
            decoded += 1
            if i not in selected:
                continue
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            height, width = rgb.shape[:2]
            unit = config["pixel_padding_multiple"]
            pad_h, pad_w = (-height) % unit, (-width) % unit
            # No rescaling or cropping: the entire source is preserved.
            rgb = np.pad(rgb, ((0, pad_h), (0, pad_w), (0, 0)), constant_values=0)
            name = f"frame_{len(frames):03d}.png"
            Image.fromarray(rgb).save(image_dir / name)
            records.append({"input_index": len(frames), "source_frame_index": i,
                            "source_time_seconds": i / source_fps,
                            "image": f"input_frames/{name}",
                            "rgb_sha256": hashlib.sha256(rgb.tobytes()).hexdigest()})
            frames.append(rgb)
    finally:
        cap.release()
    array = np.stack(frames)
    np.save(inputs / "frames.npy", array, allow_pickle=False)
    metadata = {"fps": source_fps, "duration": total / source_fps,
                "total_num_frames": total, "frames_indices": indices,
                "video_backend": "fixed_rgb_frames", "do_sample_frames": False}
    manifest = {"source_sha256": config["source_sha256"], "source_frames_decoded": decoded,
                "source_width": width, "source_height": height,
                "requested_fps": config["video_fps"], "frame_count": len(frames),
                "input_shape": list(array.shape), "padding_bottom_right": [pad_h, pad_w],
                "frames_file_sha256": digest_file(inputs / "frames.npy"),
                "rgb_array_sha256": hashlib.sha256(array.tobytes()).hexdigest(),
                "video_metadata": metadata, "frames": records}
    dump_json(inputs / "manifest.json", manifest)
    sheet = Image.new("RGB", (960, 6 * 155), "#15243a")
    draw = ImageDraw.Draw(sheet)
    for slot, frame_no in enumerate(np.linspace(0, len(frames) - 1, 24).round().astype(int)):
        thumb = Image.fromarray(frames[frame_no])
        thumb.thumbnail((234, 128))
        x, y = (slot % 4) * 240, (slot // 4) * 155
        sheet.paste(thumb, (x, y))
        draw.text((x + 3, y + 131), f"{records[frame_no]['source_time_seconds']:.2f}s / frame {indices[frame_no]}", fill="white")
    sheet.save(inputs / "contact_sheet.png")
    dump_json(output / "status.json", {"phase": "prepared", "inference_complete": False})
    print(json.dumps({"output": str(output), "frames": len(frames), "shape": array.shape}))


def verify_input(output: Path) -> tuple[dict, dict, np.ndarray]:
    config = json.loads((output / "experiment_config.json").read_text())
    manifest = json.loads((output / "inputs/manifest.json").read_text())
    path = output / "inputs/frames.npy"
    if digest_file(path) != manifest["frames_file_sha256"]:
        raise ValueError("Frame file hash changed")
    frames = np.load(path, allow_pickle=False)
    if hashlib.sha256(frames.tobytes()).hexdigest() != manifest["rgb_array_sha256"]:
        raise ValueError("RGB input hash changed")
    if list(frames.shape) != manifest["input_shape"] or frames.dtype != np.uint8:
        raise ValueError("Unexpected input shape or dtype")
    return config, manifest, frames


def run(output: Path, model_key: str, model_path: Path | None) -> None:
    # All launch paths share a lock: only one model can own the GPU at a time.
    gpu_lock = (output / ".gpu.lock").open("a")
    fcntl.flock(gpu_lock, fcntl.LOCK_EX)
    import torch
    import transformers
    import vllm
    from transformers import Qwen3VLProcessor
    from vllm import LLM, SamplingParams
    from vllm.transformers_utils.processors.cosmos3_edge import Cosmos3EdgeProcessor

    config, manifest, frames = verify_input(output)
    model = config["models"][model_key]
    destination = output / model_key
    destination = new_output(destination)
    model_name = str(model_path) if model_path else model["model_id"]
    # The release vLLM image registers its own Cosmos Edge processor. Plain
    # transformers.AutoProcessor can otherwise fall back to a text tokenizer.
    processor_class = Cosmos3EdgeProcessor if model_key == "edge" else Qwen3VLProcessor
    processor = processor_class.from_pretrained(model_name, revision=model["revision"])
    metadata = manifest["video_metadata"]
    messages = [
        {"role": "system", "content": config["system_prompt"]},
        {"role": "user", "content": [
            {"type": "video", "video": "fixed_input_frames"},
            {"type": "text", "text": config["prompt"]},
        ]},
    ]
    prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                           **config["chat_template_kwargs"])
    if prompt.count("<think>") != prompt.count("</think>"):
        raise ValueError("Unexpected open thinking block in the non-thinking comparison")
    (destination / "formatted_prompt.txt").write_text(prompt)
    # Audit the model-native processor separately, before allocating the engine.
    # This also fails early if the installed release silently resamples/resizes.
    hf_metadata = {key: value for key, value in metadata.items() if key != "do_sample_frames"}
    processed = processor(text=[prompt], videos=[frames], video_metadata=[hf_metadata],
                          do_sample_frames=False, do_resize=False, add_special_tokens=False,
                          return_tensors="pt")
    grid = processed.get("video_grid_thw")
    if grid is None:
        raise ValueError("Processor did not return video_grid_thw")
    grid_values = grid.tolist()
    temporal_patch = int(getattr(processor.video_processor, "temporal_patch_size", 1))
    patch_size = int(getattr(processor.video_processor, "patch_size", 16))
    expected_grid = [[len(frames) // temporal_patch, frames.shape[1] // patch_size,
                      frames.shape[2] // patch_size]]
    if grid_values != expected_grid:
        raise ValueError(f"Processor changed frames/resolution: {grid_values} != {expected_grid}")
    audit = {"input_rgb_sha256": manifest["rgb_array_sha256"],
             "video_metadata": metadata, "video_grid_thw": grid_values,
             "temporal_patch_size": temporal_patch, "spatial_patch_size": patch_size,
             "processor_type": type(processor).__name__,
             "prompt_token_count": int(processed["input_ids"].shape[-1]),
             "fields": {k: list(v.shape) for k, v in processed.items() if hasattr(v, "shape")}}
    dump_json(destination / "processor_audit.json", audit)
    del processed, processor
    torch.cuda.empty_cache()
    engine_args = dict(config["engine"])
    llm = LLM(model=model_name, revision=model["revision"], **engine_args)
    environment = {"created_at_utc": datetime.now(timezone.utc).isoformat(),
                   "host": platform.node(), "torch": torch.__version__,
                   "transformers": transformers.__version__, "vllm": vllm.__version__,
                   "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(0),
                   "model": model, "engine": engine_args,
                   "runner_sha256": digest_file(Path(__file__)),
                   "config_sha256": digest_file(output / "experiment_config.json"),
                   "input_rgb_sha256": manifest["rgb_array_sha256"]}
    dump_json(destination / "environment.json", environment)
    with (destination / "nvidia-smi.txt").open("w") as stream:
        subprocess.run(["nvidia-smi"], stdout=stream, check=False)
    for profile_name, profile in config["generation_profiles"].items():
        for seed in profile["seeds"]:
            run_dir = destination / profile_name / f"seed_{seed}"
            run_dir.mkdir(parents=True)
            params = {k: v for k, v in profile.items() if k != "seeds"}
            params["seed"] = seed
            dump_json(run_dir / "request.json", {"messages": messages, "sampling": params,
                      "input_rgb_sha256": manifest["rgb_array_sha256"], "video_metadata": metadata})
            torch.cuda.synchronize()
            started = time.monotonic()
            outputs = llm.generate({"prompt": prompt, "multi_modal_data": {"video": [(frames, metadata)]},
                                    "mm_processor_kwargs": config["engine"]["mm_processor_kwargs"]},
                                   SamplingParams(**params), use_tqdm=False)
            torch.cuda.synchronize()
            elapsed = time.monotonic() - started
            completion = outputs[0].outputs[0]
            raw = completion.text
            (run_dir / "raw_output.txt").write_text(raw + "\n")
            parsed = validate_segments(raw, metadata["duration"])
            result = {"model": model, "profile": profile_name, "seed": seed,
                      "latency_seconds": elapsed, "finish_reason": completion.finish_reason,
                      "stop_reason": completion.stop_reason,
                      "prompt_token_count": len(outputs[0].prompt_token_ids),
                      "completion_token_count": len(completion.token_ids),
                      "format": parsed, "segment_count": len(parsed["segments"]),
                      "input_rgb_sha256": manifest["rgb_array_sha256"],
                      "manual_content_review": "pending"}
            if result["prompt_token_count"] != audit["prompt_token_count"]:
                result["processor_token_count_mismatch"] = True
            dump_json(run_dir / "result.json", result)
            print(json.dumps({"model": model_key, "profile": profile_name, "seed": seed,
                              "valid": parsed["valid"], "segments": result["segment_count"],
                              "seconds": elapsed}), flush=True)
    dump_json(destination / "complete.json", {"complete": True, "runs": 4})
    gpu_lock.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="command", required=True)
    prep = subs.add_parser("prepare")
    prep.add_argument("--video", type=Path, required=True)
    prep.add_argument("--config", type=Path, required=True)
    prep.add_argument("--output", type=Path, required=True)
    infer = subs.add_parser("run")
    infer.add_argument("--output", type=Path, required=True)
    infer.add_argument("--model", choices=["edge", "super"], required=True)
    infer.add_argument("--model-path", type=Path)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.video, args.config, args.output)
    else:
        run(args.output, args.model, args.model_path)


if __name__ == "__main__":
    main()
