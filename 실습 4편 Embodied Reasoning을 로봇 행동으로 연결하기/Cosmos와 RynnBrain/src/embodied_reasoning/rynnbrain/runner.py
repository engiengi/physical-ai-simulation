from __future__ import annotations

import platform
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path

from embodied_reasoning.common.config import PROJECT_ROOT, load_yaml, render_prompt
from embodied_reasoning.common.parsing import parse_rynnbrain
from embodied_reasoning.common.io import write_json
from embodied_reasoning.common.runtime import downloaded_revision, git_revision, peak_cuda_memory_mb
from embodied_reasoning.common.schema import ModelResult, RunInfo
from embodied_reasoning.common.video import sample_video_frames_with_metadata
from embodied_reasoning.common.visualization import render_overlay


VIDEO_SUFFIXES = {".mp4", ".mov", ".mkv", ".avi", ".webm"}
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def _build_conversation(media_paths: list[Path], prompt: str, is_video: bool) -> list[dict]:
    content: list[dict] = []
    for index, path in enumerate(media_paths):
        if is_video:
            content.append({"type": "text", "text": f"<frame {index}>: "})
        content.append({"type": "image", "image": str(path)})
    content.append({"type": "text", "text": prompt})
    return [{"role": "user", "content": content}]


def run_rynnbrain(
    *,
    task: str,
    vision_path: str | Path,
    instruction: str,
    output_dir: str | Path,
    models_config: str | Path = "configs/models.yaml",
    prompts_config: str | Path = "configs/prompts_extended.yaml",
    experiment_config: str | Path = "configs/experiment.yaml",
    model_path: str | Path | None = None,
    prompt_override: str | None = None,
) -> ModelResult:
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    models = load_yaml(models_config)["rynnbrain"]
    prompts = load_yaml(prompts_config)["rynnbrain"]
    experiment = load_yaml(experiment_config)
    if task not in prompts and prompt_override is None:
        raise ValueError(f"Unknown RynnBrain task: {task}")
    input_path = Path(vision_path).resolve()
    if not input_path.exists():
        raise FileNotFoundError(input_path)
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    is_video = input_path.is_dir() or input_path.suffix.lower() in VIDEO_SUFFIXES
    media_manifest: dict = {"schema_version": 1, "input_path": str(input_path), "is_video": is_video}
    if input_path.is_dir():
        source_frames = sorted(path for path in input_path.iterdir() if path.suffix.lower() in IMAGE_SUFFIXES)
        if not source_frames:
            raise ValueError(f"No official image frames found in: {input_path}")
        sampled_dir = output_dir / "sampled_frames"
        sampled_dir.mkdir(parents=True, exist_ok=True)
        media_paths = []
        mappings = []
        for index, source in enumerate(source_frames):
            destination = sampled_dir / f"frame_{index:03d}{source.suffix.lower()}"
            shutil.copy2(source, destination)
            media_paths.append(destination)
            mappings.append(
                {
                    "model_frame_index": index,
                    "source_frame_index": index,
                    "source_name": source.name,
                    "path": str(destination.resolve()),
                }
            )
        media_manifest.update({"input_kind": "official_frame_directory", "frames": mappings})
    elif is_video:
        media_paths, mappings = sample_video_frames_with_metadata(
            input_path,
            int(experiment["frame_sampling"]["rynnbrain_video_frames"]),
            output_dir / "sampled_frames",
        )
        media_manifest.update({"input_kind": "video", "frames": mappings})
    else:
        media_copy = output_dir / f"input{input_path.suffix.lower()}"
        shutil.copy2(input_path, media_copy)
        media_paths = [media_copy]
        media_manifest.update(
            {
                "input_kind": "image",
                "frames": [{"model_frame_index": 0, "source_name": input_path.name, "path": str(media_copy)}],
            }
        )
    write_json(output_dir / "media_manifest.json", media_manifest)
    prompt = prompt_override or render_prompt(prompts[task], instruction)
    conversation = _build_conversation(media_paths, prompt, is_video)

    local_model = PROJECT_ROOT / "models" / "rynnbrain"
    requested_model = str(
        model_path or (local_model if (local_model / "config.json").exists() else models["model_id"])
    )
    torch.manual_seed(int(models["seed"]))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(models["seed"]))
        torch.cuda.reset_peak_memory_stats()
    processor = AutoProcessor.from_pretrained(requested_model)
    model = AutoModelForImageTextToText.from_pretrained(requested_model, dtype=torch.bfloat16)
    model.to(models["device"])
    model.eval()

    model_inputs = processor.apply_chat_template(
        conversation,
        add_generation_prompt=True,
        enable_thinking=bool(models["enable_thinking"]),
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
    ).to(models["device"])
    started_at = datetime.now(timezone.utc).isoformat()
    started = time.monotonic()
    with torch.inference_mode():
        output_ids = model.generate(
            **model_inputs,
            max_new_tokens=int(models["max_new_tokens"]),
            do_sample=bool(models["do_sample"]),
        )
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    latency = time.monotonic() - started
    output_ids = output_ids[:, model_inputs["input_ids"].size(1) :]
    raw_output = processor.decode(output_ids[0], skip_special_tokens=True).strip()
    (output_dir / "raw_output.txt").write_text(raw_output + "\n", encoding="utf-8")

    warnings: list[str] = []
    try:
        parsed = parse_rynnbrain(task, raw_output)
        parse_status = "success"
    except ValueError as exc:
        parsed = {}
        parse_status = "failed"
        warnings.append(str(exc))

    if parsed:
        parsed["spatial_semantics"] = {
            "coordinate_space": "normalized_image_2d",
            "coordinate_range": [0, 1000],
            "execution_ready": False,
            "depth_available": False,
            "collision_checked": False,
        }
        if parsed.get("contact_points"):
            parsed["spatial_semantics"]["orientation"] = "undirected_in_plane_axis_modulo_180_degrees"
        for key in ("affordances", "trajectories"):
            if parsed.get(key):
                frame_index = parsed[key][0].get("frame_index")
                if frame_index is not None and not 0 <= frame_index < len(media_paths):
                    warnings.append(
                        f"Predicted frame {frame_index} is outside sampled frame range 0-{len(media_paths) - 1}"
                    )
                    parse_status = "partial"

    result = ModelResult(
        run=RunInfo(
            model_id=models["model_id"],
            model_revision=downloaded_revision(PROJECT_ROOT, "rynnbrain", models.get("model_revision")),
            task=task,
            input_path=str(input_path),
            instruction=instruction,
            seed=int(models["seed"]),
            started_at_utc=started_at,
            latency_seconds=latency,
            peak_memory_mb=peak_cuda_memory_mb(),
            prompt=prompt,
            host=platform.node(),
            git_revision=git_revision(PROJECT_ROOT),
            framework_revision=models.get("source_revision"),
        ),
        raw_output=raw_output,
        parsed=parsed,
        parse_status=parse_status,
        warnings=warnings,
    )
    result.save(output_dir / "result.json")
    if parsed:
        frame_index = None
        for key in ("affordances", "trajectories"):
            if parsed.get(key):
                frame_index = parsed[key][0].get("frame_index")
        overlay_source = media_paths[-1]
        if frame_index is not None and 0 <= frame_index < len(media_paths):
            overlay_source = media_paths[frame_index]
        render_overlay(overlay_source, parsed, output_dir / "overlay.png")
    return result
