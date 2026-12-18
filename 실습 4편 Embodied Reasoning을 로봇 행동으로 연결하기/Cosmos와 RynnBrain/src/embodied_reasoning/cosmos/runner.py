from __future__ import annotations

import platform
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from embodied_reasoning.common.config import PROJECT_ROOT, load_yaml, project_path, render_prompt
from embodied_reasoning.common.io import write_json
from embodied_reasoning.common.parsing import (
    extract_json_object,
    parse_plausibility_choice,
    parse_temporal_segments,
)
from embodied_reasoning.common.runtime import (
    downloaded_revision,
    git_revision,
    gpu_inventory,
    require_huggingface_auth,
)
from embodied_reasoning.common.schema import ModelResult, RunInfo
from embodied_reasoning.common.video import probe_video
from embodied_reasoning.common.visualization import render_timeline


def run_cosmos(
    *,
    task: str,
    vision_path: str | Path,
    instruction: str,
    output_dir: str | Path,
    models_config: str | Path = "configs/models.yaml",
    prompts_config: str | Path = "configs/prompts_extended.yaml",
    python_executable: str | Path | None = None,
    checkpoint_path: str | Path | None = None,
    prompt_override: str | None = None,
    parse_mode: str = "object",
    video_fps: float | None = None,
) -> ModelResult:
    models = load_yaml(models_config)["cosmos"]
    prompts = load_yaml(prompts_config)["cosmos"]
    if task not in prompts and prompt_override is None:
        raise ValueError(f"Unknown Cosmos task: {task}")
    prompt = prompt_override or render_prompt(prompts[task], instruction)
    vision_path = Path(vision_path).resolve()
    if not vision_path.exists():
        raise FileNotFoundError(vision_path)
    output_dir = Path(output_dir).resolve()
    native_dir = output_dir / "native"
    native_dir.mkdir(parents=True, exist_ok=True)

    sample_file = output_dir / "cosmos_input.json"
    sample = {
        "model_mode": "reasoner",
        "prompt": prompt,
        "vision_path": str(vision_path),
        "video_fps": float(video_fps if video_fps is not None else models["video_fps"]),
    }
    write_json(sample_file, sample)
    write_json(
        output_dir / "inference_profile.json",
        {
            "schema_version": 1,
            "parse_mode": parse_mode,
            "video_fps": sample["video_fps"],
            "prompt_guide_sampling_reference": models.get("official_prompt_guide_sampling_reference"),
            "sampling_note": models.get("sampling_note"),
        },
    )

    python_path = project_path(python_executable or models["python"])
    framework_dir = project_path(models["framework_dir"])
    local_checkpoint = PROJECT_ROOT / "models" / "cosmos"
    checkpoint = str(
        checkpoint_path
        or (local_checkpoint if (local_checkpoint / "config.json").exists() else models["checkpoint_alias"])
    )
    if not (local_checkpoint / "config.json").exists() and checkpoint_path is None:
        require_huggingface_auth(models["model_id"])
    command = [
        str(python_path),
        str(PROJECT_ROOT / "environment" / "cosmos_entry.py"),
        "-m",
        "cosmos_framework.scripts.inference",
        "--parallelism-preset=latency",
        "-i",
        str(sample_file),
        "-o",
        str(native_dir),
        "--checkpoint-path",
        checkpoint,
        f"--seed={int(models['seed'])}",
    ]
    if models.get("no_guardrails", False):
        command.append("--no-guardrails")

    started_at = datetime.now(timezone.utc).isoformat()
    started = time.monotonic()
    peak_memory = None
    console_path = output_dir / "console.log"
    with console_path.open("w", encoding="utf-8") as console:
        process = subprocess.Popen(
            command,
            cwd=framework_dir,
            stdout=console,
            stderr=subprocess.STDOUT,
            text=True,
        )
        while process.poll() is None:
            for gpu in gpu_inventory():
                try:
                    used = float(gpu["memory_used_mb"])
                except (KeyError, ValueError):
                    continue
                peak_memory = used if peak_memory is None else max(peak_memory, used)
            time.sleep(0.25)
        return_code = process.wait()
    latency = time.monotonic() - started
    if return_code != 0:
        raise RuntimeError(f"Cosmos inference failed ({return_code}); see {console_path}")

    candidates = sorted(native_dir.rglob("reasoner_text.txt"), key=lambda item: item.stat().st_mtime)
    if not candidates:
        raise RuntimeError(f"Cosmos did not produce reasoner_text.txt under {native_dir}")
    raw_output = candidates[-1].read_text(encoding="utf-8").strip()
    (output_dir / "raw_output.txt").write_text(raw_output + "\n", encoding="utf-8")
    warnings: list[str] = []
    try:
        if parse_mode == "object":
            parsed = extract_json_object(raw_output)
            parse_status = "success"
        elif parse_mode == "temporal_segments":
            duration = probe_video(vision_path)["duration_seconds"]
            parsed = parse_temporal_segments(raw_output, float(duration))
            if parsed.get("parser_repairs"):
                parse_status = "partial"
                warnings.extend(parsed["parser_repairs"])
            else:
                parse_status = "success"
        elif parse_mode == "plausibility_choice":
            parsed = parse_plausibility_choice(raw_output)
            parse_status = "success"
        elif parse_mode == "none":
            parsed = {}
            parse_status = "not_applicable"
        else:
            raise ValueError(f"Unknown Cosmos parse mode: {parse_mode}")
    except ValueError as exc:
        parsed = {}
        parse_status = "failed"
        warnings.append(str(exc))

    result = ModelResult(
        run=RunInfo(
            model_id=models["model_id"],
            model_revision=downloaded_revision(PROJECT_ROOT, "cosmos", models.get("model_revision")),
            task=task,
            input_path=str(vision_path),
            instruction=instruction,
            seed=int(models["seed"]),
            started_at_utc=started_at,
            latency_seconds=latency,
            peak_memory_mb=peak_memory,
            prompt=prompt,
            host=platform.node(),
            git_revision=git_revision(PROJECT_ROOT),
            framework_revision=models.get("framework_revision"),
        ),
        raw_output=raw_output,
        parsed=parsed,
        parse_status=parse_status,
        warnings=warnings,
    )
    result.save(output_dir / "result.json")
    if parsed.get("segments"):
        render_timeline(
            parsed["segments"],
            float(parsed["video_duration_seconds"]),
            output_dir / "timeline.png",
        )
    write_json(output_dir / "command.json", {"command": command})
    return result
