"""Reproduce the pinned official Temporal Localization notebook via its HTTP API.

The first profile retains notebook defaults, including an unspecified sampling seed
and the default thinking behavior. This is distinct from the earlier fixed-RGB
comparison. Request JSON and unmodified API responses are retained for every call.
"""
from __future__ import annotations

from pathlib import Path as _RunPath
import sys as _run_sys
_run_sys.path.insert(0, str(next(p for p in _RunPath(__file__).resolve().parents if (p / "course_runs.py").is_file())))
from course_runs import new_output, latest_output


import argparse
import ast
import hashlib
import json
import re
import shutil
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

from cosmos_temporal_comparison import dump_json, validate_segments

COMMIT = "e7ad5e77eecd47acadf17db47d6eb56282a099cc"
BASE = f"https://raw.githubusercontent.com/NVIDIA/cosmos/{COMMIT}/cookbooks/cosmos3/reasoner"
IMAGE = "vllm/vllm-openai@sha256:db0bb920b0b54e82ea96a98659bbd21921f87d0dcfc86feffdafa2db3f08be55"


def extract_prompt(notebook: dict) -> tuple[str, str]:
    cells = ["".join(c.get("source", [])) for c in notebook["cells"]
             if c["cell_type"] == "code" and 'asset_url("temporal_localization_1.mp4")' in "".join(c.get("source", []))]
    if len(cells) != 1:
        raise ValueError(f"Expected exactly one temporal localization cell; found {len(cells)}")
    tree = ast.parse(cells[0])
    matches = [ast.literal_eval(node.value) for node in tree.body
               if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "prompt" for t in node.targets)]
    if len(matches) != 1 or not isinstance(matches[0], str):
        raise ValueError("Notebook prompt is not one literal string")
    return matches[0], cells[0]


def notebook_request(model: str, video_url: str, prompt: str) -> dict:
    return {"model": model, "messages": [{"role": "user", "content": [
        {"type": "video_url", "video_url": {"url": video_url}},
        {"type": "text", "text": prompt},
    ]}], "max_tokens": 4096,
        "media_io_kwargs": {"video": {"num_frames": -1, "fps": 4}}}


DIAGNOSTIC_PROFILES = (
    "common_sampling", "guide_prompt_only", "guide_system_only", "guide_presence_only",
    "guide_combined_same_video", "guide_as_written",
)


def diagnostic_request(request: dict, guide: str, profile: str, seed: int) -> dict:
    request = json.loads(json.dumps(request))
    request.update(temperature=0.7, top_p=0.8, top_k=20, repetition_penalty=1.0,
                   presence_penalty=0.0, seed=seed)
    section = guide.split("### Temporal Localization\n", 1)[1].split("Model Answer:", 1)[0]
    prompt = re.search(r"````text\n(.*?)\n````", section, re.DOTALL).group(1)
    if profile in {"guide_prompt_only", "guide_combined_same_video", "guide_as_written"}:
        request["messages"][-1]["content"][1]["text"] = prompt
    if profile in {"guide_system_only", "guide_combined_same_video", "guide_as_written"}:
        request["messages"].insert(0, {"role": "system", "content": "You are a helpful assistant."})
    if profile in {"guide_presence_only", "guide_combined_same_video", "guide_as_written"}:
        request["presence_penalty"] = 1.5
    if profile == "guide_as_written":
        request.pop("media_io_kwargs")
        request["mm_processor_kwargs"] = {"fps": 4, "do_sample_frames": True}
    return request


def prepare(root: Path, previous_config: Path, video: Path) -> None:
    root = new_output(root)
    provenance = root / "provenance"
    provenance.mkdir()
    for name in ("run_with_vllm.ipynb", "reasoner_prompt_guide.md"):
        with urllib.request.urlopen(f"{BASE}/{name}", timeout=60) as response:
            (provenance / name).write_bytes(response.read())
    config = json.loads(previous_config.read_text())
    actual = hashlib.sha256(video.read_bytes()).hexdigest()
    if actual != config["source_sha256"]:
        raise ValueError("Source video checksum mismatch")
    original = root / "inputs/input_video/temporal_localization_1.mp4"
    original.parent.mkdir(parents=True)
    shutil.copy2(video, original)
    prompt, cell = extract_prompt(json.loads((provenance / "run_with_vllm.ipynb").read_text()))
    (provenance / "temporal_localization_cell.py").write_text(cell)
    (provenance / "prompt.txt").write_text(prompt)
    dump_json(root / "experiment_config.json", {
        "schema_version": 1, "official_repository_commit": COMMIT,
        "notebook_url": f"{BASE}/run_with_vllm.ipynb", "container_image": IMAGE,
        "models": config["models"], "source_sha256": actual,
        "source_url": config["source_url"], "prompt": prompt,
        "source_duration_seconds": 563 / 30,
        "baseline_request": notebook_request("MODEL_FROM_API", "VIDEO_URL", prompt),
        "baseline_repetitions": 3,
        "baseline_seed": "unspecified (notebook default; not independent seeded trials)",
        "reference_caveat": "Prompt Guide has five reference segments; notebook cell has no saved execution output. Segment count is not accuracy.",
        "operational_pins": ["container digest", "model revisions", "local byte-identical model/video paths", "localhost API binding"],
    })
    dump_json(root / "status.json", {"phase": "prepared", "created_at": datetime.now(timezone.utc).isoformat()})


def http_json(url: str, data: dict | None = None) -> dict:
    payload = json.dumps(data).encode() if data is not None else None
    request = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=1800) as response:
        return json.load(response)


def run(root: Path, model: str, api: str, profile: str, repetitions: int) -> None:
    root=latest_output(root)
    profile_root=new_output(root/model/profile)
    config = json.loads((root / "experiment_config.json").read_text())
    models = http_json(f"{api}/models")
    model_id = models["data"][0]["id"]
    if model_id != config["models"][model]["model_id"]:
        raise ValueError(f"Unexpected served model {model_id}")
    video_url = (root / "inputs/input_video/temporal_localization_1.mp4").resolve().as_uri()
    request = notebook_request(model_id, video_url, config["prompt"])
    if profile not in {"notebook_defaults", "notebook_gpu80", *DIAGNOSTIC_PROFILES}:
        raise ValueError("Diagnostic profiles must be explicitly implemented and recorded")
    for repetition in range(repetitions):
        call_request = request
        if profile in DIAGNOSTIC_PROFILES:
            call_request = diagnostic_request(request, (root / "provenance/reasoner_prompt_guide.md").read_text(), profile, repetition)
        target = profile_root / f"repeat_{repetition}"
        target.mkdir(parents=True, exist_ok=False)
        dump_json(target / "request.json", call_request)
        dump_json(target / "models.json", models)
        started = datetime.now(timezone.utc).isoformat()
        before = time.monotonic()
        try:
            response = http_json(f"{api}/chat/completions", call_request)
        except Exception as exc:
            body = exc.read().decode(errors="replace") if isinstance(exc, urllib.error.HTTPError) else None
            dump_json(target / "error.json", {"type": type(exc).__name__, "error": str(exc), "body": body, "started_at": started})
            raise
        elapsed = time.monotonic() - before
        dump_json(target / "response.json", response)
        choice = response["choices"][0]
        raw = choice["message"].get("content") or ""
        (target / "raw_output.txt").write_text(raw)
        checked = validate_segments(raw, config["source_duration_seconds"])
        answer = raw.rsplit("</think>", 1)[-1].strip() if "</think>" in raw else raw
        answer_checked = validate_segments(answer, config["source_duration_seconds"])
        (target / "answer_view.txt").write_text(answer)
        result = {"model": model, "profile": profile, "repetition": repetition,
                  "requested_seed": call_request.get("seed"), "started_at": started, "latency_seconds": elapsed,
                  "usage": response.get("usage"), "finish_reason": choice.get("finish_reason"),
                  "format": checked, "segment_count": len(checked["segments"]),
                  "answer_format": answer_checked,
                  "answer_segment_count": len(answer_checked["segments"]),
                  "answer_view_transform": "take text after final closed </think> tag" if "</think>" in raw else "none",
                  "response_id": response.get("id")}
        dump_json(target / "result.json", result)
        print(json.dumps(result, ensure_ascii=False), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("--output", type=Path, required=True)
    prep.add_argument("--previous-config", type=Path, required=True)
    prep.add_argument("--video", type=Path, required=True)
    inference = sub.add_parser("run")
    inference.add_argument("--output", type=Path, required=True)
    inference.add_argument("--model", choices=["edge", "super"], required=True)
    inference.add_argument("--api", default="http://127.0.0.1:8001/v1")
    inference.add_argument("--profile", default="notebook_defaults")
    inference.add_argument("--repetitions", type=int, default=3)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.output, args.previous_config, args.video)
    else:
        run(args.output, args.model, args.api, args.profile, args.repetitions)


if __name__ == "__main__":
    main()
