"""Deterministic, pre-outcome selection of official LIBERO-plus variants.

No model, simulator, or custom object relocation is involved in selection.
The full manifest is frozen before rollouts and shared by all action lengths.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path


def digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def bddl_path(root: Path, suite: str, name: str) -> Path:
    # Camera/robot/noise variants are virtual paths interpreted by ControlEnv.
    return root / "bddl_files" / suite / (name.split("_view_")[0] + ".bddl")


def instruction(path: Path) -> str:
    text = path.read_text()
    match = re.search(r"\(:language\s+([^)]*)\)", text, re.S)
    if match is None:
        raise ValueError(f"No BDDL language instruction: {path}")
    return " ".join(match.group(1).split()).strip('"')


def build_manifest(config: dict, root: Path) -> dict:
    classification = root / "benchmark/task_classification.json"
    entries = json.loads(classification.read_text())[config["suite"]]
    rows = []
    seed = int(config["selection_seed"])
    for object_id, obj in enumerate(config["objects"]):
        base = f"pick_up_the_{obj}_and_place_it_in_the_basket"
        base_path = bddl_path(root, config["suite"], base)
        base_prompt = instruction(base_path)
        for slot, init_index in enumerate(config["baseline_initial_states"]):
            rows.append({
                "case_id": f"object{object_id:02d}_original_{slot}",
                "base_task": base, "object": obj, "category": "Original",
                "task_name": base, "init_state_index": int(init_index),
                "seed": seed + object_id * 100 + slot, "instruction": base_prompt,
                "bddl_sha256": file_sha256(base_path), "difficulty_level": None,
            })
        for category_id, category in enumerate(config["categories"]):
            pool = [e for e in entries if e["category"] == category and e["name"].startswith(base + "_")]
            k = int(config["variants_per_task_category"])
            if len(pool) < k:
                raise ValueError(f"Insufficient variants: {obj}, {category}")
            # Hash ranking is independent of outcome, order, and Python RNG version.
            chosen = sorted(pool, key=lambda e: digest([seed, e["name"]]))[:k]
            for slot, entry in enumerate(chosen):
                path = bddl_path(root, config["suite"], entry["name"])
                prompt = instruction(path)
                if category != "Language Instructions" and prompt.casefold() != base_prompt.casefold():
                    raise ValueError(f"Unexpected instruction change: {entry['name']}")
                source_prompt = prompt
                if category != "Language Instructions":
                    prompt = base_prompt
                rows.append({
                    "case_id": f"object{object_id:02d}_category{category_id}_{slot}",
                    "base_task": base, "object": obj, "category": category,
                    "task_name": entry["name"], "classification_id": entry["id"],
                    "difficulty_level": entry["difficulty_level"],
                    # New-object layouts have one official state. Use index 0
                    # for every variant, never fabricate a replacement layout.
                    "init_state_index": 0, "seed": seed + object_id * 100 + slot,
                    "instruction": prompt, "bddl_instruction": source_prompt,
                    "bddl_sha256": file_sha256(path),
                })
    result = {
        "schema_version": 1, "config": config,
        "selection": "SHA256(seed, exact task name), lowest hashes within each object/category",
        "scope": "Official Object variants, selected subset; not full LIBERO-plus benchmark",
        "classification_sha256": file_sha256(classification),
        "case_count": len(rows), "rollout_count": len(rows) * len(config["n_action_steps"]),
        "cases": rows,
    }
    result["manifest_sha256"] = digest(result)
    return result


def validate_manifest(manifest: dict) -> None:
    content = {k: v for k, v in manifest.items() if k != "manifest_sha256"}
    if digest(content) != manifest["manifest_sha256"]:
        raise ValueError("Manifest was changed after selection")
    ids = [c["case_id"] for c in manifest["cases"]]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate case IDs")


def write_once(path: Path, content: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if json.loads(path.read_text()) != content:
            raise ValueError(f"Refusing to overwrite a different experiment: {path}")
        return
    with path.open("x") as stream:
        json.dump(content, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
