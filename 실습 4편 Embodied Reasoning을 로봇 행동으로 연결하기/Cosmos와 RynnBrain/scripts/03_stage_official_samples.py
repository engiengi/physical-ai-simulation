from __future__ import annotations

import argparse
import hashlib
import shutil
import urllib.request
from pathlib import Path

import _bootstrap  # noqa: F401

_bootstrap.PROJECT_ROOT
from embodied_reasoning.common.config import PROJECT_ROOT, load_yaml
from embodied_reasoning.common.io import read_json, write_json
from embodied_reasoning.common.runtime import git_revision
from embodied_reasoning.common.video import probe_video


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def copy_example(source: Path, destination: Path) -> list[dict[str, str | int]]:
    if not source.exists():
        raise FileNotFoundError(f"Official sample is missing: {source}")
    if source.is_file():
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
        return [
            {
                "path": str(destination.resolve()),
                "sha256": sha256(destination),
                "bytes": destination.stat().st_size,
            }
        ]

    if destination.exists():
        shutil.rmtree(destination)
    shutil.copytree(source, destination)
    records = []
    for path in sorted(item for item in destination.rglob("*") if item.is_file()):
        records.append({"path": str(path.resolve()), "sha256": sha256(path), "bytes": path.stat().st_size})
    if not records:
        raise ValueError(f"Official frame directory is empty: {source}")
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage pinned official media and record provenance.")
    parser.add_argument("--models", nargs="+", choices=["cosmos", "rynnbrain"], default=["cosmos", "rynnbrain"])
    args = parser.parse_args()
    examples = load_yaml("configs/official_examples.yaml")
    destination_root = PROJECT_ROOT / "data" / "official"
    records = []
    if "cosmos" in args.models:
        cosmos_source = examples["sources"]["cosmos"]
        for example in examples["cosmos"]:
            destination = destination_root / example["media"]
            destination.parent.mkdir(parents=True, exist_ok=True)
            url = (
                "https://raw.githubusercontent.com/NVIDIA/cosmos/"
                f"{cosmos_source['revision']}/{example['source_path']}"
            )
            if not destination.exists():
                urllib.request.urlretrieve(url, destination)
            video_metadata = probe_video(destination)
            records.append(
                {
                    "model": "cosmos",
                    "task": example["task"],
                    "source": url,
                    "source_revision": cosmos_source["revision"],
                    "destination": str(destination.resolve()),
                    "video": video_metadata,
                    "files": [
                        {
                            "path": str(destination.resolve()),
                            "sha256": sha256(destination),
                            "bytes": destination.stat().st_size,
                        }
                    ],
                }
            )

    if "rynnbrain" in args.models:
        source_root = PROJECT_ROOT / examples["sources"]["rynnbrain"]["local_checkout"]
        if not (source_root / ".git").exists():
            raise SystemExit(f"Run scripts/01_download_assets.py --sources first; missing {source_root}")
        for example in examples["rynnbrain"]:
            source = source_root / example["source_path"]
            destination = destination_root / example["media"]
            files = copy_example(source, destination)
            records.append(
                {
                    "model": "rynnbrain",
                    "task": example["task"],
                    "source": str(source.resolve()),
                    "source_revision": git_revision(source_root),
                    "destination": str(destination.resolve()),
                    "files": files,
                }
            )
    manifest_path = destination_root / "manifest.json"
    previous = read_json(manifest_path).get("examples", []) if manifest_path.exists() else []
    selected_models = set(args.models)
    merged = [record for record in previous if record.get("model") not in selected_models] + records
    manifest = {
        "schema_version": 2,
        "official_examples_config": "configs/official_examples.yaml",
        "examples": merged,
    }
    write_json(manifest_path, manifest)
    print(f"Staged {len(records)} official examples in {destination_root}")


if __name__ == "__main__":
    main()
