from __future__ import annotations

import argparse
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import _bootstrap  # noqa: F401
_bootstrap.PROJECT_ROOT
from embodied_reasoning.common.config import PROJECT_ROOT, load_yaml
from embodied_reasoning.common.io import read_json, write_json
from embodied_reasoning.common.runtime import require_huggingface_auth


def ensure_checkout(name: str, spec: dict, destination: Path) -> dict:
    if not (destination / ".git").exists():
        destination.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", spec["repo"], str(destination)], check=True)
    subprocess.run(["git", "-C", str(destination), "fetch", "origin", spec["revision"]], check=True)
    subprocess.run(["git", "-C", str(destination), "checkout", "--detach", spec["revision"]], check=True)
    resolved = subprocess.run(
        ["git", "-C", str(destination), "rev-parse", "HEAD"], check=True, capture_output=True, text=True
    ).stdout.strip()
    return {
        "name": name,
        "kind": "git",
        "repo": spec["repo"],
        "requested_revision": spec["revision"],
        "resolved_revision": resolved,
        "path": str(destination),
    }


def snapshot(name: str, spec: dict, destination: Path) -> dict:
    from huggingface_hub import HfApi, snapshot_download

    api = HfApi()
    info = api.model_info(spec["repo_id"], revision=spec.get("revision", "main"))
    path = Path(
        snapshot_download(
            repo_id=spec["repo_id"],
            revision=info.sha,
            allow_patterns=spec.get("allow_patterns"),
            local_dir=destination,
        )
    )
    revision_file = path / ".cache" / "huggingface" / "download"
    return {
        "name": name,
        "kind": "huggingface_model",
        "repo_id": spec["repo_id"],
        "requested_revision": spec.get("revision", "main"),
        "resolved_revision": info.sha,
        "path": str(path),
        "download_metadata_path": str(revision_file),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Download pinned official sources and models.")
    parser.add_argument("--sources", action="store_true", help="Clone official source repositories.")
    parser.add_argument(
        "--source",
        choices=["cosmos_framework", "rynnbrain"],
        action="append",
        default=[],
        help="Clone only the selected official source; repeat for multiple sources.",
    )
    parser.add_argument("--model", choices=["cosmos", "rynnbrain"], action="append", default=[])
    args = parser.parse_args()
    if not args.sources and not args.source and not args.model:
        parser.error("Select --sources, --source, or --model")
    config = load_yaml("configs/data_sources.yaml")
    records = []
    source_names = list(config["official_sources"]) if args.sources else args.source
    if source_names:
        for name in source_names:
            spec = config["official_sources"][name]
            records.append(ensure_checkout(name, spec, PROJECT_ROOT / spec["destination"]))
    for name in args.model:
        if name == "cosmos":
            require_huggingface_auth(config["models"][name]["repo_id"])
        records.append(
            snapshot(name, config["models"][name], PROJECT_ROOT / "models" / name)
        )
    destination = PROJECT_ROOT / "outputs" / "downloads" / "download_manifest.json"
    previous = read_json(destination).get("artifacts", []) if destination.exists() else []
    updated_names = {record["name"] for record in records}
    artifacts = [record for record in previous if record.get("name") not in updated_names] + records
    manifest = {
        "schema_version": 1,
        "downloaded_at_utc": datetime.now(timezone.utc).isoformat(),
        "artifacts": artifacts,
    }
    write_json(destination, manifest)
    print(f"Saved: {destination}")


if __name__ == "__main__":
    main()
