
# Direct-file execution and editable installs share one project root.
from pathlib import Path as _WamPath
import sys as _wam_sys
_wam_root = next(p for p in _WamPath(__file__).resolve().parents if (p / "pyproject.toml").is_file() and (p / "configs").is_dir())
_wam_sys.path.insert(0, str(_wam_root / "src"))
"""Prepare pinned official simulator sources/assets; never rent GPUs or install drivers.

Default: print the preparation plan. --execute downloads the small public USD
asset repository and verifies local files. This does NOT certify that Isaac Sim
can render on this host, or that a DreamZero server is running.
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = _wam_root
sys.path.insert(0, str(ROOT))
from wam.common.io import sha256, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a new output manifest; existing preparation evidence is preserved")
    lock = json.loads((ROOT / "configs/locks/dreamzero_sim.lock.json").read_text())
    repo = ROOT / "external/sim_evals"
    assets = repo / "assets"
    plan = {"status": "planned", "source": lock["sim_evals"], "assets": lock["assets"],
            "destination": str(assets), "simulator_smoke_passed": False,
            "policy_rollout_completed": False, "cloud_instance_created": False,
            "official_automatic_task_success": False}
    print(json.dumps(plan, ensure_ascii=False, indent=2))
    if not args.execute:
        return
    if not repo.exists():
        subprocess.run(["git", "clone", "--no-checkout", lock["sim_evals"]["url"], str(repo)], check=True)
        subprocess.run(["git", "-C", str(repo), "checkout", "--detach", lock["sim_evals"]["commit"]], check=True)
    actual = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
    if actual != lock["sim_evals"]["commit"]:
        raise RuntimeError("Existing sim-evals revision differs; it was not reset or overwritten")
    dirty = subprocess.check_output(["git", "-C", str(repo), "diff", "--name-only", "HEAD"], text=True).strip()
    if dirty:
        raise RuntimeError("Tracked sim-evals files have changes; review them before preparing the official baseline")
    from huggingface_hub import HfApi, snapshot_download
    spec = lock["assets"]
    info = HfApi().dataset_info(spec["repo_id"], revision=spec["revision"], files_metadata=True)
    # Refuse to overwrite changed, previously verified assets.
    manifest = assets / "lab_download_manifest.json"
    if manifest.exists():
        previous = json.loads(manifest.read_text())
        if previous["revision"] != spec["revision"]:
            raise RuntimeError("Existing assets are from another revision")
        for file in previous["files"]:
            path = assets / file["path"]
            if not path.is_file() or sha256(path) != file["sha256"]:
                raise RuntimeError(f"Previously recorded asset changed or is missing: {file['path']}")
    elif assets.exists() and any(assets.iterdir()):
        raise RuntimeError("Unverified existing assets; preserve/review before downloading")
    snapshot_download(**spec, local_dir=assets)
    records = []
    for file in info.siblings:
        path = assets / file.rfilename
        if not path.is_file() or (file.size is not None and path.stat().st_size != file.size):
            raise RuntimeError(f"Missing or incomplete asset: {file.rfilename}")
        records.append({"path": file.rfilename, "bytes": path.stat().st_size,
                        "sha256": sha256(path)})
    write_json(manifest, {**spec, "files": records})
    plan.update(status="sources_and_assets_prepared", files=records,
                downloaded_bytes=sum(f["bytes"] for f in records), upstream_commit=actual,
                remaining=["Isolated Python 3.11 / Isaac Lab 2.2 / Isaac Sim 5 environment",
                           "Local RTX camera/physics smoke test",
                           "Approved hosted API or separately approved paid 2-GPU policy server",
                           "Official client consecutive requests and recorded full rollout",
                           "Manual evidence-based task outcome, not timeout-as-success"])
    write_json(args.output, plan)
    print(args.output)


if __name__ == "__main__":
    main()
