
# Direct-file execution and editable installs share one project root.
from pathlib import Path as _WamPath
import sys as _wam_sys
_wam_root = next(p for p in _WamPath(__file__).resolve().parents if (p / "pyproject.toml").is_file() and (p / "configs").is_dir())
_wam_sys.path.insert(0, str(_wam_root / "src"))
"""Download official assets only when --execute is supplied; resolved HF SHA is recorded."""
import argparse
import subprocess
import sys
from pathlib import Path

from wam.common.io import ROOT, write_json

ASSETS = {
    "dreamzero": ("GEAR-Dreams/DreamZero-DROID", "model", "checkpoints/DreamZero-DROID", None),
    "tau0": ("sii-research/tau-0-wm", "model", "checkpoints/tau-0-wm", None),
    "wan22": ("Wan-AI/Wan2.2-TI2V-5B", "model", "checkpoints/Wan2.2-TI2V-5B",
              ["Wan2.2_VAE.pth", "models_t5_umt5-xxl-enc-bf16.pth", "google/*"]),
    "droid": ("GEAR-Dreams/DreamZero-DROID-Data", "dataset", "data/raw/droid_lerobot", None),
    "openwam_libero": ("OpenWAM/OpenWAM-Alpha-Sim-LIBERO", "model", "checkpoints/OpenWAM-Alpha-Sim-LIBERO", None),
}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("asset", choices=list(ASSETS) + ["openwam_official"])
    p.add_argument("--revision", default="main")
    p.add_argument("--episode", type=int, help="DROID v2: metadata and only this episode's parquet/videos")
    p.add_argument("--execute", action="store_true")
    p.add_argument("--skip-tensorrt", action="store_true", help="DreamZero Hopper: omit optional GB200 TensorRT engines")
    p.add_argument("--official-script", choices=["video_backbone", "benchmark_data", "openwam_checkpoints"], default="openwam_checkpoints")
    a, extra = p.parse_known_args()
    if a.asset == "openwam_official":
        repo = ROOT / "external/openwam"
        args = [sys.executable, str(repo / f"scripts/download_assets/download_{a.official_script}.py")] + extra
        print(args)
        if a.execute:
            subprocess.run(args, cwd=repo, check=True)
        return
    if extra:
        p.error(f"Unexpected arguments: {extra}")
    repo, kind, dest, patterns = ASSETS[a.asset]
    if a.skip_tensorrt and a.asset != "dreamzero":
        p.error("--skip-tensorrt applies only to DreamZero")
    ignore_patterns = ["tensorrt/*"] if a.skip_tensorrt else None
    if a.episode is not None:
        if a.asset != "droid" or a.episode < 0:
            p.error("--episode only supports nonnegative DROID v2 episode IDs")
        patterns = ["meta/*", f"data/*/episode_{a.episode:06d}.parquet", f"videos/*/*/episode_{a.episode:06d}.mp4"]
    print(f"{repo}@{a.revision} -> {ROOT / dest}; patterns={patterns or 'all'}")
    if not a.execute:
        return
    from huggingface_hub import HfApi, snapshot_download
    info = HfApi().repo_info(repo, repo_type=kind, revision=a.revision)
    path = snapshot_download(repo, repo_type=kind, revision=info.sha, local_dir=ROOT / dest,
                             allow_patterns=patterns, ignore_patterns=ignore_patterns)
    write_json(Path(path) / "lab_download_manifest.json", {"repo_id": repo, "repo_type": kind,
               "revision": info.sha, "allow_patterns": patterns, "ignore_patterns": ignore_patterns})


if __name__ == "__main__":
    main()
