
# Direct-file execution and editable installs share one project root.
from pathlib import Path as _WamPath
import sys as _wam_sys
_wam_root = next(p for p in _WamPath(__file__).resolve().parents if (p / "pyproject.toml").is_file() and (p / "configs").is_dir())
_wam_sys.path.insert(0, str(_wam_root / "src"))
"""Prepare one different-task DROID observation before renting cloud GPUs.

Download exact files, not the very large repository's complete file listing.
Original camera MP4s remain unchanged. Recorded continuation is not model input.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from wam.common.io import ROOT, read_json, sha256, write_json
from wam.datasets.load_droid_episode import extract

REPO = "GEAR-Dreams/DreamZero-DROID-Data"
REVISION = "2abc197ca7f14f53a6bf464bf80018ce998f18cc"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frame", type=int, default=40)
    args = parser.parse_args()
    from huggingface_hub import hf_hub_download
    root = ROOT / "data/raw/droid_ring_source"
    files = ["meta/info.json", "meta/tasks.jsonl", "data/chunk-000/episode_000000.parquet"]
    files += [f"videos/chunk-000/observation.images.{camera}/episode_000000.mp4"
              for camera in ("exterior_image_1_left", "exterior_image_2_left", "wrist_image_left")]

    def download(name):
        path = hf_hub_download(REPO, name, repo_type="dataset", revision=REVISION,
                               local_dir=root, token=False)
        print(f"Ready: {name}", flush=True)
        return {"path": name, "bytes": Path(path).stat().st_size, "sha256": sha256(path)}

    with ThreadPoolExecutor(max_workers=4) as pool:
        records = list(pool.map(download, files))
    write_json(root / "lab_download_manifest.json", {
        "repo_id": REPO, "revision": REVISION, "files": records,
        "episode": 0, "role": "Official training-source example, not held-out evaluation"})
    output = ROOT / f"data/prepared/droid_episode_0_frame{args.frame}"
    if not output.exists():
        extract(root, 0, args.frame, output)
    observation = read_json(output / "observation.json")
    if observation["source"]["frame"] != args.frame or observation["source"]["episode"] != 0:
        raise ValueError("Existing observation does not match the requested source")
    print(observation["instruction"], flush=True)
    print(output / "observation.json", flush=True)


if __name__ == "__main__":
    main()
