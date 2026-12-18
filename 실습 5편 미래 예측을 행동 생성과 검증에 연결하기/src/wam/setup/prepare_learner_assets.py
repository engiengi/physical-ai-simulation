"""Download only the pinned assets used in the lesson's OpenWAM experiments."""
from pathlib import Path
import argparse
import json
import sys

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "pyproject.toml").is_file())
sys.path.insert(0, str(ROOT / "src"))
from wam.common.io import read_json, write_json


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("kind", choices=["libero", "attention"])
    p.add_argument("--execute", action="store_true")
    a = p.parse_args()
    if not a.execute:
        print(f"Plan: download pinned {a.kind} assets. Pass --execute to download.")
        return
    from huggingface_hub import snapshot_download, hf_hub_download
    if a.kind == "attention":
        source = ROOT / "configs/attention/checkpoint_provenance"
        records = sorted(source.glob("*.json"))
        if len(records) != 4:
            raise ValueError("Expected the four checked-in checkpoint provenance records")
        for path in records:
            record = read_json(path)
            target = ROOT / "checkpoints" / path.stem
            snapshot_download(record["repo_id"], revision=record["revision"], local_dir=target)
            write_json(target / "lab_download_manifest.json", record)
        return
    import pyarrow.parquet as pq
    from wam.datasets.prepare_openwam_libero import prepare
    repo = "OpenWAM/LIBERO"
    revision = "bcb2eaf1121ae4cbd324f8862807abce282500e8"
    root = ROOT / "data/raw/openwam_libero"
    manifest = root / "lab_download_manifest.json"
    if manifest.exists() and read_json(manifest)["revision"] != revision:
        raise ValueError("Existing data revision differs; preserve it and use a fresh workspace")
    snapshot_download(repo, repo_type="dataset", revision=revision, local_dir=root, allow_patterns=["meta/**"])
    info = read_json(root / "meta/info.json")
    rows = pq.read_table(root / "meta/episodes/chunk-000/file-000.parquet").to_pylist()
    row = next(r for r in rows if r["episode_index"] == 0)
    files = {info["data_path"].format(chunk_index=row["data/chunk_index"], file_index=row["data/file_index"])}
    for key in ("observation.images.image", "observation.images.image2"):
        prefix = f"videos/{key}"
        files.add(info["video_path"].format(video_key=key, chunk_index=row[prefix + "/chunk_index"],
                                            file_index=row[prefix + "/file_index"]))
    for name in sorted(files):
        hf_hub_download(repo, name, repo_type="dataset", revision=revision, local_dir=root)
    write_json(manifest, {"repo_id": repo, "revision": revision, "files": sorted(files)})
    prepare(root, [0], frame_ratio=.35)
    model = {"repo_id": "OpenWAM/OpenWAM-Alpha-Sim-LIBERO",
             "revision": "743b0e7a9073e2180abdb395eb017d977c62ce1a"}
    target = ROOT / "checkpoints/OpenWAM-Alpha-Sim-LIBERO"
    snapshot_download(model["repo_id"], revision=model["revision"], local_dir=target)
    write_json(target / "lab_download_manifest.json", model)


if __name__ == "__main__":
    main()
