
# Direct-file execution and editable installs share one project root.
from pathlib import Path as _WamPath
import sys as _wam_sys
_wam_root = next(p for p in _WamPath(__file__).resolve().parents if (p / "pyproject.toml").is_file() and (p / "configs").is_dir())
_wam_sys.path.insert(0, str(_wam_root / "src"))
"""Validate D3's real outputs and summarize sampled GPU usage for the manuscript."""
import csv
from pathlib import Path
import numpy as np
from wam.common.io import ROOT, read_json, sha256, write_json


def main():
    folder = ROOT / "outputs/runs/D3_dreamzero_blue_ring"
    runtime = ROOT / "outputs/runs/D3_runtime"
    result = read_json(folder / "result.json")
    source = read_json(folder / "input/source_observation.json")
    actions = np.load(folder / "actions.npy", allow_pickle=False)
    checks = {
        "real_completed": result["status"] == "completed" and not result.get("synthetic"),
        "different_task_episode_0": source["source"]["episode"] == 0,
        "preselected_frame_40": source["source"]["frame"] == 40,
        "state_14d_finite": np.asarray(source["state"]).shape == (14,) and bool(np.isfinite(source["state"]).all()),
        "actions_24x8_finite": actions.shape == (24, 8) and bool(np.isfinite(actions).all()),
        "one_generated_video": len(result["result_videos"]) == 1,
        "no_claimed_measured_success": result.get("success") is None,
    }
    originals = [item for item in result["original_media"] if item["saved_path"].startswith("input_video/")]
    checks["three_original_videos"] = len(originals) == 3
    mapping = {"exterior_1": "exterior_image_1_left", "exterior_2": "exterior_image_2_left", "wrist": "wrist_image_left"}
    for item in originals:
        original = ROOT / "data/raw/droid_ring_source/videos/chunk-000" / f"observation.images.{mapping[item['view']]}" / "episode_000000.mp4"
        checks[f"unchanged_original_{item['view']}"] = sha256(folder / item["saved_path"]) == sha256(original) == item["sha256"]
    peaks = {}
    with (runtime / "gpu_samples.csv").open() as file:
        for raw in csv.DictReader(file):
            row = {key.strip(): value.strip() for key, value in raw.items()}
            index = row["index"]
            memory = int(row["memory.used [MiB]"].split()[0])
            peaks[index] = max(peaks.get(index, 0), memory)
    write_json(runtime / "experiment_validation.json", {
        "passed": all(checks.values()), "checks": checks,
        "sampled_gpu_peak_memory_mib": peaks,
        "gpu_sampling_note": "nvidia-smi every two seconds; not continuous peak or PyTorch allocator peak",
        "client_response_seconds": result["latency_seconds"],
        "timing_note": "Cold first request may include compilation. Reset video decoding/saving excluded.",
        "measured_task_success": None})
    if not all(checks.values()):
        raise ValueError(f"D3 validation failed: {checks}")
    print({"passed": True, "sampled_gpu_peak_memory_mib": peaks,
           "client_response_seconds": result["latency_seconds"]})


if __name__ == "__main__":
    main()
