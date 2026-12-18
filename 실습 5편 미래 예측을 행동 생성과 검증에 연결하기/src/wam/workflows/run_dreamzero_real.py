
# Direct-file execution and editable installs share one project root.
from pathlib import Path as _WamPath
import sys as _wam_sys
_wam_root = next(p for p in _WamPath(__file__).resolve().parents if (p / "pyproject.toml").is_file() and (p / "configs").is_dir())
_wam_sys.path.insert(0, str(_wam_root / "src"))
"""Two real DROID observations; wait for deployment without retrying inference."""
import argparse
import shutil
import socket
import sys
import time
from pathlib import Path

ROOT = _wam_root
sys.path.insert(0, str(ROOT))
from wam.common.runner import run
from wam.common.io import write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact-root", type=Path, required=True)
    parser.add_argument("--port", type=int, default=5000)
    parser.add_argument("--ready-timeout", type=float, default=1200)
    args = parser.parse_args()
    deadline = time.monotonic() + args.ready_timeout
    while True:
        try:
            with socket.create_connection(("127.0.0.1", args.port), timeout=2):
                break
        except OSError:
            if time.monotonic() >= deadline:
                raise TimeoutError("Model server did not become ready")
            time.sleep(5)
    examples = [("D1_dreamzero_toaster_initial", "droid_episode_12"),
                ("D2_dreamzero_toaster_midtask", "droid_episode_12_frame80")]
    for name, data in examples:
        source = ROOT / "data/prepared" / data
        folder = run("dreamzero", source / "observation.json", ROOT / "configs/models/dreamzero.yaml",
                     ROOT / "outputs/runs" / name, url=f"ws://127.0.0.1:{args.port}",
                     artifact_root=args.artifact_root, timeout=1200)
        actual = folder / "recorded_continuation"
        actual.mkdir()
        for video in source.glob("actual_future_*.mp4"):
            shutil.copy2(video, actual / video.name)
        write_json(actual / "README.json", {"role": "Recorded trajectory continuation, NOT ground truth for the generated action",
                  "source_observation": str(source / "observation.json")})
        print(folder, flush=True)


if __name__ == "__main__":
    main()
