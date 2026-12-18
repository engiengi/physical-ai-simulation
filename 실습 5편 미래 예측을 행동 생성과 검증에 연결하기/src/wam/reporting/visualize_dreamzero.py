
# Direct-file execution and editable installs share one project root.
from pathlib import Path as _WamPath
import sys as _wam_sys
_wam_root = next(p for p in _WamPath(__file__).resolve().parents if (p / "pyproject.toml").is_file() and (p / "configs").is_dir())
_wam_sys.path.insert(0, str(_wam_root / "src"))
import argparse
from pathlib import Path
from wam.common.video_utils import read_frame, triptych

if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Current | predicted future | recorded future presentation")
    p.add_argument("--current", type=Path, required=True)
    p.add_argument("--predicted", type=Path)
    p.add_argument("--actual", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--fps", type=float, default=8)
    a = p.parse_args()
    triptych(read_frame(a.current), a.predicted, a.actual, a.output, a.fps)
