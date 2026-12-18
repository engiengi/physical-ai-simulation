
from pathlib import Path as _RunPath
import sys as _run_sys
_run_sys.path.insert(0, str(next(p for p in _RunPath(__file__).resolve().parents if (p / "course_runs.py").is_file())))
from course_runs import new_output, latest_output


# Direct-file execution and editable installs share one project root.
from pathlib import Path as _WamPath
import sys as _wam_sys
_wam_root = next(p for p in _WamPath(__file__).resolve().parents if (p / "pyproject.toml").is_file() and (p / "configs").is_dir())
_wam_sys.path.insert(0, str(_wam_root / "src"))
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from wam.common.io import read_json
from wam.common.video_utils import read_frame


@dataclass
class Observation:
    instruction: str
    cameras: dict
    state: np.ndarray
    state_layout: str
    extra: dict
    manifest: dict
    source: Path


def finite_vector(value, name, size=None):
    x = np.asarray(value, dtype=np.float32)
    if x.ndim != 1 or not len(x) or not np.isfinite(x).all() or (size is not None and len(x) != size):
        raise ValueError(f"{name}: expected finite vector, size={size}; got {x.shape}")
    return x


def load_observation(path):
    path = latest_output(path)
    data = read_json(path)
    if data.get("schema_version") != 1 or not isinstance(data.get("instruction"), str) or not data["instruction"].strip():
        raise ValueError("Observation requires schema_version=1 and nonempty instruction")
    cameras = {}
    for name, spec in data["cameras"].items():
        spec = {"path": spec} if isinstance(spec, str) else spec
        cameras[name] = read_frame(path.parent / spec["path"], int(spec.get("frame", 0)), spec.get("timestamp"))
    if not cameras:
        raise ValueError("At least one camera is required")
    state = finite_vector(data["state"], "state")
    return Observation(data["instruction"], cameras, state, data["state_layout"], data.get("extra", {}), data, path)
