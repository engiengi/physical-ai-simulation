
# Direct-file execution and editable installs share one project root.
from pathlib import Path as _WamPath
import sys as _wam_sys
_wam_root = next(p for p in _WamPath(__file__).resolve().parents if (p / "pyproject.toml").is_file() and (p / "configs").is_dir())
_wam_sys.path.insert(0, str(_wam_root / "src"))
"""Check distinct real pretrain dual-arm observations before selecting manuscript examples."""
import argparse
import hashlib
from pathlib import Path
from wam.common.observation import load_observation
from wam.common.io import write_json
from wam.models.adapters import build_payload


def audit(paths, minimum=3):
    rows, seen = [], set()
    for path in paths:
        obs = load_observation(path)
        if obs.manifest.get("synthetic"):
            raise ValueError("Synthetic observations cannot satisfy real input readiness")
        build_payload("tau0_vam", obs, {"camera_order": ["head", "left_wrist", "right_wrist"], "inference": {}})
        source = obs.extra.get("provenance")
        if not isinstance(source, dict) or any(source.get(k) in (None, "") for k in ("dataset", "episode", "state_convention")):
            raise ValueError("extra.provenance requires dataset, episode and state_convention evidence")
        digest = hashlib.sha256(b''.join(obs.cameras[k].tobytes() for k in ("head", "left_wrist", "right_wrist")) + obs.state.tobytes()).hexdigest()
        if digest in seen:
            raise ValueError("Duplicate real observation")
        seen.add(digest)
        rows.append({"observation": str(path), "content_sha256": digest, "provenance": source})
    return {"ready_by_schema_and_count": len(rows) >= minimum, "required": minimum, "distinct_inputs": len(rows),
            "observations": rows, "note": "Schema/provenance audit, not independent certification of calibration or sensor authenticity"}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--observations", nargs="+", type=Path, required=True)
    p.add_argument("--minimum", type=int, default=3)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    if a.minimum < 1:
        p.error("minimum must be positive")
    result = audit(a.observations, a.minimum)
    write_json(a.output, result)
    if not result["ready_by_schema_and_count"]:
        raise SystemExit("Not enough distinct real inputs")
