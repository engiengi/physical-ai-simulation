
# Direct-file execution and editable installs share one project root.
from pathlib import Path as _WamPath
import sys as _wam_sys
_wam_root = next(p for p in _WamPath(__file__).resolve().parents if (p / "pyproject.toml").is_file() and (p / "configs").is_dir())
_wam_sys.path.insert(0, str(_wam_root / "src"))
"""Validate a portable episode observation before using any model adapter."""
import argparse
from wam.common.observation import load_observation

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("observation")
    a = p.parse_args()
    obs = load_observation(a.observation)
    print(f"instruction={obs.instruction!r}, state={obs.state_layout} {obs.state.shape}")
    print({k: v.shape for k, v in obs.cameras.items()})
