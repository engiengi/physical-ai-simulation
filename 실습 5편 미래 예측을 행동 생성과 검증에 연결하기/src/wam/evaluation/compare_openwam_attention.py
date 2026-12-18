
# Direct-file execution and editable installs share one project root.
from pathlib import Path as _WamPath
import sys as _wam_sys
_wam_root = next(p for p in _WamPath(__file__).resolve().parents if (p / "pyproject.toml").is_file() and (p / "configs").is_dir())
_wam_sys.path.insert(0, str(_wam_root / "src"))
"""Official attention-visibility names; src/wam/evaluation/compare_openwam.py remains a compatible entrypoint."""
from wam.evaluation.compare_openwam import main

if __name__ == "__main__":
    main()
