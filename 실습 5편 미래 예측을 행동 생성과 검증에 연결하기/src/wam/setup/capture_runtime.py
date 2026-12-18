
# Direct-file execution and editable installs share one project root.
from pathlib import Path as _WamPath
import sys as _wam_sys
_wam_root = next(p for p in _WamPath(__file__).resolve().parents if (p / "pyproject.toml").is_file() and (p / "configs").is_dir())
_wam_sys.path.insert(0, str(_wam_root / "src"))
"""Capture reproducibility evidence without reading tokens or environment secrets."""
import argparse
import subprocess
import sys
from pathlib import Path

ROOT = _wam_root
sys.path.insert(0, str(ROOT))
from wam.common.io import environment, write_json


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--upstream", type=Path, action="append", default=[])
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    write_json(a.output / "environment.json", environment())
    packages = subprocess.run([sys.executable, "-m", "pip", "list", "--format=json"],
                              capture_output=True, text=True, check=True)
    (a.output / "packages.json").write_text(packages.stdout)
    for repo in a.upstream:
        commit = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
        diff = subprocess.check_output(["git", "-C", str(repo), "diff", "--", "*.py"], text=True)
        write_json(a.output / f"{repo.name}_source.json", {"path": str(repo.resolve()), "commit": commit})
        (a.output / f"{repo.name}_local_changes.patch").write_text(diff)


if __name__ == "__main__":
    main()
