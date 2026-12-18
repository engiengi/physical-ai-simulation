
# Direct-file execution and editable installs share one project root.
from pathlib import Path as _WamPath
import sys as _wam_sys
_wam_root = next(p for p in _WamPath(__file__).resolve().parents if (p / "pyproject.toml").is_file() and (p / "configs").is_dir())
_wam_sys.path.insert(0, str(_wam_root / "src"))
"""Analyze paired real rollout evidence; does not invent or execute a robot environment."""
import argparse
from pathlib import Path
from wam.common.io import read_json, write_json
from wam.common.metrics import selection_gain


def analyze(path):
    path = Path(path)
    rows = read_json(path)
    for row in rows:
        for key in ("baseline_evidence", "selected_evidence"):
            if not row.get(key) or not (path.parent / row[key]).is_file():
                raise ValueError(f"Missing actual rollout evidence: {key}")
    return selection_gain(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--paired-results", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    result = analyze(a.paired_results)
    write_json(a.output, result)
    print(result)

if __name__ == "__main__":
    main()
