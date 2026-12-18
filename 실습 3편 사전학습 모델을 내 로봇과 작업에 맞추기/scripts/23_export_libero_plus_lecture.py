"""Export validated LIBERO-plus tables, figures and a paired example video."""

from pathlib import Path as _RunPath
import sys as _run_sys
_run_sys.path.insert(0, str(next(p for p in _RunPath(__file__).resolve().parents if (p / "course_runs.py").is_file())))
from course_runs import new_output, latest_output

import argparse
from pathlib import Path

from pi05_robustness.plus_report import build

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("output", type=Path)
args = parser.parse_args()
evidence = build(latest_output(args.output))
print(f"Exported {evidence['rollouts']} verified rollouts; video examples still require visual review")
