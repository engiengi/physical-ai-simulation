
# Direct-file execution and editable installs share one project root.
from pathlib import Path as _WamPath
import sys as _wam_sys
_wam_root = next(p for p in _WamPath(__file__).resolve().parents if (p / "pyproject.toml").is_file() and (p / "configs").is_dir())
_wam_sys.path.insert(0, str(_wam_root / "src"))
"""Invoke the official managed LIBERO evaluator with explicit checkpoint and outputs."""
import argparse
import shlex
import subprocess
from pathlib import Path
from wam.common.io import ROOT

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--weight-name", required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--execute", action="store_true")
    a, extra = p.parse_known_args()
    args = ["bash", "benchmarks/libero/run_eval.sh", str(a.checkpoint.resolve()), a.weight_name,
            "--output-dir", str(a.output.resolve()), "--compile-enabled", "false"]
    if a.smoke:
        args.append("--smoke")
    args.extend(extra)
    print("Required env: SERVER_PYTHON, LIBERO_PYTHON, LIBERO_PATH, GPUS")
    print(shlex.join(args))
    if a.execute:
        subprocess.run(args, cwd=ROOT / "external/openwam", check=True)
