
# Direct-file execution and editable installs share one project root.
from pathlib import Path as _WamPath
import sys as _wam_sys
_wam_root = next(p for p in _WamPath(__file__).resolve().parents if (p / "pyproject.toml").is_file() and (p / "configs").is_dir())
_wam_sys.path.insert(0, str(_wam_root / "src"))
import argparse
import shutil
from wam.common.io import ROOT, environment, write_json, read_json, command_output

if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Record hardware and pinned upstream readiness without loading models")
    p.add_argument("--output", default=str(ROOT / "outputs/doctor.json"))
    p.add_argument("--execution-context", default="unspecified", help="Record e.g. sandbox or host; never auto-escalates")
    a = p.parse_args()
    result = environment()
    result["execution_context"] = a.execution_context
    result["tools"] = {k: shutil.which(k) for k in ("conda", "ffmpeg", "nvcc", "git")}
    result["upstreams"] = {name: command_output(["git", "rev-parse", "HEAD"], ROOT / "external" / name)
                           for name in ("dreamzero", "tau0", "openwam")}
    result["expected_revisions"] = read_json(ROOT / "configs/locks/upstream.lock.json")
    write_json(a.output, result)
    print(a.output)
