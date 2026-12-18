
from pathlib import Path as _RunPath
import sys as _run_sys
_run_sys.path.insert(0, str(next(p for p in _RunPath(__file__).resolve().parents if (p / "course_runs.py").is_file())))
from course_runs import new_output, latest_output


# Direct-file execution and editable installs share one project root.
from pathlib import Path as _WamPath
import sys as _wam_sys
_wam_root = next(p for p in _WamPath(__file__).resolve().parents if (p / "pyproject.toml").is_file() and (p / "configs").is_dir())
_wam_sys.path.insert(0, str(_wam_root / "src"))
"""Decode every distinct MP4 and hash each media file in selected final runs."""
import argparse
import subprocess
from pathlib import Path
from wam.common.io import sha256, write_json


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--roots", nargs="+", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    checked, rows = {}, []
    for root in a.roots:
        for path in sorted(root.rglob("*.mp4")):
            digest = sha256(path)
            if digest not in checked:
                result = subprocess.run(["ffmpeg", "-v", "error", "-xerror", "-i", str(path),
                                         "-f", "null", "-"], capture_output=True, text=True, timeout=180)
                checked[digest] = {"returncode": result.returncode, "stderr": result.stderr}
            rows.append({"path": str(path), "bytes": path.stat().st_size,
                         "sha256": digest, **checked[digest]})
    passed = bool(rows) and all(r["returncode"] == 0 and not r["stderr"] for r in rows)
    write_json(new_output(a.output,directory=False), {"passed": passed, "video_files": len(rows),
                          "distinct_videos": len(checked), "videos": rows})
    print(f"passed={passed}, files={len(rows)}, distinct={len(checked)}", flush=True)
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
