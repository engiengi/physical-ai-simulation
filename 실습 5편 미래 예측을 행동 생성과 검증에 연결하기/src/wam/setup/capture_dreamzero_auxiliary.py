
# Direct-file execution and editable installs share one project root.
from pathlib import Path as _WamPath
import sys as _wam_sys
_wam_root = next(p for p in _WamPath(__file__).resolve().parents if (p / "pyproject.toml").is_file() and (p / "configs").is_dir())
_wam_sys.path.insert(0, str(_wam_root / "src"))
"""Record public auxiliary HF snapshots resolved by official DreamZero startup."""
import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    cache = Path.home() / ".cache/huggingface/hub"
    records = []
    for snapshot in sorted(cache.glob("models--*/snapshots/*")):
        if not snapshot.is_dir():
            continue
        files = [{"path": str(path.relative_to(snapshot)), "bytes": path.stat().st_size}
                 for path in sorted(snapshot.rglob("*")) if path.is_file()]
        records.append({"repo_id": snapshot.parent.parent.name.removeprefix("models--").replace("--", "/"),
                        "revision": snapshot.name, "files": files, "bytes": sum(item["bytes"] for item in files)})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(records, indent=2) + "\n")
    print([{key: row[key] for key in ("repo_id", "revision", "bytes")} for row in records])


if __name__ == "__main__":
    main()
