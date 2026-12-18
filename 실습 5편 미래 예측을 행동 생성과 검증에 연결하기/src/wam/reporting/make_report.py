
# Direct-file execution and editable installs share one project root.
from pathlib import Path as _WamPath
import sys as _wam_sys
_wam_root = next(p for p in _WamPath(__file__).resolve().parents if (p / "pyproject.toml").is_file() and (p / "configs").is_dir())
_wam_sys.path.insert(0, str(_wam_root / "src"))
import argparse
import html
from pathlib import Path

from wam.common.io import read_json


def main():
    p = argparse.ArgumentParser(description="Build a local HTML experiment index including failures and dry-runs")
    p.add_argument("--root", type=Path, required=True)
    a = p.parse_args()
    rows = []
    for path in sorted(a.root.rglob("result.json")):
        r = read_json(path)
        rel = (path.parent / "index.html").relative_to(a.root).as_posix()
        label = "SYNTHETIC TEST" if r.get("synthetic") else r["status"]
        rows.append(f'<tr><td>{html.escape(r["model"])}</td><td>{html.escape(label)}</td>'
                    f'<td>{r.get("latency_seconds")}</td><td><a href="{html.escape(rel)}">Open artifacts</a></td></tr>')
    a.root.mkdir(parents=True, exist_ok=True)
    (a.root / "index.html").write_text('<!doctype html><meta charset="utf-8"><h1>World Action Model Lab</h1>'
        '<p>Offline inference, test fixtures and measured rollouts are labeled separately.</p>'
        '<table><tr><th>Model</th><th>Status</th><th>Latency (s)</th><th>Artifacts</th></tr>'
        + ''.join(rows) + '</table>', encoding="utf-8")
    print(a.root / "index.html")


if __name__ == "__main__":
    main()
