
# Direct-file execution and editable installs share one project root.
from pathlib import Path as _WamPath
import sys as _wam_sys
_wam_root = next(p for p in _WamPath(__file__).resolve().parents if (p / "pyproject.toml").is_file() and (p / "configs").is_dir())
_wam_sys.path.insert(0, str(_wam_root / "src"))
"""Extract selected episodes from the official task7187 bundles, without deleting archives."""
import argparse
import tarfile
from pathlib import Path

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--archives", type=Path, required=True)
p.add_argument("--output", type=Path, required=True)
p.add_argument("--episodes", nargs="+", type=int, default=[0, 1, 2])
a = p.parse_args()
names = {f"episode_{e:06d}" for e in a.episodes}
a.output.mkdir(parents=True, exist_ok=True)
for bundle in ("meta", "data", "videos"):
    count = 0
    with tarfile.open(a.archives / f"{bundle}.tar.gz.000", mode="r|gz") as tar:
        for m in tar:
            if not m.isfile() or (bundle != "meta" and Path(m.name).stem not in names):
                continue
            if (a.output / m.name).exists():
                raise FileExistsError(f"Refusing to overwrite {m.name}")
            tar.extract(m, a.output, filter="data")
            count += 1
    print(bundle, count, flush=True)
