"""Extract LIBERO-plus assets regardless of the publisher's ZIP parent path."""
from __future__ import annotations

import argparse
import shutil
import stat
import tempfile
import zipfile
from pathlib import Path, PurePosixPath


def extract_assets(archive: Path, destination: Path) -> int:
    destination = destination.resolve()
    if destination.exists():
        raise FileExistsError(f"Assets already exist; not overwriting: {destination}")
    with zipfile.ZipFile(archive) as bundle:
        files = []
        prefixes = set()
        targets = set()
        for item in bundle.infolist():
            path = PurePosixPath(item.filename)
            if path.is_absolute() or ".." in path.parts or "\\" in item.filename:
                raise ValueError(f"Unsafe ZIP path: {item.filename}")
            if stat.S_ISLNK(item.external_attr >> 16):
                raise ValueError(f"ZIP symlink is not allowed: {item.filename}")
            if "assets" not in path.parts or item.is_dir():
                continue
            index = path.parts.index("assets")
            prefixes.add(path.parts[: index + 1])
            relative = Path(*path.parts[index + 1 :])
            if relative == Path(".") or relative in targets:
                raise ValueError(f"Duplicate or invalid asset path: {item.filename}")
            targets.add(relative)
            files.append((item, relative))
        if len(prefixes) != 1 or not files:
            raise ValueError("Expected exactly one non-empty assets directory in the ZIP")
        if not any(path.parts[0] == "scenes" for _, path in files):
            raise ValueError("Missing assets/scenes in the ZIP")
        destination.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=".assets-staging-", dir=destination.parent) as staging:
            staged = Path(staging) / "assets"
            for item, relative in files:
                target = staged / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                with bundle.open(item) as source, target.open("wb") as output:
                    shutil.copyfileobj(source, output)
            if destination.exists():
                raise FileExistsError(f"Destination appeared during extraction: {destination}")
            staged.rename(destination)
        return len(files)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--destination", type=Path,
                        default=Path(__file__).resolve().parents[1] / "external/LIBERO-plus/libero/libero/assets")
    args = parser.parse_args()
    count = extract_assets(args.archive, args.destination)
    print(f"Prepared {count} asset files: {args.destination.resolve()}")
