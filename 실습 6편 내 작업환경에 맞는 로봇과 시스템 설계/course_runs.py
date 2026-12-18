"""Preserve earlier results and resolve the current run without moving them.

The .latest.json file is only a pointer, never a success marker. Readers must
still inspect the run's status. An explicit __runNNN path selects that run.
"""
from pathlib import Path
import argparse
import fcntl
import json
import os
import sys
import tempfile


def new_output(path, *, directory=True, create=True):
    """Atomically reserve a fresh output. External writers may require create=False."""
    base = Path(path).expanduser().absolute()
    base.parent.mkdir(parents=True, exist_ok=True)
    with (base.parent / ('.' + base.name + '.runs.lock')).open('a') as lock:
        if os.fstat(lock.fileno()).st_uid == os.getuid():
            os.fchmod(lock.fileno(), os.fstat(lock.fileno()).st_mode | 0o060)
        fcntl.flock(lock, fcntl.LOCK_EX)
        number = 1
        while True:
            name = base.name if number == 1 else (
                f'{base.name}__run{number:03d}' if directory else
                f'{base.stem}__run{number:03d}{base.suffix}')
            result = base.with_name(name)
            claim = result.with_name('.' + result.name + '.reserved')
            if result.exists() or result.is_symlink() or claim.exists():
                number += 1
                continue
            try:
                if create:
                    if directory:
                        result.mkdir()
                    else:
                        result.touch(exist_ok=False)
                else:
                    claim.touch(exist_ok=False)
                break
            except FileExistsError:
                number += 1
        pointer = base.with_name(base.name + '.latest.json')
        fd, temporary = tempfile.mkstemp(prefix='.' + base.name + '.', dir=base.parent)
        try:
            os.fchmod(fd, 0o664)  # Same-group simulator readers need this pointer.
            with os.fdopen(fd, 'w') as stream:
                json.dump({'path': result.name, 'run': number}, stream)
            os.replace(temporary, pointer)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)
    print(f'이번 결과 저장 위치: {result}', file=sys.stderr, flush=True)
    return result


def latest_output(path):
    """Resolve a requested output or its child; do not silently fall back to old data."""
    path = Path(path).expanduser().absolute()
    seen = set()
    for _ in range(64):
        if path in seen:
            raise ValueError(f'Run pointer cycle: {path}')
        seen.add(path)
        for root in reversed((path, *path.parents)):
            pointer = root.with_name(root.name + '.latest.json') if root.name else None
            if pointer is None or not pointer.is_file():
                continue
            name = json.loads(pointer.read_text())['path']
            if not isinstance(name, str) or Path(name).name != name or name in ('.', '..'):
                raise ValueError(f'Invalid run pointer: {pointer}')
            changed = root.with_name(name) / path.relative_to(root)
            if changed != path:
                path = changed
                break
        else:
            return path
    raise ValueError('Too many nested run pointers')


def latest_runs(directory):
    """Select one current directory per logical series, including pending runs."""
    import re
    directory = Path(directory).absolute()
    series = {}
    for item in directory.iterdir():
        if item.is_dir():
            match = re.fullmatch(r"(.+)__run([0-9]+)", item.name)
            name, number = (match[1], int(match[2])) if match else (item.name, 1)
            if number > series.get(name, (0, None))[0]:
                series[name] = (number, item)
        elif item.name.endswith('.latest.json'):
            name = item.name.removesuffix('.latest.json')
            if not re.search(r"__run[0-9]+$", name):
                series.setdefault(name, (0, directory / name))
    return {name: latest_output(directory / name)
            if (directory / (name + '.latest.json')).is_file() else item
            for name, (_, item) in sorted(series.items())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['new-dir', 'new-file', 'latest'])
    parser.add_argument('path', type=Path)
    parser.add_argument('--reserve-only', action='store_true')
    args = parser.parse_args()
    result = latest_output(args.path) if args.command == 'latest' else new_output(
        args.path, directory=args.command == 'new-dir', create=not args.reserve_only)
    print(result)


if __name__ == '__main__':
    main()
