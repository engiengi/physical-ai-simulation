"""Repair machine-specific media paths after syncing prepared data; preserve provenance."""
import argparse
import json
import os
import shutil
from pathlib import Path

from wam.cli import ROOT


def relocate(execute=False, backup=None):
    mapping = json.loads((ROOT/'configs/data_path_map.json').read_text())
    changes = []
    for path in sorted((ROOT/'data/prepared').rglob('observation.json')):
        obj = json.loads(path.read_text())
        changed = False
        def fix(value):
            nonlocal changed
            resolved = (path.parent/value).resolve()
            if resolved.is_file() and resolved.is_relative_to(ROOT/'data'): return value
            full = str(resolved)
            for old, new in mapping.items():
                for prefix in (new, old):
                    marker = '/'+prefix+'/'
                    if marker not in full: continue
                    candidate = ROOT/new/full.split(marker, 1)[1]
                    if not candidate.is_file(): continue
                    replacement = os.path.relpath(candidate, path.parent)
                    changed |= replacement != value
                    return replacement
            return value
        for key, value in obj['cameras'].items():
            if isinstance(value, str): obj['cameras'][key] = fix(value)
            else: value['path'] = fix(value['path'])
        sources = obj.get('source_videos', [])
        entries = sources.items() if isinstance(sources, dict) else enumerate(sources)
        for key, value in entries:
            if isinstance(value, str): sources[key] = fix(value)
            else: value['path'] = fix(value['path'])
        if changed:
            changes.append(str(path.relative_to(ROOT)))
            if execute:
                target = backup/path.relative_to(ROOT)
                target.parent.mkdir(parents=True, exist_ok=True)
                if target.exists(): raise FileExistsError(target)
                shutil.copy2(path, target)
                path.write_text(json.dumps(obj, ensure_ascii=False, indent=2)+'\n')
    return changes


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--execute', action='store_true')
    p.add_argument('--backup', type=Path)
    a = p.parse_args()
    if a.execute and not a.backup: p.error('--execute requires a fresh --backup path')
    print(json.dumps(relocate(a.execute, a.backup), ensure_ascii=False, indent=2))


if __name__=='__main__': main()
