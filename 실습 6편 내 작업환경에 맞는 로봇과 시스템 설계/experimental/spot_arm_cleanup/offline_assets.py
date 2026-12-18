"""Reject remote dependencies before opening a local USD stage."""
from pathlib import Path
import re


def check_usd_dependencies(path):
    from pxr import Sdf
    pending = [Path(path).resolve()]; seen = set()
    while pending:
        source = pending.pop()
        if source in seen:
            continue
        seen.add(source)
        if not source.is_file():
            raise FileNotFoundError(f"Existing USD dependency missing: {source}")
        layer = Sdf.Layer.FindOrOpen(str(source))
        if layer is None:
            raise ValueError(f"Cannot read existing USD layer: {source}")
        for asset in set(layer.GetExternalReferences()) | set(re.findall(r"@([^@\n]*)@", layer.ExportToString())):
            if not asset:
                continue
            if "://" in asset:
                raise ValueError(f"Offline asset contains remote dependency: {asset}")
            target = Path(asset) if Path(asset).is_absolute() else source.parent / asset
            if not target.is_file():
                raise FileNotFoundError(f"Existing dependency missing: {target}")
            if target.suffix.lower() in (".usd", ".usda", ".usdc"):
                pending.append(target.resolve())
    return sorted(map(str, seen))
