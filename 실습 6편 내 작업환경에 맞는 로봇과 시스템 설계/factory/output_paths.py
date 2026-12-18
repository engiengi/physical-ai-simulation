"""Shared output directories for the host and its same-group simulator user."""
import os
from pathlib import Path


def prepare_output_directory(path, *, output_root=None):
    root = Path(output_root or Path(__file__).resolve().parents[1] / 'outputs').resolve()
    target = Path(path).resolve()
    relative = target.relative_to(root)  # Never change permissions outside outputs.
    folders = [root]
    for part in relative.parts:
        folders.append(folders[-1] / part)
    for folder in folders:
        folder.mkdir(exist_ok=True)
        info = folder.stat()
        if info.st_uid == os.getuid():
            # Container startup uses the host's primary group. Setgid preserves
            # that group; group rwx permits either user to add results/videos.
            folder.chmod(info.st_mode | 0o2070)
        if not os.access(folder, os.W_OK | os.X_OK):
            raise PermissionError(f'Shared output directory needs group write access: {folder}')
    return target
