"""Shared file, container and process utilities for the G1 course workflow."""

from pathlib import Path as _RunPath
import sys as _run_sys
_run_sys.path.insert(0, str(next(p for p in _RunPath(__file__).resolve().parents if (p / "course_runs.py").is_file())))
from course_runs import new_output, latest_output

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def read(path):
    return json.loads(latest_output(path).read_text())


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False))
    temp.chmod(temp.stat().st_mode | 0o060)
    temp.replace(path)


def share_data_read_access(folder):
    """Make only course data readable by the simulator's shared host group."""
    folder=Path(folder).resolve()
    folder.relative_to(ROOT.resolve())
    ancestors=[]
    for parent in folder.parents:
        if parent==ROOT.resolve():break
        ancestors.append(parent)
    for path in [*ancestors,folder,*folder.rglob('*')]:
        if path.is_symlink():continue
        info=path.stat()
        if info.st_uid==os.getuid():
            path.chmod(info.st_mode | (0o050 if path.is_dir() else 0o040))


def digest(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            value.update(chunk)
    return value.hexdigest()


def cp(path):
    return '/factory/' + str(latest_output(path).resolve().relative_to(ROOT.resolve()))


def stop_owned(container, output):
    code = '''import os, signal
from pathlib import Path
target=TARGET
for file in Path('/proc').glob('[0-9]*/cmdline'):
 try:
  args=file.read_bytes().split(b'\\0')
  if any(flag in args and args[args.index(flag)+1]==target for flag in (b'--output',b'--output-dir')):
   pid=int(file.parent.name)
   group=os.getpgid(pid)
   if group==pid:os.killpg(group,signal.SIGTERM)
   else:os.kill(pid,signal.SIGTERM)
 except (OSError,ValueError,IndexError):pass
'''.replace('TARGET', repr(cp(output).encode()))
    subprocess.run(['docker', 'exec', container, '/isaac-sim/python.sh', '-c', code],
                   check=True, timeout=30)
