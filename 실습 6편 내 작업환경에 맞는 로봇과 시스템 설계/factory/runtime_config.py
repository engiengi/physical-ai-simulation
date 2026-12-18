"""Resolve optional learner runtime choices without changing the recorded baseline."""
import json
from pathlib import Path


def runtime_config(root):
    root = Path(root)
    config = json.loads((root / 'configs/runtime.lock.json').read_text())
    override = root / 'configs/runtime.user.json'
    if not override.is_file():
        raise FileNotFoundError(
            'Select this host\'s installed images first: '
            'python3 scripts/configure_course_runtime.py '
            '(see 실습6편_실행매뉴얼.pdf §1.3). runtime.lock.json records the reference run; '
            'its local image IDs are not portable.'
        )
    selected = json.loads(override.read_text())
    for key in ('image_id', 'architecture', 'arena_image', 'nav2_image'):
        if not isinstance(selected.get(key), str) or not selected[key]:
            raise ValueError(f'runtime.user.json needs {key}')
    config.update(selected)
    return config
