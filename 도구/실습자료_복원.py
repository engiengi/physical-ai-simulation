"""Verify a downloaded course bundle and optionally restore it at the repo root.

python3 도구/실습자료_복원.py /path/to/P2_AB_act_50k --extract .
Standard-library only. Existing different files are never overwritten.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import tarfile
import tempfile


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def safe_name(name):
    p = PurePosixPath(name)
    if not name or p.is_absolute() or '..' in p.parts or '\\' in name:
        raise ValueError('Unsafe archive path: ' + name)
    return p


# Downloaded bundles retain their original checksums and internal manifest paths.
LEGACY_FOLDERS = {'Humanoid_IsaacLab': '실습 1편 Unitree G1과 Isaac Lab으로 경험하는 Physical AI 파이프라인', 'lerobot_il_compare': '실습 2편 행동 정책과 학습 데이터 선택하기', 'pi05_libero_robustness': '실습 3편 사전학습 모델을 내 로봇과 작업에 맞추기', 'embodied_reasoning': '실습 4편 Embodied Reasoning을 로봇 행동으로 연결하기/Cosmos와 RynnBrain', 'GR-ER2': '실습 4편 Embodied Reasoning을 로봇 행동으로 연결하기/Gemini 로봇 실행', 'World_Action_Model': '실습 5편 미래 예측을 행동 생성과 검증에 연결하기', 'physical_ai_factory': '실습 6편 내 작업환경에 맞는 로봇과 시스템 설계'}

def restored_name(name):
    path = safe_name(name)
    folder = LEGACY_FOLDERS.get(path.parts[0])
    return PurePosixPath(folder, *path.parts[1:]) if folder else path


def restore(folder, destination=None):
    folder = Path(folder)
    manifest = json.loads((folder / 'manifest.json').read_text())
    parts = manifest['parts']
    if not parts or len({p['filename'] for p in parts}) != len(parts):
        raise ValueError('Missing or duplicated part entries')
    for part in parts:
        if len(safe_name(part['filename']).parts) != 1:
            raise ValueError('Part filename must be a basename')
        source = folder / part['filename']
        if not source.is_file():
            raise FileNotFoundError('Download missing part: ' + part['filename'])
        if source.stat().st_size != part['bytes'] or digest(source) != part['sha256']:
            raise ValueError('Corrupted part: ' + part['filename'])
    if destination is None:
        h = hashlib.sha256()
        for part in parts:
            with (folder / part['filename']).open('rb') as stream:
                for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
                    h.update(block)
        if h.hexdigest() != manifest['sha256']:
            raise ValueError('Combined archive hash mismatch')
        return {'bundle': manifest['bundle'], 'verified_parts': len(parts), 'restored': False}
    destination = Path(destination).resolve()
    destination.mkdir(parents=True, exist_ok=True)
    # Staging on the destination filesystem permits atomic replacement of new files.
    with tempfile.TemporaryDirectory(prefix='.course-restore-', dir=destination) as temporary:
        stage = Path(temporary)
        combined = stage / 'bundle.tar.gz'
        with combined.open('wb') as target:
            for part in parts:
                with (folder / part['filename']).open('rb') as source:
                    shutil.copyfileobj(source, target, 8 * 1024 * 1024)
        if combined.stat().st_size != manifest['bytes'] or digest(combined) != manifest['sha256']:
            raise ValueError('Combined archive hash/size mismatch')
        with tarfile.open(combined, 'r:gz') as archive:
            members = archive.getmembers()
            names = set()
            destinations = set()
            for item in members:
                safe_name(item.name)
                if not item.isfile() or item.name in names:
                    raise ValueError('Only unique regular files are supported: ' + item.name)
                names.add(item.name)
                mapped = restored_name(item.name)
                if mapped in destinations:
                    raise ValueError("Duplicate destination after folder migration: " + item.name)
                destinations.add(mapped)
                target = destination / mapped
                if not target.resolve().is_relative_to(destination):
                    raise ValueError('Symlink escapes destination: ' + item.name)
                if target.is_symlink():
                    raise ValueError('Refusing existing symlink: ' + item.name)
            internal = 'course_distribution_manifests/' + manifest['bundle'] + '.json'
            records = json.load(archive.extractfile(internal))['files']
            expected = {item['path']: item for item in records}
            for item in members:
                if item.name not in expected and item.name != internal and not item.name.startswith('course_distribution_notices/' + manifest['bundle'] + '/'):
                    raise ValueError('Unexpected file outside manifest: ' + item.name)
            staged = []
            for item in members:
                target = stage / 'files' / item.name
                target.parent.mkdir(parents=True, exist_ok=True)
                with archive.extractfile(item) as source, target.open('wb') as output:
                    shutil.copyfileobj(source, output, 8 * 1024 * 1024)
                if item.name in expected:
                    record = expected[item.name]
                    if target.stat().st_size != record['bytes'] or digest(target) != record['sha256']:
                        raise ValueError('File verification failed: ' + item.name)
                final = destination / restored_name(item.name)
                if final.exists() and (not final.is_file() or digest(final) != digest(target)):
                    raise FileExistsError('Existing different file; restore into a clean repository: ' + item.name)
                staged.append((target, final))
            if not set(expected).issubset(names):
                raise ValueError('Archive missing files listed in its manifest')
            # No writes to original paths occur until every member passes validation.
            for source, target in staged:
                if target.exists():
                    continue
                target.parent.mkdir(parents=True, exist_ok=True)
                os.replace(source, target)
    return {'bundle': manifest['bundle'], 'verified_parts': len(parts), 'restored': True}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('bundle', type=Path, help='Folder containing manifest.json and every .partNNN file')
    parser.add_argument('--extract', type=Path, help='Repository root; omit for verification only')
    args = parser.parse_args()
    print(json.dumps(restore(args.bundle, args.extract), ensure_ascii=False, indent=2))
