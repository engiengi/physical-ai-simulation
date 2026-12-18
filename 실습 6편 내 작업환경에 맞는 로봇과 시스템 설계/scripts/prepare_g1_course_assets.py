"""Prepare course assets from the learner's official Arena replay cache.

Run after the official G1 demo replay. No simulation or model inference is started.
Official assets and policies are downloaded/copied locally, never redistributed.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
CACHE = '/tmp/Assets/Isaac/6.0/Isaac/IsaacLab/'
ORIGIN = 'https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.0/Isaac/IsaacLab/'
ASSETS = {
    'galileo': 'Arena/assets/background_library/galileo_locomanip',
    'brown_box': 'Arena/assets/object_library/brown_box',
    'blue_sorting_bin.usd': 'Mimic/exhaust_pipe_task/exhaust_pipe_assets/blue_sorting_bin.usd',
}


def digest(path):
    with path.open('rb') as stream:
        result = hashlib.sha256()
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            result.update(block)
    return result.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--arena-container', default='isaaclab_arena-latest',
                        help='Container in which the official G1 replay was run')
    args = parser.parse_args()
    destination = ROOT / 'assets/arena_supply'
    destination.mkdir(parents=True, exist_ok=True)
    if destination.stat().st_uid == os.geteuid():
        destination.chmod(destination.stat().st_mode | 0o2070)
    for name, source in ASSETS.items():
        target = destination / name
        if target.exists():
            print('KEEP', target.relative_to(ROOT), flush=True)
            continue
        subprocess.run(['docker', 'exec', args.arena_container, 'test', '-e', CACHE + source], check=True)
        with tempfile.TemporaryDirectory(prefix='.arena-copy-', dir=destination) as temporary:
            staged = Path(temporary) / name
            subprocess.run(['docker', 'cp', f'{args.arena_container}:{CACHE}{source}', str(staged)], check=True)
            for path in [staged, *staged.rglob('*')] if staged.is_dir() else [staged]:
                path.chmod(0o2775 if path.is_dir() else 0o644)
            os.replace(staged, target)
    contract = json.loads((ROOT / 'configs/g1_course_reproduction.json').read_text())
    for relative, expected in contract['controller_files'].items():
        target = ROOT / relative
        if target.exists():
            if digest(target) != expected:
                raise ValueError('Preserving different existing policy: ' + str(target))
            print('VERIFIED', relative, flush=True)
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix='.homie-download-', dir=target.parent) as temporary:
            staged = Path(temporary) / target.name
            urllib.request.urlretrieve(ORIGIN + 'Arena/wbc_policy/models/homie_v2/' + target.name, staged)
            if digest(staged) != expected:
                raise ValueError('Official policy hash mismatch: ' + target.name)
            staged.chmod(0o644)
            os.replace(staged, target)
    subprocess.run(['docker', 'exec', '-w', '/factory', 'physical-ai-factory-arena',
                    '/isaac-sim/python.sh', 'scripts/prepare_supply_fixture.py', '--local-assets'], check=True)
    print('Official supply assets and Homie policies are ready.')


if __name__ == '__main__':
    main()
