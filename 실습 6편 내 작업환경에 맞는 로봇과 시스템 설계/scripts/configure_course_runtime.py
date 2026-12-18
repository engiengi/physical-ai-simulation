"""Select images already installed on this GPU host. No pull, build, or restart."""
import argparse
import json
import platform
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--sim-image', default='nvcr.io/nvidia/isaac-sim:6.0.0-dev2')
p.add_argument('--arena-image', default='isaaclab_arena:cuda_gr00t_gn16')
p.add_argument('--nav2-image', default='physical-ai-factory-nav2:jazzy')
p.add_argument('--output', default='configs/runtime.user.json')
a = p.parse_args()
arch = {'aarch64': 'arm64', 'x86_64': 'amd64'}.get(platform.machine())
if arch is None:
    p.error('Use a Linux GPU host with a supported ARM64 or x86_64 runtime.')
images = {}
for key, ref in [('sim', a.sim_image), ('arena', a.arena_image), ('nav2', a.nav2_image)]:
    r = subprocess.run(['docker', 'image', 'inspect', ref], capture_output=True, text=True)
    if r.returncode:
        p.error(f'{key} image is missing: {ref}. Complete the image installation step first.')
    info = json.loads(r.stdout)[0]
    if info['Architecture'] != arch:
        p.error(f'{key}: {info["Architecture"]} image cannot be used on {arch}; build on the target host.')
    images[key] = {'reference': ref, 'id': info['Id'], 'architecture': info['Architecture']}
target = ROOT / a.output
target.resolve().relative_to(ROOT)
if target.exists():
    p.error('Configuration already exists. Preserve it and choose a different --output.')
target.parent.mkdir(parents=True, exist_ok=True)
target.write_text(json.dumps({'image_id': images['sim']['id'], 'architecture': arch,
    'arena_image': images['arena']['id'], 'nav2_image': images['nav2']['id'],
    'selected_images': images, 'scope': 'image presence and architecture only; not robot execution validation'}, indent=2))
print(f'Saved {target.relative_to(ROOT)}')
for key, item in images.items():
    print(f'{key}: {item["reference"]} / {item["architecture"]}')
print('Next: python3 scripts/start_runtimes.py')
