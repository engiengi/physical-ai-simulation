"""Launch this project's Isaac Sim GUI on the existing local X11 desktop."""

from pathlib import Path as _RunPath
import sys as _run_sys
_run_sys.path.insert(0, str(next(p for p in _RunPath(__file__).resolve().parents if (p / "course_runs.py").is_file())))
from course_runs import new_output, latest_output

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from datetime import datetime

root = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root))
from factory.runtime_config import runtime_config
p = argparse.ArgumentParser()
p.add_argument('--experiment', choices=['viewer', 'preview', 'pi05', 'go2', 'nova', 'cartons','active-inspection','factory','g1-cell','loading-cell','industrial-cell','go2-speed'], default='viewer')
p.add_argument('--output',help='Optional new run folder relative to the project, under outputs/')
p.add_argument('--launcher-output',action='store_true',help=argparse.SUPPRESS)
p.add_argument('extra', nargs=argparse.REMAINDER)
a = p.parse_args()
if a.launcher_output and (not a.output or a.experiment=='viewer'):
    p.error('--launcher-output requires an experiment and output')
if a.output:
    target=Path(a.output)
    if target.is_absolute() or '..' in target.parts or not target.parts or target.parts[0]!='outputs':
        raise SystemExit('--output must be a project-relative outputs/ path')
display = os.environ.get('DISPLAY')
if not display:
    raise SystemExit('DISPLAY is missing. Run from a terminal in the GPU workstation desktop session.')
name = 'physical-ai-factory-gui'
existing = subprocess.run(['docker', 'inspect', name], capture_output=True, text=True)
if existing.returncode == 0:
    info = json.loads(existing.stdout)[0]
    if info['Config'].get('Labels', {}).get('physical_ai_factory.root') != str(root):
        raise SystemExit('Container name belongs to another setup; refusing to change it.')
    if info['State']['Running']:
        raise SystemExit(f'GUI already running. Close its window before relaunching, or docker stop {name}')
    subprocess.run(['docker', 'rm', name], check=True)
cache = root/'.cache/gui';cache.mkdir(parents=True, exist_ok=True)
authority = cache/'Xauthority'
authority.touch(mode=0o600, exist_ok=True)
authority.chmod(0o600)
cookies = subprocess.run(['xauth', 'nlist', display], capture_output=True, text=True, check=True)
if not cookies.stdout.strip():
    raise SystemExit('No X11 authorization cookie for DISPLAY; use the logged-in desktop terminal.')
# FamilyWild permits the container hostname; never print the authorization cookie.
subprocess.run(['xauth', '-f', str(authority), 'nmerge', '-'],
               input='\n'.join('ffff'+line[4:] for line in cookies.stdout.splitlines())+'\n',
               text=True, check=True)
authority.chmod(0o640)
out = root/'outputs/gui';out.mkdir(parents=True, exist_ok=True)
cmd = ['docker', 'run', '-d', '--name', name,
       '--entrypoint', '/isaac-sim/python.sh',
       '--label', f'physical_ai_factory.root={root}', '--network', 'host', '--ipc', 'host',
       '--user', f'1234:{os.getgid()}', '--gpus', 'all', '-e', 'ACCEPT_EULA=Y',
       '-e', f'DISPLAY={display}', '-e', 'XAUTHORITY=/tmp/factory.Xauthority',
       '-e', 'ROS_DOMAIN_ID=87', '-e', 'FASTDDS_BUILTIN_TRANSPORTS=UDPv4',
       '-e', 'ROS_DISTRO=jazzy', '-e', 'RMW_IMPLEMENTATION=rmw_fastrtps_cpp',
       '-e', 'LD_LIBRARY_PATH=/isaac-sim/exts/isaacsim.ros2.core/jazzy/lib',
       '-v', '/tmp/.X11-unix:/tmp/.X11-unix:ro',
       '-v', f'{authority}:/tmp/factory.Xauthority:ro', '-v', f'{root}:/factory',
       '-v', f'{root}/.cache:/isaac-sim/.cache',
       '-v', f'{root}/.cache/kit:/isaac-sim/kit/cache',
       '-v', f'{root}/.cache/nvidia:/isaac-sim/.nv', '-w', '/factory']
for device in ['nvidia0', 'nvidiactl', 'nvidia-uvm', 'nvidia-uvm-tools', 'nvidia-modeset']:
    if Path('/dev', device).exists():cmd += ['--device', f'/dev/{device}']
cmd += [runtime_config(root)['image_id']]
extra = a.extra[1:] if a.extra[:1] == ['--'] else a.extra
if a.experiment == 'viewer':
    cmd += ['scripts/gui_viewer.py', *extra]
else:
    script = {'preview': 'preview_factory.py', 'pi05': 'pi05_franka.py', 'go2': 'go2_patrol.py', 'nova': 'nova_navigation.py',
              'cartons': 'carton_inspection_cell.py','active-inspection':'active_carton_inspection.py','factory':'connected_factory.py',
              'g1-cell':'g1_cell_independent.py','loading-cell':'vla_carton_independent.py','industrial-cell':'industrial_loading_cell.py','go2-speed':'go2_speed.py'}[a.experiment]
    output = a.output or 'outputs/gui/'+datetime.now().strftime('%Y%m%d_%H%M%S')+'_'+a.experiment
    if a.launcher_output:
        # The parent launcher already reserved this round and wrote its logs.
        # Do not allocate a second round and separate the summary from those logs.
        reserved=root/output
        manifest=reserved/'launcher.json'
        if not manifest.is_file() or json.loads(manifest.read_text()).get('output')!=output:
            raise SystemExit('Missing matching parent launcher reservation')
        if any((reserved/name).exists() for name in ['events.jsonl','summary.json']):
            raise SystemExit('Reserved output already contains a simulation')
        with (reserved/'.gui_claimed').open('x') as claim:claim.write(str(os.getpid()))
    else:
        output=str(new_output(root/output,create=False).relative_to(root))
    cmd += ['experiments/'+script, '--gui', '--output', output, *extra]
subprocess.run(cmd, check=True)
print(f'Local GUI requested on {display}. Logs: docker logs -f {name}')
