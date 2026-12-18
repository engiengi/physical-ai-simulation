"""Create only this project's development containers; preserve existing environments."""
import json,subprocess,os,sys
from pathlib import Path
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root))
from factory.runtime_config import runtime_config
from factory.output_paths import prepare_output_directory
def run(args,**kwargs):return subprocess.run(args,check=True,**kwargs)
def start(name,image,arena=False,ros=False):
    found=subprocess.run(['docker','inspect',name],capture_output=True,text=True)
    if found.returncode==0:
        info=json.loads(found.stdout)[0]
        if not any(m.get('Source')==str(root) and m.get('Destination')=='/factory' for m in info['Mounts']):
            raise RuntimeError(f'{name} is not this project container; refusing to start')
        if not info['State']['Running']:run(['docker','start',name])
        print(name,'available');return
    cmd=['docker','run','-d','--name',name,'--network','host','--ipc','host',
         '-v',f'{root}:/factory','-e','ROS_DOMAIN_ID=87','-e','FASTDDS_BUILTIN_TRANSPORTS=UDPv4']
    if not ros:
        cmd+=['--user',f'1234:{os.getgid()}','--gpus','all','-e','ACCEPT_EULA=Y']
        for device in ['nvidia0','nvidiactl','nvidia-uvm','nvidia-uvm-tools','nvidia-modeset']:
            if Path('/dev',device).exists():cmd+=['--device',f'/dev/{device}']
        for relative,target in [('.cache','/isaac-sim/.cache'),('.cache/kit','/isaac-sim/kit/cache'),('.cache/nvidia','/isaac-sim/.nv')]:
            path=root/relative;path.mkdir(parents=True,exist_ok=True);path.chmod(0o2775)
            cmd+=['-v',f'{path}:{target}']
    if arena:
        cmd+=['-v',f'{root.parent}/실습 1편 Unitree G1과 Isaac Lab으로 경험하는 Physical AI 파이프라인/models:/models:ro',
              '-e','GROOT_DEPS_DIR=/opt/groot_deps','-e','ARENA_G1_THIRD_PERSON_CAMERA=1']
    cmd+=['--entrypoint','sleep',image,'infinity'];run(cmd)
lock=runtime_config(root)
prepare_output_directory(root/'outputs/student/services')
start('physical-ai-factory-dev',lock['image_id'])
start('physical-ai-factory-arena',lock['arena_image'],arena=True)
start('physical-ai-factory-nav2',lock['nav2_image'],ros=True)
