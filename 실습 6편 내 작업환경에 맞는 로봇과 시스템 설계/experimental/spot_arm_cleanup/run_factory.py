"""Run an isolated factory cleanup scene with bounded simulator and ER2 workers."""

from pathlib import Path as _RunPath
import sys as _run_sys
_run_sys.path.insert(0, str(next(p for p in _RunPath(__file__).resolve().parents if (p / "course_runs.py").is_file())))
from course_runs import new_output, latest_output

import argparse,json,os,signal,subprocess,time
from pathlib import Path
root=Path(__file__).resolve().parent
p=argparse.ArgumentParser();p.add_argument('--id',required=True);p.add_argument('--reasoner',choices=['scripted','er2'],default='er2')
p.add_argument('--condition',choices=['normal','grasp_miss'],default='normal');p.add_argument('--material',choices=['spool','foam'],default='spool')
p.add_argument('--items',type=int,choices=[1,2],default=1)
p.add_argument('--layout',choices=['scattered','straight'],default='scattered')
p.add_argument('--placement',choices=['fixed','varied'],default='varied')
p.add_argument('--placement-seed',type=int,default=0)
p.add_argument('--background',choices=['industrial','legacy'],default='industrial')
p.add_argument('--scene-style',choices=['baseline','industrial','industrial_detail'],default='baseline')
p.add_argument('--motion-profile',choices=['baseline','responsive','adaptive'],default='baseline',help='adaptive times free-space motion from measured joints; responsive uses fixed motion durations')
p.add_argument('--carrier-style',choices=['basic','industrial'],default='industrial')
p.add_argument('--factory-scene',default='/factory/scenes/factory_v2.usda',help='Scene path inside the container')
p.add_argument('--wall-limit',type=int,default=1200);p.add_argument('--seconds',type=int,default=160);p.add_argument('--container',default='physical-ai-factory-arena')
p.add_argument('--workshop',action='store_true')
p.add_argument('--spot-asset');p.add_argument('--spot-policy');p.add_argument('--offline-assets',action='store_true')
p.add_argument('--interactive',action='store_true',help='Keep physics running and accept student text commands')
p.add_argument('--livestream',action='store_true');p.add_argument('--record-video',action='store_true')
a=p.parse_args()
if a.livestream:
    from factory.live_practice import require_stream_host
    require_stream_host(p)
if a.workshop:a.interactive=True;a.reasoner='scripted';a.items=2;a.layout='straight';a.background='legacy';a.placement='fixed'
if a.interactive and a.reasoner!='er2' and not a.workshop:raise ValueError('Interactive commands require er2')
if not a.id.replace('_','').isalnum():raise ValueError('Invalid run id')
if a.reasoner=='scripted' and not a.workshop and (a.items!=1 or a.condition!='normal'):
    raise ValueError('Scripted diagnostic supports one normal pickup only; use er2 for multi-item/recovery trials')
if a.seconds<10 or a.wall_limit<60:raise ValueError('Allow at least 10 simulation seconds and 60 wall seconds')
out=root/'outputs'/a.id
out=new_output(out,create=False);a.id=out.name
out.parent.mkdir(exist_ok=True)
remote='/factory/experimental/spot_arm_cleanup'
worker=None;sim=None
failure_stage='failed';failure_reason='Simulator exited without a final result'
def stop(*_):raise KeyboardInterrupt()
signal.signal(signal.SIGTERM,stop)
try:
    with (out.parent/(a.id+'.log')).open('w') as log,(out.parent/(a.id+'.api.log')).open('w') as api_log:
        sim=subprocess.Popen(['docker','exec','-u','0','-e',f'SPOT_HOST_UID={os.getuid()}',
          '-e',f'SPOT_HOST_GID={os.getgid()}','-e','ISAACSIM_HOST='+os.environ.get('ISAACSIM_HOST',''),a.container,'timeout','--signal=TERM','--kill-after=20',str(a.wall_limit),
          '/isaac-sim/python.sh',remote+'/factory_trial.py','--id',a.id,'--reasoner',a.reasoner,'--condition',a.condition,
          '--material',a.material,'--items',str(a.items),'--layout',a.layout,'--background',a.background,
          '--placement',a.placement,'--placement-seed',str(a.placement_seed),
          '--scene-style',a.scene_style,'--motion-profile',a.motion_profile,
          '--carrier-style',a.carrier_style,
          '--factory-scene',a.factory_scene,'--seconds',str(a.seconds),'--max-wall',str(a.wall_limit-20),*(['--workshop'] if a.workshop else []),*(['--offline-assets'] if a.offline_assets else []),*(['--spot-asset',a.spot_asset] if a.spot_asset else []),*(['--spot-policy',a.spot_policy] if a.spot_policy else []),*(['--interactive'] if a.interactive else []),*(['--livestream'] if a.livestream else []),*(['--record-video'] if a.record_video else [])],stdout=log,stderr=subprocess.STDOUT)
        if a.reasoner=='er2':
            python=root.parents[2]/'실습 4편 Embodied Reasoning을 로봇 행동으로 연결하기/Gemini 로봇 실행/.venv/bin/python'
            worker=subprocess.Popen([str(python),str(root/'model_worker.py'),a.id,'--seconds',str(a.wall_limit)],stdout=api_log,stderr=subprocess.STDOUT)
        while sim.poll() is None:
            time.sleep(5)
            if (out/'status.json').exists():
                s=json.loads((out/'status.json').read_text());print(json.dumps(s,ensure_ascii=False),flush=True)
            if worker and worker.poll() not in (None,0):raise RuntimeError('ER2 worker exited; inspect API log')
except BaseException as exc:
    failure_stage='interrupted' if isinstance(exc,(KeyboardInterrupt,InterruptedError)) else 'failed'
    failure_reason=repr(exc)
    raise
finally:
    if sim and sim.poll() is None and (out/'pid').exists():
        pid=int((out/'pid').read_text());code=f'from pathlib import Path; import os,signal; p=Path("/proc/{pid}/cmdline"); c=p.read_bytes() if p.exists() else b""; os.kill({pid},signal.SIGTERM) if b"spot_arm_cleanup/factory_trial.py" in c and {a.id.encode()!r} in c else None'
        subprocess.run(['docker','exec','-u','0',a.container,'/isaac-sim/python.sh','-c',code],timeout=20)
    if worker and worker.poll() is None:worker.terminate();worker.wait(timeout=20)
    if sim:
        try:sim.wait(timeout=30)
        except subprocess.TimeoutExpired:sim.terminate()
    subprocess.run(['docker','exec','-u','0',a.container,'chown','-R',f'{os.getuid()}:{os.getgid()}',remote+'/outputs/'+a.id],check=False,timeout=20)
    if out.exists() and not (out/'result.json').exists():
        previous={}
        try:previous=json.loads((out/'status.json').read_text())
        except (FileNotFoundError,json.JSONDecodeError):pass
        previous.update(stage=failure_stage,error=failure_reason,updated_at=time.time(),
                        simulator_exit_code=sim.returncode if sim else None,final_result_available=False)
        temporary=out/'status.runner.tmp'
        temporary.write_text(json.dumps(previous,indent=2));temporary.replace(out/'status.json')
if not (out/'result.json').exists():raise RuntimeError(f'Run did not finish: {out}')
print((out/'result.json').read_text())
