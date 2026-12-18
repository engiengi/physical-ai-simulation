"""Prepare the production carton and run independent learned loading.

No model training, humanoid policy execution, autonomous supply or AMR transport
is implied. The box is initialized at the loading fixture before every attempt.
"""

from pathlib import Path as _RunPath
import sys as _run_sys
_run_sys.path.insert(0, str(next(p for p in _RunPath(__file__).resolve().parents if (p / "course_runs.py").is_file())))
from course_runs import new_output, latest_output

import argparse
import json
from pathlib import Path
import subprocess
import sys
import time
import signal
import os

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from factory.output_paths import prepare_output_directory


def scene_args(output):
    return ['--prepare-only','--g1','--inspection','--sensor-handoffs',
            '--supply-contact-evidence','--production-fixtures','--wide-jaws',
            '--large-tote','--arm-height-offset','.12','--carton-size','.2','.2','.2',
            '--output',output]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--server',default='http://127.0.0.1:18772')
    p.add_argument('--episodes',type=int,default=1)
    p.add_argument('--steps',type=int,default=650)
    p.add_argument('--seed',type=int,default=143)
    p.add_argument('--livestream',action='store_true',help='Observe actual Isaac Sim through Streaming Client; wait for each trial')
    p.add_argument('--record-video',action='store_true',help='Optionally save frames and encode a replay video')
    p.add_argument('--action-steps',type=int,default=10,help='Execute this many predicted actions before observing again (1..50)')
    p.add_argument('--source',type=Path,help='Reuse a prepared scene from this project instead of rebuilding it')
    a=p.parse_args()
    if not 1<=a.action_steps<=50:p.error('--action-steps must be 1..50')
    if not 1<=a.episodes<=50 or not 1<=a.steps<=2000:p.error('Invalid bounded evaluation size')
    out=a.output.resolve();out.relative_to(ROOT/'outputs')
    out=new_output(out)
    prepare_output_directory(out)
    state={'status':'running','started_at':time.time(),'planned_trials':a.episodes}
    def interrupted(*_):raise InterruptedError('Operator stopped loading practice')
    signal.signal(signal.SIGTERM,interrupted)
    signal.signal(signal.SIGINT,interrupted)
    def save():
        state['updated_at']=time.time()
        temp=out/'status.tmp';temp.write_text(json.dumps(state,indent=2));temp.replace(out/'status.json')
    def cp(path):return '/factory/'+str(path.relative_to(ROOT))
    def sim(name,args):
        state['phase']=name;save()
        cmd=['docker','exec',*sum((['-e',key+'='+os.environ[key]] for key in ['ISAACSIM_HOST','ISAACSIM_SIGNAL_PORT','ISAACSIM_STREAM_PORT'] if key in os.environ),[]),'-w','/factory','physical-ai-factory-dev',
             '/isaac-sim/python.sh','experiments/'+name+'.py',*args]
        (out/(name+'_command.json')).write_text(json.dumps(cmd,indent=2))
        with (out/(name+'.log')).open('x') as log:
            process=subprocess.Popen(cmd,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
            started=time.monotonic()
            try:
                while process.poll() is None:
                    if (out/'STOP').exists():raise InterruptedError('STOP requested')
                    if not (a.livestream and name=='evaluate_cube_policy') and time.monotonic()-started>max(600,a.episodes*600):raise TimeoutError(name)
                    rows=out/'run/episodes.json'
                    if rows.exists():state['completed_trials']=len(json.loads(rows.read_text()))
                    save();time.sleep(5)
                if process.returncode:raise RuntimeError(name+' exited '+str(process.returncode))
            except BaseException:
                target=args[args.index('--output')+1].encode()
                cleanup="""import os,signal
from pathlib import Path
target=TARGET
for path in Path('/proc').glob('[0-9]*/cmdline'):
 try:
  argv=path.read_bytes().split(b'\\0')
  if b'--output' in argv and argv[argv.index(b'--output')+1]==target:
   os.kill(int(path.parent.name),signal.SIGTERM)
 except (OSError,ValueError,IndexError):pass
""".replace('TARGET',repr(target))
                subprocess.run(['docker','exec','physical-ai-factory-dev','/isaac-sim/python.sh','-c',cleanup],timeout=30,check=True)
                process.wait(timeout=45)
                raise
    try:
        scene=latest_output(a.source) if a.source else out/'scene';run=out/'run'
        scene.relative_to(ROOT/'outputs')
        if not a.source:sim('industrial_loading_cell',scene_args(cp(scene)))
        prepared=json.loads((scene/'summary.json').read_text())
        if prepared.get('error') or prepared['status']!='scene_prepared':
            raise RuntimeError('Production loading scene was not prepared')
        sim('evaluate_cube_policy',['--source',cp(scene),'--output',cp(run),
            '--server',a.server,'--episodes',str(a.episodes),'--steps',str(a.steps),'--action-steps',str(a.action_steps),
            '--record-video' if a.record_video else '--no-record-video',
            '--seed',str(a.seed),'--production-fixtures','--sensor-handoffs',
            *(['--livestream','--wait-for-start','--hold-gui'] if a.livestream else [])])
        summary=json.loads((run/'summary.json').read_text())
        if summary.get('error'):raise RuntimeError(summary['error'])
        if a.record_video:
            state['phase']='encoding';save()
            subprocess.run([sys.executable,'scripts/encode_run.py',str(run.relative_to(ROOT)),
                            '--label','Independent PI05 loading | production carton | RGB-D acceptance'],cwd=ROOT,check=True)
        rows=json.loads((run/'episodes.json').read_text())
        if len(rows)!=a.episodes:raise RuntimeError('Incomplete trial list')
        state.update(status='completed',phase='completed',completed_trials=len(rows),
                     successes=sum(r['success'] for r in rows),
                     transport_executed=False,teacher_executed=False,record_video=a.record_video,action_steps=a.action_steps)
        save()
        print(json.dumps(state))
    except BaseException as exc:
        state.update(status='interrupted' if isinstance(exc,(KeyboardInterrupt,InterruptedError)) else 'failed',error=repr(exc));save()
        raise


if __name__=='__main__':main()
