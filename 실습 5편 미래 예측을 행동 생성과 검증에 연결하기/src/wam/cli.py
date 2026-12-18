"""Stable user commands. No paid infrastructure is created by this CLI."""
import argparse
import json
import os
import re
import shlex
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

def catalog():
    return json.loads((ROOT/'configs/experiments/catalog.json').read_text())

def profile(machine):
    defaults = {
        'workstation': {'root':str(ROOT), 'python':'.venv_lab/bin/python'},
        'spark': {'root':str(ROOT), 'ssh':'', 'python':'.venv_tau0_spark/bin/python'},
        'brev': {'root':str(ROOT), 'python':'.venv_dreamzero/bin/python'}}
    path = ROOT/'configs/machines/local.json'
    if path.exists():
        for key,value in json.loads(path.read_text()).items(): defaults.setdefault(key,{}).update(value)
    return defaults[machine]

def env_python(machine, model, kind='offline'):
    prof = profile(machine)
    key = f'{model}_python'
    if key in prof: return str(Path(prof['root'])/prof[key])
    if machine == 'spark':
        name = '.venv_openwam_spark' if model == 'openwam' else '.venv_tau0_spark' if model.startswith('tau0') else '.venv_dreamzero'
    elif machine == 'workstation' and kind == 'closed-loop': name = '.venv_libero'
    else: return str(Path(prof['root'])/prof['python'])
    return str(Path(prof['root'])/name/'bin/python')

def valid_id(value):
    if not re.fullmatch(r'[A-Za-z0-9_-]+',value): raise ValueError('Invalid run ID')
    return value

def command(a):
    spec = catalog()[a.experiment]
    if spec['status'] != 'available': raise ValueError(spec['reason'])
    machine = a.machine or spec['machine']
    output = f'outputs/runs/{a.experiment}/{valid_id(a.run_id)}'
    if a.action == 'serve':
        model=spec['model']; mod='wam.workflows.serve'
        args=[model,'--artifacts',f'outputs/runs/_servers/{model}','--execute']
        if model=='openwam':
            args += ['--config',str(Path(profile(machine)['root'])/'configs/models/openwam_inference.yaml'),
                     '--video-fps','8' if a.experiment=='openwam-attention' else '2.5']
            args += ['--inference-horizon','10'] if a.experiment=='openwam-stove' else []
        if a.port: args+=['--port',str(a.port)]
    elif a.action == 'run' and spec['kind']=='offline':
        model=spec['model'];mod='wam.workflows.run_'+model
        args=['--observation',a.observation or spec['observation'],'--output',output,
              '--config',f'configs/models/{model}.yaml']
        if a.server: args+=['--server',a.server]
        if a.artifact_root: args+=['--artifact-root',a.artifact_root,'--server-artifacts',a.artifact_root]
        if model=='tau0_simulator':
            if not a.actions: raise ValueError('tau0-simulator requires --actions from a real VAM run')
            args+=['--actions',a.actions]
        if model=='dreamzero' and not a.artifact_root: raise ValueError('DreamZero requires a client-visible --artifact-root to collect native videos')
        if model!='dreamzero' and not a.artifact_root:
            suffix='outputs/runs/_servers/openwam' if model=='openwam' else f'outputs/runs/_server_exports/{a.experiment}/{a.run_id}'
            artifacts=str(Path(profile(machine)['root'])/suffix)
            args+=['--artifact-root',artifacts,'--server-artifacts',artifacts]
    else:
        model=spec['model'];mod=spec['module'];args=['--output',output]
        if a.experiment=='openwam-stove':
            args+=['--trials','5','--port',str(a.port or 18848),
                   '--clock-host',a.clock_host or 'local']
        elif a.experiment=='dreamzero-closed-loop':
            args+=['--episodes','1','--scenes','1','2','3','--port',str(a.port or 6000),'--execute']
        elif a.experiment=='openwam-attention':
            if not a.extra: raise ValueError('Attention requires checkpoint/mode settings; see 실습5편_실행매뉴얼.pdf (OpenWAM Attention)')
            args+=['--tasks','adjust_bottle','--episodes','5','--record-inputs','--port',str(a.port or 18848),'--execute']
    if '--output' in a.extra:raise ValueError('Use --run-id; output is controlled by the experiment workflow')
    args += a.extra
    python=env_python(machine,model,spec['kind'] if a.action=='run' else 'offline')
    if a.experiment=='openwam-attention' and a.action=='run': python=str(Path(profile(machine)['root'])/'.venv_robotwin/bin/python')
    return machine,[python,str(Path(profile(machine)['root'])/'lab.py'),'_module',mod,*args],output

def launch(machine,cmd,execute=False):
    prof=profile(machine)
    here=Path(prof['root']).resolve()==ROOT
    if machine=='spark' and prof.get('ssh') and not here:
        cmd=['ssh',prof['ssh'],f'cd {shlex.quote(prof["root"])} && '+shlex.join(cmd)]
    print(shlex.join(cmd),flush=True)
    if execute:
        env={**os.environ,'PYTHONUNBUFFERED':'1'}
        if machine=='workstation': env.update(MUJOCO_GL='egl',PYOPENGL_PLATFORM='egl')
        env.pop('PYTHONPATH',None)  # Do not leak the workstation ROS environment into model clients.
        subprocess.run(cmd,cwd=ROOT,env=env,check=True)

def main(argv=None):
    argv=list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0]=='_module':
        import runpy
        mod=argv[1]
        if not mod.startswith('wam.'): raise ValueError('Only wam modules may be dispatched')
        sys.argv=[mod,*argv[2:]];runpy.run_module(mod,run_name='__main__');return
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest='action',required=True)
    sub.add_parser('list')
    doc=sub.add_parser('doctor');doc.add_argument('--machine',choices=['workstation','spark','brev'],default='workstation')
    for action in ('run','serve','prepare','report','sync'):
        q=sub.add_parser(action);q.add_argument('experiment',choices=list(catalog()))
        q.add_argument('--machine',choices=['workstation','spark','brev'])
        q.add_argument('--execute',action='store_true',help='Without this option, show the plan only')
        q.add_argument('--run-id',default=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ'))
        q.add_argument('--source',type=Path);q.add_argument('--observation');q.add_argument('--actions')
        q.add_argument('--final',action='store_true',help='Sync the published final bundle instead of a run')
        q.add_argument('--server');q.add_argument('--port',type=int);q.add_argument('--artifact-root')
        q.add_argument('--clock-host',help="Stove model host: local or an SSH alias")
        q.add_argument('--from',dest='from_machine',choices=['spark'],default='spark')
    a,extra=p.parse_known_args(argv)
    a.extra=extra[1:] if extra[:1]==['--'] else extra
    if a.action=='list':
        for key,s in catalog().items():
            print(f'{key:28} {s["machine"]:12} {s["status"]:10} {s["title"]}')
        return
    if a.action=='doctor':
        prof=profile(a.machine)
        if a.machine=='spark' and Path(prof['root']).resolve()!=ROOT:
            launch('spark',['python3',str(Path(prof['root'])/'lab.py'),'doctor','--machine','spark'],True);return
        checks={'root':str(ROOT),'machine':a.machine,'catalog_entries':len(catalog()),
                'environments':{m:Path(env_python(a.machine,m)).is_file() for m in ['openwam','tau0_vam','dreamzero']},
                'upstreams':{m:(ROOT/'external'/m).is_dir() for m in ['openwam','tau0','dreamzero']},
                'note':'Environment presence is not proof of GPU/model inference readiness.'}
        try:
            gpu=subprocess.run(['nvidia-smi','--query-gpu=name,driver_version','--format=csv,noheader'],capture_output=True,text=True,timeout=15)
            checks['gpu_probe']={'returncode':gpu.returncode,'stdout':gpu.stdout.strip(),'stderr':gpu.stderr.strip()}
        except (OSError,subprocess.TimeoutExpired) as exc:checks['gpu_probe']={'error':str(exc)}
        print(json.dumps(checks,ensure_ascii=False,indent=2));return
    if a.action in ('run','serve'):
        machine,cmd,out=command(a)
        launch(machine,cmd,a.execute);return
    if a.action=='prepare':
        # Data/HF consent and model environments are explicit prerequisite steps.
        s=catalog()[a.experiment]
        if s['status']=='blocked': raise ValueError(s['reason'])
        machine=a.machine or s['machine'];model=s['model']
        jobs=[]
        if model=='openwam':
            if a.experiment=='openwam-attention':raise ValueError('Use the four pinned checkpoint downloads in 실습5편_실행매뉴얼.pdf (OpenWAM); LIBERO weights are not substituted.')
            jobs=[('wam.setup.download_models',['openwam_libero','--execute'])]
            if s['kind']=='offline':jobs += [('wam.datasets.prepare_openwam_libero',['--download'])]
        elif model.startswith('tau0'):
            jobs=[('wam.setup.download_models',['tau0','--execute']),('wam.setup.download_models',['wan22','--execute']),('wam.setup.configure_tau0',[])]
        else: jobs=[('wam.setup.download_models',['dreamzero','--skip-tensorrt','--execute'])]
        print('Environment/data approvals and task-specific inputs: 실습5편_실행매뉴얼.pdf (환경 준비)')
        for mod,args in jobs:launch(machine,[env_python(machine,model),str(Path(profile(machine)['root'])/'lab.py'),'_module',mod,*args],a.execute)
        return
    if a.action=='report':
        from wam.reporting.package import package
        source=(a.source or ROOT/'outputs/final'/a.experiment/'logs/native').resolve()
        if not source.is_dir():raise ValueError('Provide --source pointing to completed run output')
        if not a.execute:print(f'Build report from {source}; no model inference.');return
        dest=source.parent.parent if source.name=='native' and source.parent.name=='logs' else source/'presentation'
        package(a.experiment,source,dest);return
    if a.action=='sync':
        prof=profile('spark');valid_id(a.experiment)
        # Only an experiment subtree, never --delete or repository roots.
        subtree=f'outputs/final/{a.experiment}' if a.final else f'outputs/runs/{a.experiment}/{valid_id(a.run_id)}'
        src=f'{prof["ssh"]}:{prof["root"]}/{subtree}/'
        dest=ROOT/subtree
        cmd=['rsync','-a','--checksum',src,str(dest)+'/']
        print(shlex.join(cmd))
        if a.execute:dest.mkdir(parents=True,exist_ok=True);subprocess.run(cmd,check=True)

if __name__=='__main__':
    main()
