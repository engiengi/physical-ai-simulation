"""G1 teacher collection, synchronized data export, N1.6 training and evaluation."""

from pathlib import Path as _RunPath
import sys as _run_sys
_run_sys.path.insert(0, str(next(p for p in _RunPath(__file__).resolve().parents if (p / "course_runs.py").is_file())))
from course_runs import new_output, latest_output

import argparse
from collections import Counter, defaultdict
import csv
import os
from pathlib import Path
import random
import signal
import socket
import subprocess
import sys
import time

from g1_course_common import ROOT, cp, read, save, digest, stop_owned, share_data_read_access
from factory.output_paths import prepare_output_directory

CONFIG = ROOT/'configs/g1_course.json'
ARENA = '/workspaces/isaaclab_arena'
GROOT = ARENA+'/submodules/Isaac-GR00T'
CONTAINER = 'physical-ai-factory-arena'
STEPS = (500, 1000, 1500, 2000)


def docker(args):
    codec = ROOT/'.runtime/g1_official_n16/torchcodec_src/src'
    paths = ([cp(codec)] if codec.exists() else []) + ['/opt/groot_deps', GROOT, ARENA]
    return ['docker','exec','-e','PYTHONUNBUFFERED=1','-e','NO_ALBUMENTATIONS_UPDATE=1',
        '-e','TOKENIZERS_PARALLELISM=false','-e','OMP_NUM_THREADS=4','-e','OPENBLAS_NUM_THREADS=1',
        '-e','PYTHONPATH='+':'.join(paths),'-w',ARENA,CONTAINER,'setsid','--wait','/isaac-sim/python.sh',*map(str,args)]


def verify_files(root, files):
    for name, expected in files.items():
        if digest(root/name) != expected:
            raise ValueError('File hash mismatch: '+str(root/name))


def verify_base(config):
    base=config['base_container_path']
    files=config['base_files']
    output=subprocess.check_output(['docker','exec',CONTAINER,'sha256sum',
        *(base+'/'+name for name in files)],text=True)
    actual={line.split(maxsplit=1)[1].strip():line.split()[0]
            for line in output.splitlines()}
    if actual!={base+'/'+name:sha for name,sha in files.items()}:
        raise ValueError('Initial model differs from the course checkpoint')


def verify_dataset(data, contract=None):
    manifest = read(data/'manifest.json')
    if not manifest['all_demonstrations_fresh_physical_execution']:
        raise ValueError('Fresh teacher demonstrations required')
    actual = digest(data/'samples.jsonl')
    if actual != manifest['samples_sha256']:
        raise ValueError('Dataset sample hash mismatch')
    episodes = {e['episode']:e for e in manifest['episodes']}
    for e in episodes.values():
        path = (data/e['trajectory']).resolve()
        path.relative_to(data.resolve())
        if digest(path) != e['trajectory_sha256']:
            raise ValueError('Trajectory hash mismatch: '+e['episode'])
    counts = Counter(e['variant'] for e in episodes.values())
    if any(counts[v]<40 for v in ('normal','open_cut_top')):
        raise ValueError('Collect at least 40 accepted demonstrations per carton type')
    images = {}; n=0
    with (data/'samples.jsonl').open() as stream:
        for line in stream:
            row=__import__('json').loads(line); n+=1
            if row['episode'] not in episodes: raise ValueError('Unknown source episode')
            image=(data/row['image']).resolve();image.relative_to(data.resolve())
            if image not in images:images[image]=digest(image)
            if images[image]!=row['image_sha256']:raise ValueError('RGB hash mismatch')
            if abs(row['image_capture_time_s']-row['simulation_time_s'])>1e-6:
                raise ValueError('Image/state timestamp mismatch')
            if len(row['state'])!=43 or len(row['actions'])!=50 or any(len(r)!=50 for r in row['actions']):
                raise ValueError('Raw state/action shape mismatch')
    if contract:
        if (len(episodes)!=contract['episodes'] or n!=contract['samples']
                or actual!=contract['samples_sha256'] or counts!=contract['by_variant']):
            raise ValueError('Provided dataset differs from the course dataset')
    return dict(episodes=len(episodes),samples=n,by_variant=dict(counts),verified_images=len(images),
                samples_sha256=actual,status='passed')


def check_runtime(config):
    for name,expected in config['upstream_files'].items():
        actual=subprocess.check_output(['docker','exec',CONTAINER,'sha256sum',GROOT+'/'+name],text=True).split()[0]
        if actual!=expected:raise ValueError('GR00T source version mismatch: '+name)
    code='''import torch, torchcodec, transformers, accelerate, pandas, pyarrow
from torchcodec.decoders import VideoDecoder
import gr00t.experiment.launch_finetune
print('Training runtime ready:', 'torch',torch.__version__,'torchcodec',torchcodec.__version__)
assert torch.cuda.is_available(), 'CUDA unavailable'
print('GPU:',torch.cuda.get_device_name(0))
'''
    subprocess.run(docker(['-c',code]),check=True)


def execute(study, name, command, *, container=None, child=None, hook=None, max_minutes=None):
    save(study/(name+'_command.json'),command)
    log=study/(name+'.log')
    if log.exists():log=study/(name+f'_{time.time_ns()}.log')
    with log.open('x') as stream:
        proc=subprocess.Popen(command,cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT)
        started=time.time()
        try:
            while proc.poll() is None:
                if max_minutes is not None and time.time()-started>max_minutes*60:raise InterruptedError('Training time budget reached; inspect saved checkpoints before restarting')
                if hook:hook()
                state=dict(status='running',phase=name,elapsed_s=round(time.time()-started),log=str(log.relative_to(ROOT)))
                if child and (child/'status.json').exists():state['progress']=read(child/'status.json')
                save(study/'status.json',state)
                if (study/'STOP').exists():raise InterruptedError('STOP file found')
                print(f'{name}: {state["elapsed_s"]} s | {log.name}',flush=True)
                time.sleep(10)
            if proc.returncode:raise RuntimeError(f'{name} failed; read {log}')
            if hook:hook()
        except BaseException as exc:
            if proc.poll() is None:
                if container and child:stop_owned(container,child)
                proc.terminate()
                try:proc.wait(timeout=90)
                except subprocess.TimeoutExpired:raise RuntimeError('Child cleanup timed out; inspect container processes') from exc
            save(study/'status.json',dict(status='interrupted' if isinstance(exc,(KeyboardInterrupt,InterruptedError)) else 'failed',
                phase=name,error=str(exc),log=str(log.relative_to(ROOT))))
            raise
    save(study/'status.json',dict(status='completed',phase=name,elapsed_s=round(time.time()-started)))


def prepare(study, source):
    study=new_output(study,create=False)
    config=read(CONFIG)
    share_data_read_access(ROOT/config['teacher'])
    if source=='provided':share_data_read_access(ROOT/config['data'])
    if source=='provided':proof=verify_dataset(ROOT/config['data'],config['data_contract'])
    else:proof=None
    verify_base(config)
    verify_files(ROOT,config['controller_files'])
    prepare_output_directory(study)
    save(study/'study.json',dict(source=source,config=config,data_verification=proof))
    save(study/'status.json',dict(status='prepared',phase='data_preparation'))
    for stage,items in config['evaluation'].items():
        if stage in ('development','confirmation'):save(study/(stage+'.json'),items)
    print('Prepared:',study)


def dataset(study, saved):
    return ROOT/saved['config']['data'] if saved['source']=='provided' else latest_output(study/'raw_data')


def convert(study,saved):
    data=dataset(study,saved)
    share_data_read_access(data)
    proof=verify_dataset(data,saved['config']['data_contract'] if saved['source']=='provided' else None)
    save(study/'source_data_check.json',proof)
    check_runtime(saved['config'])
    target=latest_output(study/'dataset')
    if target.exists():
        complete=(target/'status.json').is_file() and read(target/'status.json')['status']=='completed'
        unchanged=complete and read(target/'manifest.json')['source_manifest_sha256']==digest(data/'manifest.json')
        if not unchanged:target=new_output(study/'dataset',create=False)
    if not target.exists():
        execute(study,'export',docker(['/factory/experiments/export_g1_official_lerobot.py',
            '--source',cp(data),'--output',cp(target)]),container=CONTAINER,child=target)
    execute(study,'data_check',docker(['/factory/experiments/audit_g1_official_lerobot.py',
        '--data',cp(target),'--output',cp(study/'data_check.json')]),container=CONTAINER,child=study/'data_check.json')
    if read(study/'data_check.json')['status']!='passed':raise ValueError('Data check failed')
    manifest=read(target/'manifest.json')
    print('Data check passed:',manifest['source_episodes'],'demonstrations;',manifest['clips'],'input/action chunks')


def training_command(study, config):
    t=config['training']
    return docker([GROOT+'/gr00t/experiment/launch_finetune.py',
        '--base-model-path',config['base_container_path'],'--dataset-path',cp(study/'dataset/train'),
        '--output-dir',cp(study/'training'),
        '--modality-config-path',ARENA+'/isaaclab_arena_gr00t/embodiments/g1/g1_sim_wbc_data_config.py',
        '--embodiment-tag','NEW_EMBODIMENT','--num-gpus','1',
        '--no-tune-llm','--tune-visual','--tune-projector','--tune-diffusion-model',
        '--global-batch-size',t['microbatch'],'--gradient-accumulation-steps',t['accumulation'],
        '--learning-rate',t['learning_rate'],'--weight-decay',t['weight_decay'],'--warmup-ratio',t['warmup_ratio'],
        '--max-steps',t['steps'],'--save-steps','500','--save-total-limit','2',
        '--dataloader-num-workers','2','--shard-size','32','--episode-sampling-rate','1.0',
        '--num-shards-per-epoch','10000','--no-use-wandb',
        '--color-jitter-params','brightness','0.3','contrast','0.4','saturation','0.5','hue','0.08'])


def archive_checkpoints(study):
    code='''import os,sys
from pathlib import Path
src,dst=map(Path,sys.argv[1:])
tmp=dst.with_name(dst.name+'.partial');tmp.mkdir(parents=True,exist_ok=True)
for f in src.iterdir():
 if f.is_file() and (f.suffix in ('.json','.safetensors') or f.name=='initial_actions.npz'):
  target=tmp/f.name
  if not target.exists():os.link(f,target)
for n in ('statistics.json','embodiment_id.json','processor_config.json','config.json'):
 if not (tmp/n).exists():raise ValueError('Incomplete checkpoint: '+n)
tmp.rename(dst)
'''
    for step in STEPS:
        src=latest_output(study/'training')/f'checkpoint-{step}'
        dst=latest_output(study/'inference_checkpoints')/f'checkpoint-{step}'
        if dst.exists() or not (src/'trainer_state.json').exists() or not (src/'processor_config.json').exists():continue
        if not list(src.glob('*.safetensors')):continue
        subprocess.run(docker(['-c',code,cp(src),cp(dst)]),check=True)


def train(study,saved,smoke_steps=None,max_minutes=None):
    if read(study/'data_check.json')['status']!='passed':raise ValueError('Run inspect first')
    config=saved['config'];check_runtime(config)
    verify_base(config)
    if smoke_steps is not None:
        if not 1<=smoke_steps<=50:raise ValueError('Smoke training must be 1..50 updates')
        new_output(study/'training_smoke',create=False)
        command=training_command(study,config)
        command[command.index('--max-steps')+1]=str(smoke_steps)
        command[command.index('--output-dir')+1]=cp(study/'training_smoke')
        execute(study,'training_smoke',command,container=CONTAINER,child=study/'training_smoke',max_minutes=max_minutes)
        save(new_output(study/'smoke_summary.json',directory=False),dict(status='completed',optimizer_updates=smoke_steps,scope='data/gradient check; no performance claim'))
        return
    new_output(study/'training',create=False)
    new_output(study/'inference_checkpoints')
    execute(study,'training',training_command(study,config),container=CONTAINER,child=study/'training',
        hook=lambda:archive_checkpoints(study),max_minutes=max_minutes)
    weights={}
    for step in STEPS:
        folder=latest_output(study/'inference_checkpoints')/f'checkpoint-{step}'
        # Read as the container UID that created mode-0600 safetensors.
        raw=subprocess.check_output(docker(['-c',
            'import hashlib,json,sys;from pathlib import Path;print(json.dumps({p.name:hashlib.file_digest(p.open("rb"),"sha256").hexdigest() for p in Path(sys.argv[1]).glob("*.safetensors")}))',cp(folder)]),text=True)
        weights[str(step)]=__import__('json').loads(raw.strip().splitlines()[-1])
        if not weights[str(step)]:raise ValueError('Missing checkpoint '+str(step))
    save(new_output(study/'training_summary.json',directory=False),dict(status='completed',optimizer_updates=2000,
        trained=['vision','projector','diffusion'],frozen=['language','Homie'],weights=weights))


def models(study,config,stage):
    base=dict(label='baseline',checkpoint=config['base_container_path'])
    if stage=='development':return [base]+[dict(label=f'checkpoint_{s}',checkpoint=cp(study/'inference_checkpoints'/f'checkpoint-{s}')) for s in STEPS]
    return [base,read(study/'selection.json')['selected']]


def selected_model(rows):
    scores={f'checkpoint_{s}':sum(bool(r['upright_success']) for r in rows if r['model']==f'checkpoint_{s}') for s in STEPS}
    return max(STEPS,key=lambda s:(scores[f'checkpoint_{s}'],-s)),scores


def evaluate(study,saved,stage):
    if read(study/'training_summary.json')['status']!='completed':raise ValueError('Complete training first')
    config=saved['config'];items=config['evaluation'][stage]
    if read(study/(stage+'.json'))!=items:raise ValueError('Evaluation conditions changed')
    records=[]
    stage_root=new_output(study/'evaluation'/stage)
    results_path=new_output(study/(stage+'_results.json'),directory=False)
    for index,case in enumerate(items):
        ordered=models(study,config,stage);random.Random(952+index).shuffle(ordered)
        folder=stage_root/f'{index:03d}'
        plan=dict(purpose='G1 box transfer',models=ordered,horizons=[50],variants=[case['variant']],
            trials=[case['recipe']],carton_size_m=config['evaluation']['carton_size_m'])
        path=stage_root/f'{index:03d}_plan.json';save(path,plan)
        if folder.exists():
            state=read(folder/'status.json')
            if state['status']!='completed' or read(folder/'plan.json')!=plan:
                raise ValueError('Incomplete or changed evaluation: '+str(folder))
        else:
            with socket.socket() as sock:sock.bind(('127.0.0.1',0));port=sock.getsockname()[1]
            execute(study,f'{stage}_{index:03d}',[sys.executable,'scripts/g1_course_evaluate.py',
                '--plan',str(path),'--output',str(folder),'--port',str(port)],child=folder)
            state=read(folder/'status.json')
        if len(state['results'])!=len(ordered):raise ValueError('Missing paired evaluation')
        for r in state['results']:
            expected=({k:v for k,v in config['base_files'].items() if k.endswith('.safetensors')}
                if r['model']=='baseline' else read(study/'training_summary.json')['weights'][r['model'].split('_')[1]])
            if r['weights_sha256']!=expected:raise ValueError('Evaluation checkpoint changed')
            records.append(dict(r,stage=stage,condition_id=case['recipe']['condition_id']))
        save(results_path,records)
    if stage=='development':
        step,scores=selected_model(records)
        selected=dict(label=f'checkpoint_{step}',checkpoint=cp(study/'inference_checkpoints'/f'checkpoint-{step}'))
        save(new_output(study/'selection.json',directory=False),dict(selected=selected,scores=scores,criterion='delivery_and_upright',tie_break='earliest_step'))
        link=new_output(study/'selected_checkpoint',create=False)
        link.symlink_to(latest_output(study/'inference_checkpoints').relative_to(study)/f'checkpoint-{step}')
        print('Selected:',selected['label'])
    report(study)


def report(study):
    rows=[]
    for stage in ('development','confirmation'):
        path=study/(stage+'_results.json')
        if path.exists():rows+=read(path)
    groups=defaultdict(lambda:dict(n=0,delivery=0,upright=0))
    for row in rows:
        g=groups[(row['stage'],row['model'],row['variant'])]
        g['n']+=1;g['delivery']+=int(row['success']);g['upright']+=int(row['upright_success'])
    summary=[dict(stage=s,model=m,variant=v,**g) for (s,m,v),g in sorted(groups.items())]
    save(new_output(study/'comparison.json',directory=False),summary)
    with new_output(study/'comparison.csv',directory=False).open('w') as stream:
        writer=csv.DictWriter(stream,fieldnames=['stage','model','variant','n','delivery','upright'])
        writer.writeheader();writer.writerows(summary)
    for row in summary:print(row)


def teacher(study,saved,command,accept=False,livestream=False,collection_plan=None):
    if saved['source']!='own':raise ValueError('Prepare an own-data study')
    references=ROOT/saved['config']['teacher']
    base=[sys.executable,'scripts/g1_course_teacher.py','--references',str(references),
          '--quality-reference',str(references/'quality_reference.json')]
    if livestream:base+=['--livestream']
    if command=='preview':
        target=new_output(study/'preview',create=False)
        execute(study,'preview',base+['--phase','pilot','--output',str(target),
            '--only-case','000_open_cut_top_nominal','--only-case','000_normal_nominal'],child=target)
    elif command=='collect':
        if not accept:raise ValueError('Review the live preview, then pass --accept-preview')
        state=read(study/'preview/status.json')
        if state['status']!='completed' or len(state['results'])!=2 or not all(r['quality_screen_passed'] for r in state['results']):
            raise ValueError('Both preview demonstrations must pass quality checks')
        save(study/'preview_review.json',dict(approved_for_expanded_collection=True,carry_hold_mode='reference',
            teacher_source_sha256=read(study/'preview/protocol.json')['source_sha256']))
        prior=sorted(study.glob('collection_*'));target=study/f'collection_{len(prior)+1:02d}'
        command=base+['--phase','collect','--output',str(target),'--pilot-review',str(study/'preview_review.json'),
            '--variation-seed',str(73117+len(prior)*1000)]
        if collection_plan:command+=['--collection-plan',str(latest_output(collection_plan))]
        if prior:command+=['--prior-collections',*map(str,prior)]
        execute(study,target.name,command,child=target)
        print('Accepted counts:',read(target/'status.json')['by_variant'])
    elif command=='seal':
        if not accept:raise ValueError('Review quality reports, then pass --accept-quality')
        from g1_course_collection_helpers import verified_prior_episodes
        prior=sorted(study.glob('collection_*'))
        if not prior:raise ValueError('Collect demonstrations first')
        hashes=read(study/'preview_review.json')['teacher_source_sha256']
        recovered=verified_prior_episodes(prior,hashes)
        save(study/'quality_review.json',dict(approved_for_training=True,review_scope='quality-passed complete physical teacher demonstrations',
            approved_trajectory_sha256=[r['trajectory_sha256'] for r in recovered['rows']],teacher_source_sha256=hashes,
            allow_completed_episodes_from_incomplete_collections=True))
        raw=new_output(study/'raw_data',create=False)
        execute(study,'seal',[sys.executable,'scripts/g1_course_seal.py','--collections',*map(str,prior),
            '--review',str(study/'quality_review.json'),'--output',str(raw)],child=raw)


def main():
    os.umask(0o002)
    def interrupt(*_):raise InterruptedError('Operator interruption')
    signal.signal(signal.SIGTERM,interrupt)
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('command',choices=['prepare','check-runtime','preview','collect','seal','inspect','train','evaluate','report','status'])
    p.add_argument('--study',type=Path,required=True)
    p.add_argument('--source',choices=['provided','own'],default='provided')
    p.add_argument('--stage',choices=['development','confirmation'],default='development')
    p.add_argument('--livestream',action='store_true')
    p.add_argument('--collection-plan',type=Path)
    p.add_argument('--smoke-steps',type=int)
    p.add_argument('--max-minutes',type=float)
    p.add_argument('--accept-preview',action='store_true');p.add_argument('--accept-quality',action='store_true')
    a=p.parse_args();study=a.study.resolve();study.relative_to((ROOT/'outputs/student').resolve())
    if a.livestream and a.command in ('preview', 'collect'):
        from factory.live_practice import require_stream_host
        require_stream_host(p)
    if a.max_minutes is not None and (not __import__('math').isfinite(a.max_minutes) or a.max_minutes<=0):p.error('max-minutes must be positive')
    if a.command=='prepare':prepare(study,a.source);return
    study=latest_output(study)
    saved=read(study/'study.json')
    if a.command=='check-runtime':check_runtime(saved['config'])
    elif a.command in ('preview','collect','seal'):teacher(study,saved,a.command,a.accept_preview or a.accept_quality,a.livestream,a.collection_plan)
    elif a.command=='inspect':convert(study,saved)
    elif a.command=='train':train(study,saved,a.smoke_steps,a.max_minutes)
    elif a.command=='evaluate':evaluate(study,saved,a.stage)
    elif a.command=='report':report(study)
    else:print(__import__('json').dumps(read(study/'status.json'),indent=2))


if __name__=='__main__':main()
