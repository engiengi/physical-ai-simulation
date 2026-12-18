"""Local PI05 action-expert adaptation from explicitly labelled offline demos.

Original checkpoint is read-only. Failed demonstrations are never training targets.
Training loss is not a robot execution success metric.
"""

from pathlib import Path as _RunPath
import sys as _run_sys
_run_sys.path.insert(0, str(next(p for p in _RunPath(__file__).resolve().parents if (p / "course_runs.py").is_file())))
from course_runs import new_output, latest_output

import argparse,collections,hashlib,json,random,sys,time,traceback
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--data',required=True);p.add_argument('--checkpoint',required=True)
p.add_argument('--output',required=True);p.add_argument('--steps',type=int,default=300)
p.add_argument('--batch-size',type=int,default=4);p.add_argument('--lr',type=float,default=5e-5)
p.add_argument('--max-minutes',type=float,help='Stop training at the next step boundary after this wall-time budget')
p.add_argument('--validate-every',type=int,default=0)
a=p.parse_args()
if a.max_minutes is not None and (not __import__('math').isfinite(a.max_minutes) or a.max_minutes<=0):p.error('max-minutes must be positive and finite')
if a.steps<1:p.error('steps must be positive')
root=Path(__file__).resolve().parents[1];out=Path(a.output)
out=new_output(out);data=latest_output(a.data)
(out/'training_source.py').write_bytes(Path(__file__).read_bytes())
(out/'command.json').write_text(json.dumps(sys.argv,indent=2))
summary=json.loads((data/'summary.json').read_text())
accepted={r['episode'] for r in summary['results'] if r['teacher_success']}
if len(accepted)<4:raise RuntimeError('At least four complete measured demonstrations required')
episodes=collections.defaultdict(list)
for row in map(json.loads,(data/'demonstrations.jsonl').read_text().splitlines()):
    if row['episode'] in accepted:episodes[row['episode']].append(row)
ordered=sorted(episodes);validation_ids=ordered[-2:];training_ids=ordered[:-2]
study_path=data/'study_protocol.json'
study=json.loads(study_path.read_text()) if study_path.exists() else None
if study:
    training_ids=[i for i in ordered if study['demonstration_conditions'][i]['split']=='train']
    validation_ids=[i for i in ordered if study['demonstration_conditions'][i]['split']=='validation']
    if len(training_ids)<study['training']['minimum_accepted_train'] or len(validation_ids)<study['training']['minimum_accepted_validation']:
        raise RuntimeError('Not enough physically accepted demonstrations in the fixed splits')
    (out/'study_protocol.json').write_bytes(study_path.read_bytes())
for values in episodes.values():
    if [r['step'] for r in values]!=list(range(len(values))):raise ValueError('Non-contiguous demonstration')
manifest={'base_checkpoint':a.checkpoint,'dataset':a.data,'training_episodes':training_ids,
    'validation_episodes':validation_ids,'failed_episodes_excluded':len(summary['results'])-len(accepted),
    'demonstrations_sha256':hashlib.sha256((data/'demonstrations.jsonl').read_bytes()).hexdigest(),
    'source':'offline traditional-controller demonstrations, not learned rollouts',
    'image_contract':'Isaac RGB -> vertical flip -> official LiberoProcessor H/W flip',
    'normalization':'unchanged base checkpoint processors', 'action_contract':'7D LIBERO delta, 20 Hz, 50-step chunks',
    'padding':'zero delta with open fingers after a completed demonstration',
    'training_steps':a.steps,'completed_optimizer_steps':0,
    'checkpoint_selection':'pending; no completed checkpoint',
    'eligible_for_planned_before_after_evaluation':False,
    'batch_size':a.batch_size,'learning_rate':a.lr,'seed':100,
    'robot_evaluation_completed':False,'factory_production_completed':False,
    'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
if study:
    manifest.update(study_id=study['study_id'],study_protocol_sha256=hashlib.sha256(study_path.read_bytes()).hexdigest(),
                    independent_test_conditions_used_for_training=False,
                    planned_training_steps=study['training']['steps'],
                    planned_checkpoint_selection=study['training']['checkpoint_selection'])
(out/'training_manifest.json').write_text(json.dumps(manifest,indent=2));started=time.monotonic()
try:
    import numpy as np,torch
    from PIL import Image
    sys.path.insert(0,str(root.parent/'실습 3편 사전학습 모델을 내 로봇과 작업에 맞추기/src'))
    from pi05_robustness.policies.pi05_policy import PI05Inference
    random.seed(100);np.random.seed(100);torch.manual_seed(100);torch.set_num_threads(4)
    inference=PI05Inference(a.checkpoint,n_action_steps=10,compile_model=False);policy=inference.policy
    expert=policy.model.paligemma_with_expert
    expert.train_expert_only=True;expert.freeze_vision_encoder=True;expert._set_requires_grad()
    policy.config.train_expert_only=True;policy.config.freeze_vision_encoder=True
    policy.config.gradient_checkpointing=True;policy.model.gradient_checkpointing_enable()
    parameters=[parameter for parameter in policy.parameters() if parameter.requires_grad]
    # Keep trainable weights/Adam moments in FP32; compute in BF16 under autocast.
    # This avoids sub-ULP BF16 parameter updates being rounded away.
    for parameter in parameters:parameter.data=parameter.data.float()
    optimizer=torch.optim.AdamW(parameters,lr=a.lr,betas=(.9,.95),eps=1e-8,weight_decay=.01,foreach=False)
    manifest.update(trainable_parameters=sum(x.numel() for x in parameters),
        total_parameters=sum(x.numel() for x in policy.parameters()),device=torch.cuda.get_device_name(),
        torch_version=torch.__version__,parameter_precision='FP32 trainable / frozen base precision',
        compute_precision='BF16 autocast')
    (out/'training_manifest.json').write_text(json.dumps(manifest,indent=2))
    def make_batch(indices):
        rows=[episodes[ep][step] for ep,step in indices]
        images={k:np.stack([np.asarray(Image.open(data/r['images'][k]).convert('RGB'))[::-1].copy()
                            for r in rows]) for k in ['image','image2']}
        state={'eef':{'pos':np.asarray([r['eef_pos'] for r in rows],np.float32),
                      'quat':np.asarray([r['eef_quat_xyzw'] for r in rows],np.float32)},
               'gripper':{'qpos':np.asarray([r['gripper_qpos'] for r in rows],np.float32)}}
        batch=inference.preprocess_observation({'pixels':images,'robot_state':state})
        batch['task']=[r['instruction'] for r in rows];batch=inference.env_preprocessor(batch)
        future=[]
        for ep,step in indices:
            actions=[r['action'] for r in episodes[ep][step:step+50]]
            actions += [[0,0,0,0,0,0,-1]]*(50-len(actions));future.append(actions)
        batch['action']=torch.tensor(future,dtype=torch.float32)
        return inference.preprocessor(batch)
    train_index=[(ep,i) for ep in training_ids for i in range(len(episodes[ep]))]
    validation_index=[(ep,i) for ep in validation_ids for i in range(0,len(episodes[ep]),40)]
    rng=random.Random(100);log=(out/'metrics.jsonl').open('w',buffering=1)
    def validate(step):
        policy.eval();losses=[]
        with torch.random.fork_rng(devices=[0]):
            torch.manual_seed(200)
            with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
                for index in range(0,len(validation_index),a.batch_size):
                    batch=make_batch(validation_index[index:index+a.batch_size])
                    loss,_=policy(batch);losses.append(float(loss))
        row={'step':step,'split':'held_out_demonstration_episodes','loss':float(np.mean(losses)),
             'wall_s':time.monotonic()-started};log.write(json.dumps(row)+'\n');print(row,flush=True)
        policy.train();return row
    validate(0)
    for step in range(1,a.steps+1):
        if a.max_minutes is not None and time.monotonic()-started>=a.max_minutes*60:
            raise TimeoutError("Training time budget reached; no completed-checkpoint claim")
        batch=make_batch(rng.choices(train_index,k=a.batch_size));optimizer.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.bfloat16):loss,details=policy(batch)
        if not torch.isfinite(loss):raise RuntimeError('Non-finite training loss')
        loss.backward();norm=torch.nn.utils.clip_grad_norm_(parameters,1.0)
        if not torch.isfinite(norm):raise RuntimeError('Non-finite gradient')
        optimizer.step()
        manifest['completed_optimizer_steps']=step
        row={'step':step,'split':'train','loss':float(loss.detach()),'gradient_norm':float(norm),
             'wall_s':time.monotonic()-started,'cuda_peak_bytes':torch.cuda.max_memory_allocated()}
        log.write(json.dumps(row)+'\n')
        if step%10==0:print(row,flush=True)
        if a.validate_every and step%a.validate_every==0 and step<a.steps:validate(step)
    validation=validate(a.steps)
    checkpoint=out/'checkpoint';policy.save_pretrained(checkpoint)
    inference.preprocessor.save_pretrained(checkpoint);inference.postprocessor.save_pretrained(checkpoint)
    torch.save({'step':a.steps,'optimizer':optimizer.state_dict(),'torch_rng':torch.get_rng_state(),
                'cuda_rng':torch.cuda.get_rng_state(),'sampler_state':rng.getstate()},out/'optimizer.pt')
    manifest.update(completed_optimizer_steps=a.steps,
        checkpoint_selection=f'final fixed {a.steps} updates; no selection based on robot test outcomes',
        eligible_for_planned_before_after_evaluation=bool(study and a.steps==study['training']['steps']))
    (out/'training_manifest.json').write_text(json.dumps(manifest,indent=2))
    (out/'summary.json').write_text(json.dumps({'status':'training_completed','optimizer_steps':a.steps,
        'wall_s':time.monotonic()-started,'checkpoint':str(checkpoint),'validation':validation,
        'robot_evaluation_completed':False,'factory_production_completed':False},indent=2))
except Exception as exc:
    (out/'training_manifest.json').write_text(json.dumps(manifest,indent=2))
    (out/'summary.json').write_text(json.dumps(dict(status='interrupted' if isinstance(exc,TimeoutError) else 'failed',error=str(exc),wall_s=time.monotonic()-started,robot_evaluation_completed=False),indent=2))
    (out/'exception.txt').write_text(traceback.format_exc());raise
