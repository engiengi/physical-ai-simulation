"""Reproducible failure-directed adaptation; all computation runs on the GPU host."""
from __future__ import annotations

import argparse
import collections
import csv
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import contextlib
import io

ROOT = Path(__file__).resolve().parents[1]
LIBERO_ROOT = ROOT / 'external/LIBERO-plus/libero/libero'
sys.path.insert(0, str(ROOT / 'src'))
SOURCE = ROOT / 'outputs/libero_plus_object_spark_20261015'
DEFAULT_OUTPUT = ROOT / 'outputs/failure_adaptation_orange_20261020'
HF_ROOT = Path(os.environ.get('HF_HOME', str(Path.home()/'.cache/huggingface')))
HUB_CACHE = Path(os.environ.get('HF_HUB_CACHE', str(HF_ROOT/'hub')))
DEFAULT_CHECKPOINT = HUB_CACHE/'models--lerobot--pi05_libero_finetuned_v044/snapshots/7152f13e34c6c115d808aea0e5d08aca74eac14b'
REFERENCE = ROOT/'configs/failure_adaptation_reference.json'


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')


def prepare(out):
    from pi05_robustness.plus_manifest import digest
    if (SOURCE/'results.csv').is_file():
        rows = list(csv.DictReader((SOURCE / 'results.csv').open()))
        grouped = collections.defaultdict(list)
        for row in rows:
            if row['category'] != 'Original':
                grouped[row['object'], row['category']].append(row)
        rank = []
        for (obj, category), group in grouped.items():
            rank.append(dict(object=obj, category=category, successes=sum(r['success']=='True' for r in group),
                             total=len(group), by_n={str(n): [sum(r['success']=='True' for r in group if int(r['n_action_steps'])==n),
                                                            sum(int(r['n_action_steps'])==n for r in group)] for n in [5,10,20,50]}))
        rank.sort(key=lambda r:(r['successes']/r['total'], r['object'], r['category']))
        chosen = rank[0]
        source = json.loads((SOURCE / 'manifest.json').read_text())
        variants = [c for c in source['cases'] if c['object']==chosen['object'] and c['category']==chosen['category']]
        original = next(c for c in source['cases'] if c['object']==chosen['object'] and c['category']=='Original')
        source_sha=hashlib.sha256((SOURCE/'results.csv').read_bytes()).hexdigest()
    else:
        reference=json.loads(REFERENCE.read_text())
        chosen=reference['selection'];rank=reference['ranking']
        source={'config':reference['config']}
        variants=reference['variants'];original=reference['original']
        source_sha=reference['source_results_sha256']
    assert (chosen['object'],chosen['category']) == ('orange_juice','Robot Initial States')
    protocol = dict(study_id=out.name, selection=chosen, ranking=rank,
        selection_note='Lowest observed object/category success across four action lengths. Eight runs are two cases x four settings, not eight independent initial states.',
        source_results_sha256=source_sha,
        config=source['config'], variants=variants, original=original,
        evaluation_n_action_steps=10, evaluation_episode_length=280,
        splits={'development':[0,1], 'train':list(range(2,32)), 'validation':list(range(32,36)), 'test':list(range(36,50))},
        dataset_source='New successful simulator rollouts; teacher method is logged per episode. No human demonstrations claimed.',
        comparison='Same base checkpoint lineage, processors, action length, task, initial state and seed before/after. No reset to easier robot pose during evaluation.',
        checkpoint_selection='Held-out demonstration loss; never choose checkpoints by test success.',
        training={'steps':1000, 'batch_size':4, 'lr':2.5e-5, 'seed':20261020},
        teacher={'kind':'canonical-pose recovery controller followed by frozen pretrained policy', 'uses_simulator_state':True,
                 'purpose':'offline demonstration collection only; never inserted into learned-policy evaluation'})
    protocol['protocol_sha256'] = digest(protocol)
    target=out/'protocol.json'
    if target.exists():
        if json.loads(target.read_text())!=protocol:raise RuntimeError('Existing protocol differs; use new study output')
    else:save(target,protocol)
    print(json.dumps(chosen,indent=2),flush=True)


def runtime():
    import torch
    import numpy as np
    from pi05_robustness.plus_evaluation import prepare_runtime
    torch.set_num_threads(2)
    prepare_runtime(LIBERO_ROOT)
    return torch,np


def make_case(protocol, variant, index, split):
    case=dict(protocol['original'] if variant=='original' else protocol['variants'][int(variant)])
    case.update(init_state_index=index, seed=20262000+index,
                case_id=f'{split}_{variant}_{index:03d}')
    return case


def inspect(out):
    runtime()
    from pi05_robustness.plus_evaluation import reset_case, save_images
    p=json.loads((out/'protocol.json').read_text())
    summaries=[]
    for variant in ['original','0','1']:
        case=make_case(p,variant,0,'development')
        env,obs,initial=reset_case(case,p['config'],LIBERO_ROOT)
        try:
            robot=env._control_env().env.robots[0]
            save_images(out/'development'/variant,obs,'initial')
            summaries.append({'variant':variant,'eef_pos':obs['robot_state']['eef']['pos'].tolist(),
                'eef_quat':obs['robot_state']['eef']['quat'].tolist(),
                'controller':robot.controller.config if hasattr(robot.controller,'config') else str(type(robot.controller)),
                'action_scale':[robot.controller.output_min.tolist(),robot.controller.output_max.tolist()],
                'initial_state_count':len(env.env._init_states),'layout':env.last_layout})
        finally:env.env.close()
    save(out/'development/inspection.json',summaries)
    print(json.dumps(summaries,indent=2),flush=True)


def rollout(out, p, model, variant, index, split, teacher=False):
    import numpy as np
    from scipy.spatial.transform import Rotation
    from pi05_robustness.plus_evaluation import reset_case, displayed_views, save_images
    from pi05_robustness.video import VideoWriter, tiled_views
    from pi05_robustness.observation import policy_state
    case=make_case(p,variant,index,split)
    directory=out/case['case_id']
    if (directory/'result.json').exists():return json.loads((directory/'result.json').read_text())
    if (directory/'started.json').exists():raise RuntimeError(f'Incomplete run preserved at {directory}; inspect before retry')
    save(directory/'started.json',dict(case=case,teacher=teacher))
    with contextlib.redirect_stdout(io.StringIO()):env,obs,initial=reset_case(case,p['config'],LIBERO_ROOT)
    save(directory/'initial.json',initial)
    save_images(directory/'input_images',obs,'initial')
    model.reset()
    actions=[];states=[];pos=[];quat=[];grip=[];images=[];wrists=[];phases=[];sim_states=[]
    success=False;began=time.monotonic()
    reference=p.get('teacher_reference') if teacher else None
    reference_pos=np.array(reference['eef_pos']) if teacher else None
    reference_rot=Rotation.from_quat(reference['eef_quat']) if teacher else None
    recovery_done=not teacher
    try:
        with VideoWriter(directory/'input_video/observations.mp4',20) as raw, VideoWriter(directory/'result_video/rollout.mp4',20) as video:
            for step in range(p['evaluation_episode_length']):
                robot=obs['robot_state'];eef=robot['eef']
                if not recovery_done:
                    dp=reference_pos-eef['pos']
                    dr=(reference_rot*Rotation.from_quat(eef['quat']).inv()).as_rotvec()
                    recovery_done=step>=60 or (np.linalg.norm(dp)<.007 and np.linalg.norm(dr)<.035)
                    if recovery_done:model.reset()
                if recovery_done:
                    action,_=model.select_action(obs,case['instruction']);phase='frozen_policy'
                else:
                    action=np.r_[np.clip(dp/.05,-.5,.5),np.clip(dr/.5,-.5,.5),-1].astype(np.float32)
                    phase='pose_recovery_controller'
                if not np.isfinite(action).all():raise ValueError('Non-finite action')
                frame=tiled_views(*displayed_views(obs));raw.add(frame)
                video.add(tiled_views(*displayed_views(obs),[f'orange juice | {split} | variant {variant}',f'step={step} phase={phase} success={success}'],status_mode='header'))
                actions.append(action);states.append(policy_state(obs));pos.append(eef['pos'].copy());quat.append(eef['quat'].copy());grip.append(robot['gripper']['qpos'].copy())
                phases.append(phase);sim_states.append(env._control_env().get_sim_state().copy())
                if teacher:images.append(obs['pixels']['image'].copy());wrists.append(obs['pixels']['image2'].copy())
                obs,_,done,_,info=env.step(action);success=bool(info['is_success'])
                if done:break
            raw.add(tiled_views(*displayed_views(obs)))
            video.add(tiled_views(*displayed_views(obs),[f'orange juice | {split} | variant {variant}',f'final success={success}'],status_mode='header'))
        save_images(directory/'result_images',obs,'final')
        values=dict(actions=actions,states=states,eef_pos=pos,eef_quat=quat,gripper_qpos=grip,phases=phases,
                    sim_states=sim_states,initial_state=initial['sim_state'],final_state=env._control_env().get_sim_state())
        if teacher:values.update(image=images,image2=wrists)
        np.savez_compressed(directory/'trajectory.npz',**values)
        result=dict(case=case,success=success,steps=len(actions),teacher=teacher,initial_sha256=initial['initial_sha256'],
                    recovery_steps=phases.count('pose_recovery_controller'),n_action_steps=model.n_action_steps,
                    wall_seconds=time.monotonic()-began,success_rule='official env.check_success after executed action',
                    source='state-based recovery controller + frozen PI05' if teacher else 'PI05 only, no teacher correction',
                    instruction=case['instruction'])
        save(directory/'result.json',result)
        print(json.dumps({k:result[k] for k in ['success','steps','recovery_steps','wall_seconds']}),case['case_id'],flush=True)
        return result
    finally:env.env.close()


def collect(out,checkpoint,pilot=False):
    runtime()
    from pi05_robustness.policies.pi05_policy import PI05Inference
    p=json.loads((out/'protocol.json').read_text())
    p['teacher_reference']=json.loads((out/'development/inspection.json').read_text())[0]
    model=PI05Inference(str(checkpoint),n_action_steps=10,compile_model=False)
    splits=['development'] if pilot else ['train','validation']
    results=[]
    for split in splits:
        for index in p['splits'][split]:
            for variant in ['0','1']:
                results.append(rollout(out/'demonstrations',p,model,variant,index,split,teacher=True))
                save(out/'collection_summary.json',dict(results=results,successful=sum(r['success'] for r in results),attempted=len(results)))


def validate_dataset(out, minimum_train=20, minimum_validation=4):
    import numpy as np
    import h5py
    p=json.loads((out/'protocol.json').read_text())
    records=[];hash_splits=collections.defaultdict(set)
    for path in sorted((out/'demonstrations').glob('*/result.json')):
        result=json.loads(path.read_text());cid=result['case']['case_id'];split=cid.split('_')[0]
        if split not in ['train','validation']:continue
        index=result['case']['init_state_index']
        assert index in p['splits'][split] and index not in p['splits']['test']
        if not result['success']:continue
        with np.load(path.parent/'trajectory.npz') as data:
            n=len(data['actions'])
            assert data['actions'].shape==(n,7) and n==result['steps']
            for key in ['image','image2']:
                assert data[key].shape==(n,256,256,3) and data[key].dtype==np.uint8
            for key,dim in [('eef_pos',3),('eef_quat',4),('gripper_qpos',2)]:
                assert data[key].shape==(n,dim) and np.isfinite(data[key]).all()
            assert np.isfinite(data['actions']).all()
            # Include task and exact initial physical state in overlap detection.
            signature=hashlib.sha256(data['initial_state'].tobytes()).hexdigest()
            hash_splits[signature].add(split)
            records.append(dict(id=cid,split=split,frames=n,result=result,path=str(path.parent/'trajectory.npz')))
    if any(len(splits)>1 for splits in hash_splits.values()):raise ValueError('Physical state overlap between training and validation')
    counts=collections.Counter(r['split'] for r in records)
    if counts['train']<minimum_train or counts['validation']<minimum_validation:
        raise RuntimeError(f'Insufficient successful demonstrations: {dict(counts)}')
    target=out/'dataset/demonstrations.h5';target.parent.mkdir(parents=True,exist_ok=True)
    if target.exists():raise RuntimeError('Dataset already sealed; refusing overwrite')
    with h5py.File(target,'w') as file:
        file.attrs['source']='new simulator teacher rollouts; no human teleoperation'
        file.attrs['protocol_sha256']=p['protocol_sha256']
        file.attrs['fps']=20
        for row in records:
            group=file.create_group(row['id']);group.attrs['split']=row['split'];group.attrs['task']=row['result']['instruction']
            with np.load(row['path']) as data:
                for key in ['image','image2','actions','eef_pos','eef_quat','gripper_qpos','initial_state']:
                    value=data[key]
                    group.create_dataset(key,data=value,compression='lzf',chunks=(1,*value.shape[1:]) if key in ['image','image2'] else True)
    save(out/'dataset/manifest.json',dict(protocol_sha256=p['protocol_sha256'],counts=dict(counts),episodes=records,
         training_test_initial_indices_disjoint=True,train_validation_physical_states_disjoint=True,
         image_convention='raw LiberoEnv pixels, identical official processors as evaluation',
         action_alignment='observation before executing action[t]; 20 Hz; 7D relative OSC action'))
    print('DATASET SEALED',dict(counts),flush=True)


def replay_audit(out):
    torch,np=runtime()
    from pi05_robustness.plus_evaluation import reset_case,displayed_views
    from pi05_robustness.video import VideoWriter,tiled_views
    p=json.loads((out/'protocol.json').read_text())
    dataset=json.loads((out/'dataset/manifest.json').read_text())
    checks=[]
    for variant in ['0','1']:
        row=next(r for r in dataset['episodes'] if r['split']=='train' and r['id'].split('_')[1]==variant)
        result=row['result'];data=np.load(row['path'])
        with contextlib.redirect_stdout(io.StringIO()):env,obs,initial=reset_case(result['case'],p['config'],LIBERO_ROOT)
        try:
            assert initial['initial_sha256']==result['initial_sha256']
            assert np.array_equal(obs['pixels']['image'],data['image'][0])
            errors=[]
            with VideoWriter(out/'dataset/replay_video'/f'variant_{variant}.mp4',20) as video:
                for step,action in enumerate(data['actions']):
                    errors.append(float(np.max(np.abs(env._control_env().get_sim_state()-data['sim_states'][step]))))
                    video.add(tiled_views(*displayed_views(obs)))
                    obs,_,_,_,info=env.step(action)
                video.add(tiled_views(*displayed_views(obs)))
            final_error=float(np.max(np.abs(env._control_env().get_sim_state()-data['final_state'])))
            entry=dict(episode=row['id'],success=bool(info['is_success']),max_state_error=max(errors),final_state_error=final_error)
            checks.append(entry)
            if not entry['success'] or entry['max_state_error']>1e-5:raise ValueError(f'Demonstration replay mismatch: {entry}')
        finally:env.env.close();data.close()
    # Verify physical initial states, not merely seed labels, against the held-out test split.
    signatures=set()
    for row in dataset['episodes']:
        with np.load(row['path']) as data:signatures.add(hashlib.sha256(data['initial_state'].tobytes()).hexdigest())
    test_states=[]
    for variant in ['0','1','original']:
        for index in p['splits']['test']:
            case=make_case(p,variant,index,'test')
            with contextlib.redirect_stdout(io.StringIO()):env,obs,initial=reset_case(case,p['config'],LIBERO_ROOT)
            try:
                signature=hashlib.sha256(np.array(initial['sim_state']).tobytes()).hexdigest()
                if signature in signatures:raise ValueError('Training/test physical initial state overlap')
                test_states.append(dict(case_id=case['case_id'],initial_sha256=initial['initial_sha256']))
            finally:env.env.close()
    save(out/'dataset/replay_audit.json',dict(checks=checks,test_initial_states=test_states,train_test_physical_states_disjoint=True))
    print('REPLAY AND SPLIT AUDIT PASSED',flush=True)


def train(out, checkpoint, smoke=False):
    import random
    import h5py
    torch,np=runtime()
    from pi05_robustness.policies.pi05_policy import PI05Inference
    p=json.loads((out/'protocol.json').read_text())
    dataset=json.loads((out/'dataset/manifest.json').read_text())
    path=out/('training_smoke' if smoke else 'training')
    if path.exists():raise RuntimeError('Training destination exists; preserve prior evidence')
    path.mkdir(parents=True)
    settings=p['training'];seed=settings['seed'];random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    model=PI05Inference(str(checkpoint),n_action_steps=p['evaluation_n_action_steps'],compile_model=False)
    policy=model.policy;expert=policy.model.paligemma_with_expert
    expert.train_expert_only=True;expert.freeze_vision_encoder=True;expert._set_requires_grad()
    policy.config.train_expert_only=True;policy.config.freeze_vision_encoder=True
    policy.config.gradient_checkpointing=True;policy.model.gradient_checkpointing_enable()
    parameters=[v for v in policy.parameters() if v.requires_grad]
    for parameter in parameters:parameter.data=parameter.data.float()
    optimizer=torch.optim.AdamW(parameters,lr=settings['lr'],betas=(.9,.95),eps=1e-8,weight_decay=.01,foreach=False)
    train_rows=[(r['id'],i) for r in dataset['episodes'] if r['split']=='train' for i in range(r['frames'])]
    valid_rows=[(r['id'],i) for r in dataset['episodes'] if r['split']=='validation' for i in range(0,r['frames'],40)]
    batch_size=settings['batch_size'];rng=random.Random(seed);began=time.monotonic()
    save(path/'config.json',dict(**settings,smoke=smoke,base_checkpoint=str(checkpoint),
        trainable_parameters=sum(v.numel() for v in parameters),precision='FP32 trainable weights and optimizer, BF16 compute',
        normalization='base checkpoint processors preserved',padding='terminal zero movement; last observed gripper command',
        action_length=p['evaluation_n_action_steps'],chunk_size=policy.config.chunk_size,
        selected_by='minimum held-out demonstration flow-matching loss',test_accessed=False))
    with h5py.File(out/'dataset/demonstrations.h5','r') as data, (path/'metrics.jsonl').open('w',buffering=1) as log:
        def batch(indices):
            images={key:np.stack([data[ep][key][i] for ep,i in indices]) for key in ['image','image2']}
            state={'eef':{'pos':np.stack([data[e]['eef_pos'][i] for e,i in indices]),
                          'quat':np.stack([data[e]['eef_quat'][i] for e,i in indices])},
                   'gripper':{'qpos':np.stack([data[e]['gripper_qpos'][i] for e,i in indices])}}
            value=model.preprocess_observation(dict(pixels=images,robot_state=state))
            value['task']=[str(data[e].attrs['task']) for e,_ in indices];value=model.env_preprocessor(value)
            future=[]
            for e,i in indices:
                actions=data[e]['actions'][i:i+policy.config.chunk_size]
                if len(actions)<policy.config.chunk_size:
                    pad=np.zeros((policy.config.chunk_size-len(actions),7),np.float32);pad[:,-1]=actions[-1,-1]
                    actions=np.concatenate([actions,pad])
                future.append(actions)
            value['action']=torch.as_tensor(np.stack(future),dtype=torch.float32)
            return model.preprocessor(value)
        def validation(step):
            policy.eval();losses=[]
            with torch.random.fork_rng(devices=[0]):
                torch.manual_seed(seed+1)
                with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
                    for i in range(0,len(valid_rows),batch_size):
                        value,_=policy(batch(valid_rows[i:i+batch_size]));losses.append(float(value))
            row=dict(step=step,split='validation',loss=float(np.mean(losses)),wall_seconds=time.monotonic()-began)
            log.write(json.dumps(row)+'\n');print(row,flush=True);policy.train();return row['loss']
        baseline=validation(0);best=float('inf');selected=None
        total=2 if smoke else settings['steps']
        for step in range(1,total+1):
            optimizer.zero_grad(set_to_none=True)
            value=batch(rng.choices(train_rows,k=batch_size))
            with torch.autocast('cuda',dtype=torch.bfloat16):loss,_=policy(value)
            if not torch.isfinite(loss):raise ValueError('Non-finite training loss')
            loss.backward();norm=torch.nn.utils.clip_grad_norm_(parameters,1.)
            if not torch.isfinite(norm):raise ValueError('Non-finite gradient')
            optimizer.step()
            row=dict(step=step,split='train',loss=float(loss.detach()),gradient_norm=float(norm),
                     wall_seconds=time.monotonic()-began,peak_gpu_gib=torch.cuda.max_memory_allocated()/2**30)
            log.write(json.dumps(row)+'\n')
            if step%10==0 or smoke:print(row,flush=True)
            if step%250==0 or step==total:
                score=validation(step)
                if score<best:
                    best=score;selected=step
                    if not smoke:
                        destination=path/'best_checkpoint';policy.save_pretrained(destination)
                        model.preprocessor.save_pretrained(destination);model.postprocessor.save_pretrained(destination)
                        save(path/'selection.json',dict(selected_step=step,validation_loss=score,baseline_validation_loss=baseline,test_accessed=False))
        save(path/'summary.json',dict(status='complete',smoke=smoke,steps=total,selected_step=selected,
             validation_loss=best,baseline_validation_loss=baseline,wall_seconds=time.monotonic()-began,
             improved_task_success=None))


def evaluate(out, checkpoint, name):
    runtime()
    from pi05_robustness.policies.pi05_policy import PI05Inference
    p=json.loads((out/'protocol.json').read_text())
    model=PI05Inference(str(checkpoint),n_action_steps=p['evaluation_n_action_steps'],compile_model=False)
    results=[]
    for variant in ['0','1','original']:
        for index in p['splits']['test']:
            results.append(rollout(out/'evaluation'/name,p,model,variant,index,'test',teacher=False))
            save(out/'evaluation'/name/'summary.json',dict(checkpoint=str(checkpoint),results=results,
                 completed=len(results),planned=len(p['splits']['test'])*3,successes=sum(r['success'] for r in results)))


def report(out):
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import subprocess
    p=json.loads((out/'protocol.json').read_text())
    before=json.loads((out/'evaluation/before/summary.json').read_text())
    after=json.loads((out/'evaluation/after/summary.json').read_text())
    assert before['completed']==before['planned']==after['completed']==after['planned']
    b={r['case']['case_id']:r for r in before['results']};a={r['case']['case_id']:r for r in after['results']}
    assert b.keys()==a.keys()
    rows=[]
    for cid in b:
        assert b[cid]['initial_sha256']==a[cid]['initial_sha256']
        assert b[cid]['n_action_steps']==a[cid]['n_action_steps']==p['evaluation_n_action_steps']
        rows.append(dict(case_id=cid,condition='original' if '_original_' in cid else 'robot_initial_state',
                         before_success=b[cid]['success'],after_success=a[cid]['success'],
                         before_steps=b[cid]['steps'],after_steps=a[cid]['steps'],initial_sha256=b[cid]['initial_sha256']))
    report_dir=out/'report';report_dir.mkdir(exist_ok=True)
    with (report_dir/'paired_results.csv').open('w') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    summary={}
    for condition in ['robot_initial_state','original']:
        group=[r for r in rows if r['condition']==condition]
        summary[condition]=dict(total=len(group),before=sum(r['before_success'] for r in group),after=sum(r['after_success'] for r in group),
            improved=sum(not r['before_success'] and r['after_success'] for r in group),
            regressed=sum(r['before_success'] and not r['after_success'] for r in group))
    save(report_dir/'summary.json',summary)
    fig,ax=plt.subplots(figsize=(8,4.5));x=np.arange(2)
    for offset,label,key in [(-.18,'Before','before'),(.18,'After','after')]:
        values=[summary[c][key]/summary[c]['total']*100 for c in summary]
        bars=ax.bar(x+offset,values,.36,label=label)
        ax.bar_label(bars,[f"{summary[c][key]}/{summary[c]['total']}" for c in summary],padding=4)
    ax.set_xticks(x,['Changed robot start','Original robot start']);ax.set_ylim(0,112);ax.set_ylabel('Task success (%)')
    ax.set_title('Orange juice pick-and-place | paired held-out states | n=10');ax.legend();fig.tight_layout()
    fig.savefig(report_dir/'success_comparison.png',dpi=170);plt.close(fig)
    selected=[]
    for label,predicate in [('improved',lambda r:not r['before_success'] and r['after_success']),
                            ('remaining_failure',lambda r:not r['after_success']),
                            ('regression',lambda r:r['before_success'] and not r['after_success'])]:
        candidate=next((r for r in rows if r['condition']=='robot_initial_state' and predicate(r)),None)
        if candidate:selected.append((label,candidate))
    if not selected:selected=[('paired_example',rows[0])]
    for label,row in selected:
        cid=row['case_id'];destination=report_dir/'comparison_video'/f'{label}_{cid}.mp4';destination.parent.mkdir(exist_ok=True)
        left=out/'evaluation/before'/cid/'result_video/rollout.mp4';right=out/'evaluation/after'/cid/'result_video/rollout.mp4'
        duration=(max(row['before_steps'],row['after_steps'])+1)/20
        graph=(f"[0:v]tpad=stop_mode=clone:stop_duration={duration},trim=duration={duration},"
               "drawtext=text='BEFORE finetuning':x=12:y=4:fontsize=20:fontcolor=white:box=1:boxcolor=black[left];"
               f"[1:v]tpad=stop_mode=clone:stop_duration={duration},trim=duration={duration},"
               "drawtext=text='AFTER finetuning':x=12:y=4:fontsize=20:fontcolor=white:box=1:boxcolor=black[right];"
               "[left][right]hstack=inputs=2[v]")
        subprocess.run(['ffmpeg','-y','-loglevel','error','-i',str(left),'-i',str(right),'-filter_complex',graph,
                        '-map','[v]','-c:v','libx264','-crf','20','-pix_fmt','yuv420p',str(destination)],check=True)
    save(report_dir/'video_manifest.json',dict(selected=[dict(label=label,**row) for label,row in selected],
         playback='20 FPS actual simulator time; shorter episode holds its final frame; no slow motion',
         raw_video='evaluation/{before,after}/{case_id}/input_video/observations.mp4'))
    print(json.dumps(summary,indent=2),flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('command',choices=['prepare','inspect','pilot','collect','validate','replay-audit','train-smoke','train','evaluate','report'])
    p.add_argument('--output',type=Path,default=DEFAULT_OUTPUT)
    p.add_argument('--checkpoint',type=Path,default=DEFAULT_CHECKPOINT)
    p.add_argument('--name',default='before')
    a=p.parse_args()
    if a.command in ['pilot','collect']:collect(a.output,a.checkpoint,pilot=a.command=='pilot')
    elif a.command=='validate':validate_dataset(a.output)
    elif a.command=='replay-audit':replay_audit(a.output)
    elif a.command in ['train-smoke','train']:train(a.output,a.checkpoint,smoke=a.command=='train-smoke')
    elif a.command=='evaluate':evaluate(a.output,a.checkpoint,a.name)
    elif a.command=='report':report(a.output)
    else:{'prepare':prepare,'inspect':inspect}[a.command](a.output)


if __name__=='__main__':main()
