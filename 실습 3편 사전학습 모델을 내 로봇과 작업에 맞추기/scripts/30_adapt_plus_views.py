"""Offline multiview demonstrations, PI05 adaptation, and untouched paired tests.

Teacher runs on the original camera. Changed-view demonstrations are verified
physics replays of that trajectory, not independent human demonstrations.
Evaluation always runs the policy on actual variant observations, without help.
"""
from __future__ import annotations
import argparse, collections, contextlib, copy, csv, hashlib, importlib.util, io, json, os
from pathlib import Path
import shutil, subprocess, sys, time, traceback

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from pi05_robustness.plus_manifest import digest, file_sha256, write_once
LIBERO_ROOT=ROOT/'external/LIBERO-plus/libero/libero'
LEGACY=ROOT/'scripts/24_failure_adaptation.py'


def save(path,value):
    from pi05_robustness.plus_evaluation import save_json
    save_json(path,value)


def prepare(out, screening, student_plan=None):
    selection=json.loads((screening/'selection.json').read_text())
    chosen=selection['selected']
    if not chosen:raise ValueError('No confirmed Plus candidate')
    if not 1 <= len(chosen['variants']) <= 3 or any(v['successes']>7 or v['total']!=10 for v in chosen['variants']):
        raise ValueError('One to three confirmed weak Plus conditions required')
    variants={name:copy.deepcopy(v['case']) for name,v in zip(['A','B','C'],chosen['variants'])}
    cases={'original':selection['original'],**variants}
    config=copy.deepcopy(selection['config']);config.update(n_action_steps=[10],compile_model=False)
    protocol=dict(study_id=out.name,selection=chosen,screening_directory=str(screening),config=config,cases=cases,
                  splits=dict(selection=list(range(10)),train=list(range(10,30)),validation=list(range(30,35)),test=list(range(35,50))),
                  evaluation_n_action_steps=10,evaluation_episode_length=280,
                  training=dict(steps=1000,batch_size=4,lr=2.5e-5,seed=20261021),
                  checkpoint_selection='Held-out demonstration loss across original and selected Plus conditions; no test success used',
                  teacher='Frozen base policy on nominal cameras; identical action/state trajectory replayed under official Plus camera changes',
                  retention='Original observations included with each trajectory; paired original test is mandatory',
                  success_rule='Official In predicate; no extra release/stability requirement',
                  implementation_sha256=file_sha256(Path(__file__)),legacy_training_sha256=file_sha256(LEGACY))
    if student_plan is not None:
        from student_plan import apply_plan
        protocol=apply_plan(protocol,json.loads(student_plan.read_text()))
    protocol['protocol_sha256']=digest(protocol)
    write_once(out/'protocol.json',protocol)
    return protocol


def case_for(p,condition,index,split):
    case=dict(p['cases'][condition])
    # Stable seed, independent of condition or model.
    oid=p['config']['objects'].index(case['object'])
    case.update(init_state_index=index,seed=20264000+100*oid+index,
                case_id=f'{split}_{condition}_{index:03d}')
    return case


def setup():
    import torch
    from pi05_robustness.plus_evaluation import prepare_runtime
    torch.set_num_threads(2);prepare_runtime(LIBERO_ROOT)


def record(out,p,case,model=None,source=None,capture=False):
    import os
    live=os.environ.get("PHYSICAL_AI_LIVE", "0")=="1"
    import numpy as np
    from pi05_robustness.plus_evaluation import reset_case,displayed_views,save_images
    from pi05_robustness.observation import policy_state
    from pi05_robustness.video import VideoWriter,tiled_views
    if os.environ.get("PHYSICAL_AI_RECORD_VIDEO","0")!="1":
        class VideoWriter:
            def __init__(self,*args,**kwargs):pass
            def __enter__(self):return self
            def __exit__(self,*args):pass
            def add(self,frame):pass
    dest=out/case['case_id'];result_path=dest/'result.json'
    if result_path.exists():raise RuntimeError(f'Refusing overwrite: {dest}')
    write_once(dest/'started.json',dict(case=case,replayed=source is not None))
    with contextlib.redirect_stdout(io.StringIO()):env,obs,initial=reset_case(case,p['config'],LIBERO_ROOT,viewer=live)
    save(dest/'initial.json',initial);save_images(dest/'input_images',obs,'initial')
    actions=[];states=[];pos=[];quat=[];grip=[];sim_states=[];images=[];wrists=[]
    success=False;max_error=0.;began=time.monotonic()
    if model is not None:model.reset()
    try:
        if source is not None:
            if not np.allclose(initial['sim_state'],source['initial_state'],atol=1e-10,rtol=0):
                raise ValueError('Camera variant changed physical initial state')
            limit=len(source['actions'])
        else:limit=p['evaluation_episode_length']
        with VideoWriter(dest/'input_video/observations.mp4',20) as raw, VideoWriter(dest/'result_video/rollout.mp4',20) as video:
            paused=True
            for step in range(limit):
                if live:
                    import cv2
                    while True:
                        frame=tiled_views(*displayed_views(obs),["Space: start | Esc: stop"])
                        cv2.imshow("Data collection preview",cv2.cvtColor(frame,cv2.COLOR_RGB2BGR))
                        viewer_key=env.render_viewer()
                        window_key=cv2.waitKey(20)
                        key=(viewer_key if viewer_key>=0 else window_key)&255
                        if key==27:raise KeyboardInterrupt("Student stopped collection preview")
                        if key==32:paused=False
                        if not paused:break
                robot=obs['robot_state'];eef=robot['eef']
                physical=env._control_env().get_sim_state().copy()
                if source is not None:
                    max_error=max(max_error,float(np.max(np.abs(physical-source['sim_states'][step]))))
                    if max_error>1e-5:raise ValueError('Camera replay physical trajectory diverged')
                    action=source['actions'][step]
                else:action,_=model.select_action(obs,case['instruction'])
                if not np.isfinite(action).all():raise ValueError('Nonfinite action')
                raw.add(tiled_views(*displayed_views(obs)))
                video.add(tiled_views(*displayed_views(obs),[f"{case['object']} | {case['case_id']}",
                          f"step={step} | {'verified teacher replay' if source is not None else 'policy'}"],status_mode='header'))
                actions.append(action);states.append(policy_state(obs));pos.append(eef['pos'].copy());quat.append(eef['quat'].copy());grip.append(robot['gripper']['qpos'].copy());sim_states.append(physical)
                if capture:images.append(obs['pixels']['image'].copy());wrists.append(obs['pixels']['image2'].copy())
                obs,_,done,_,info=env.step(action);success=bool(info['is_success'])
                if done:break
            raw.add(tiled_views(*displayed_views(obs)))
            video.add(tiled_views(*displayed_views(obs),[f"{case['object']} | {case['case_id']}",f'final success={success}'],status_mode='header'))
        final_state=env._control_env().get_sim_state().copy()
        if source is not None:
            max_error=max(max_error,float(np.max(np.abs(final_state-source['final_state']))))
            if max_error>1e-5 or not success or len(actions)!=limit:raise ValueError('Replay did not reproduce successful source')
        save_images(dest/'result_images',obs,'final')
        data=dict(actions=actions,states=states,eef_pos=pos,eef_quat=quat,gripper_qpos=grip,sim_states=sim_states,initial_state=initial['sim_state'],final_state=final_state)
        if capture:data.update(image=images,image2=wrists)
        np.savez_compressed(dest/'trajectory.npz',**data)
        result=dict(case=case,success=success,steps=len(actions),initial_sha256=initial['initial_sha256'],
                    physical_initial_sha256=hashlib.sha256(np.asarray(initial['sim_state']).tobytes()).hexdigest(),
                    n_action_steps=p['evaluation_n_action_steps'],capture=capture,replayed=source is not None,
                    replay_max_state_error=max_error if source is not None else None,
                    source='successful nominal policy trajectory re-rendered/replayed in official Plus view' if source is not None else 'PI05 policy on actual camera observations',
                    wall_seconds=time.monotonic()-began)
        save(result_path,result);print(case['case_id'],success,len(actions),flush=True)
        return result
    finally:env.env.close()


def completed_record(root, case, *, capture):
    """Reuse a finished episode; preserve partial episodes before a retry."""
    dest=root/case['case_id'];path=dest/'result.json'
    if path.exists():
        result=json.loads(path.read_text())
        if result['case']!=case or result['capture']!=capture:
            raise ValueError('Existing episode belongs to a different configuration')
        if not (dest/'trajectory.npz').is_file():raise ValueError('Missing recorded trajectory')
        return result
    if dest.exists():
        archived=root/'_interrupted';archived.mkdir(exist_ok=True)
        shutil.move(str(dest),str(archived/(dest.name+'_'+str(time.time_ns()))))
    return None


def collect(out,checkpoint,pilot=False):
    import numpy as np
    from pi05_robustness.policies.pi05_policy import PI05Inference
    p=json.loads((out/'protocol.json').read_text());model=PI05Inference(str(checkpoint),n_action_steps=10,compile_model=False)
    results=[]
    for split in (['train'] if pilot else ['train','validation']):
        for index in (p['splits'][split][:1] if pilot else p['splits'][split]):
            case=case_for(p,'original',index,split)
            original=completed_record(out/'demonstrations',case,capture=True)
            if original is None:original=record(out/'demonstrations',p,case,model=model,capture=True)
            results.append(original)
            if original['success']:
                with np.load(out/'demonstrations'/case['case_id']/'trajectory.npz') as data:
                    for condition in p['cases']:
                        if condition == 'original':continue
                        changed=case_for(p,condition,index,split)
                        result=completed_record(out/'demonstrations',changed,capture=True)
                        if result is None:result=record(out/'demonstrations',p,changed,source=data,capture=True)
                        results.append(result)
            save(out/'collection_summary.json',dict(results=results,attempted=len(results),successful=sum(r['success'] for r in results)))


def seal_and_audit(out):
    live=os.environ.get("PHYSICAL_AI_LIVE", "0")=="1"
    import h5py,numpy as np
    from pi05_robustness.plus_evaluation import reset_case
    p=json.loads((out/'protocol.json').read_text());records=[];signatures=collections.defaultdict(set);counts=collections.Counter()
    for path in sorted((out/'demonstrations').glob('*/result.json')):
        r=json.loads(path.read_text());cid=r['case']['case_id'];split,condition,_=cid.split('_')
        if not r['success']:continue
        with np.load(path.parent/'trajectory.npz') as data:
            n=r['steps'];assert data['actions'].shape==(n,7)
            for k in ['image','image2']:assert data[k].shape==(n,256,256,3) and data[k].dtype==np.uint8
            assert np.isfinite(data['actions']).all()
            signatures[hashlib.sha256(data['initial_state'].tobytes()).hexdigest()].add(split)
        counts[split,condition]+=1
        records.append(dict(id=cid,split=split,condition=condition,frames=n,path=str(path.parent/'trajectory.npz'),result=r))
    if any(len(v)>1 for v in signatures.values()):raise ValueError('Train/validation physical overlap')
    for condition in p['cases']:
        if counts['train',condition]<15 or counts['validation',condition]<4:
            raise ValueError(f'Insufficient verified data for {condition}: {counts}')
    audit=[]
    for condition in p['cases']:
        for index in p['splits']['test']:
            case=case_for(p,condition,index,'test')
            with contextlib.redirect_stdout(io.StringIO()):env,obs,initial=reset_case(case,p['config'],LIBERO_ROOT,viewer=live)
            try:
                sig=hashlib.sha256(np.asarray(initial['sim_state']).tobytes()).hexdigest()
                if sig in signatures:raise ValueError('Training/test physical overlap')
                audit.append(dict(case_id=case['case_id'],physical_sha256=sig,initial_sha256=initial['initial_sha256']))
            finally:env.env.close()
    dest=out/'dataset/demonstrations.h5';dest.parent.mkdir(exist_ok=True)
    if dest.exists():raise RuntimeError('Sealed dataset exists')
    with h5py.File(dest,'w') as file:
        file.attrs['protocol_sha256']=p['protocol_sha256'];file.attrs['fps']=20
        file.attrs['source']='Nominal frozen-policy successes + verified official camera replays; same underlying trajectories across views'
        for row in records:
            group=file.create_group(row['id']);group.attrs['split']=row['split'];group.attrs['task']=row['result']['case']['instruction'];group.attrs['condition']=row['condition']
            with np.load(row['path']) as data:
                for key in ['image','image2','actions','eef_pos','eef_quat','gripper_qpos','initial_state']:
                    value=data[key];group.create_dataset(key,data=value,compression='lzf',chunks=(1,*value.shape[1:]) if key in ['image','image2'] else True)
    save(out/'dataset/manifest.json',dict(episodes=records,counts={f'{s}/{c}':n for (s,c),n in counts.items()},
         source_trajectories=sum(r['condition']=='original' for r in records),view_episodes=len(records),
         independent_trajectories_note=f"{len(p['cases'])} views of each source trajectory; these are not independent demonstrations",
         train_test_physical_states_disjoint=True,train_validation_physical_states_disjoint=True))
    save(out/'dataset/replay_audit.json',dict(replay_episodes=[dict(id=r['id'],max_error=r['result']['replay_max_state_error']) for r in records if r['condition']!='original'],test_initial_states=audit))


def training(out,checkpoint,smoke=False):
    p=json.loads((out/'protocol.json').read_text())
    if file_sha256(LEGACY)!=p['legacy_training_sha256']:raise RuntimeError('Training implementation changed')
    spec=importlib.util.spec_from_file_location('verified_training',LEGACY);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    module.train(out,checkpoint,smoke)


def evaluate(out,checkpoint,name):
    from pi05_robustness.policies.pi05_policy import PI05Inference
    p=json.loads((out/'protocol.json').read_text());model=PI05Inference(str(checkpoint),n_action_steps=10,compile_model=False)
    results=[]
    for condition in p['cases']:
        for index in p['splits']['test']:
            case=case_for(p,condition,index,'test')
            result=completed_record(out/'evaluation'/name,case,capture=False)
            if result is None:result=record(out/'evaluation'/name,p,case,model=model)
            results.append(result)
            save(out/'evaluation'/name/'summary.json',dict(checkpoint=str(checkpoint),completed=len(results),planned=len(p['cases'])*len(p['splits']['test']),results=results))


def report(out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    p=json.loads((out/'protocol.json').read_text());maps=[]
    for name in ['before','after']:
        v=json.loads((out/f'evaluation/{name}/summary.json').read_text())
        assert v['completed']==v['planned']==len(p['cases'])*len(p['splits']['test'])
        maps.append({r['case']['case_id']:r for r in v['results']})
    before,after=maps;assert before.keys()==after.keys();rows=[];groups=[]
    for cid,b in before.items():
        a=after[cid];assert a['initial_sha256']==b['initial_sha256']
        rows.append(dict(case_id=cid,condition=cid.split('_')[1],before=b['success'],after=a['success'],before_steps=b['steps'],after_steps=a['steps'],initial_sha256=b['initial_sha256']))
    dest=out/'report';dest.mkdir(exist_ok=True)
    with (dest/'paired_results.csv').open('w') as file:
        w=csv.DictWriter(file,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    for c in p['cases']:
        r=[r for r in rows if r['condition']==c]
        groups.append(dict(condition=c,total=len(r),before=sum(x['before'] for x in r),after=sum(x['after'] for x in r),
                           improved=sum(not x['before'] and x['after'] for x in r),regressed=sum(x['before'] and not x['after'] for x in r)))
    save(dest/'summary.json',dict(groups=groups,all_plus_improved=all(g['after']>g['before'] for g in groups[1:]),original_retained=groups[0]['after']>=groups[0]['before']))
    fig,ax=plt.subplots(figsize=(9,5));x=np.arange(len(groups))
    for dx,name in [(-.18,'before'),(.18,'after')]:
        bars=ax.bar(x+dx,[g[name]/g['total']*100 for g in groups],.36,label=name)
        ax.bar_label(bars,[f"{g[name]}/{g['total']}" for g in groups],padding=3)
    ax.set_xticks(x,['Original' if c=='original' else f'Plus {c}' for c in p['cases']]);ax.set_ylim(0,115);ax.set_ylabel('Task success (%)');ax.legend()
    ax.set_title(f"{p['selection']['object']} | held-out paired tests | n={len(p['splits']['test'])} per condition")
    fig.tight_layout();fig.savefig(dest/'success_comparison.png',dpi=160);plt.close(fig)
    videos=[]
    for c in p['cases']:
        subset=[r for r in rows if r['condition']==c]
        r=next((r for r in subset if not r['before'] and r['after']),subset[0])
        for label,row in [('example',r),*([('regression',next(r for r in subset if r['before'] and not r['after']))] if any(r['before'] and not r['after'] for r in subset) else [])]:
            cid=row['case_id'];target=dest/'comparison_video'/f'{c}_{label}_{cid}.mp4';target.parent.mkdir(exist_ok=True)
            if not all((out/'evaluation'/name/cid/'result_video/rollout.mp4').is_file() for name in ['before','after']):continue
            duration=(max(row['before_steps'],row['after_steps'])+1)/20
            filters=[]
            for i,name in enumerate(['before','after']):
                end=(row[name+'_steps']+1)/20
                filters.append(f"[{i}:v]tpad=stop_mode=clone:stop_duration={duration},trim=duration={duration},drawtext=text='{name.upper()}':x=10:y=3:fontsize=18:fontcolor=white:box=1:boxcolor=black,drawtext=text='episode ended - held frame':x=10:y=27:fontsize=16:fontcolor=yellow:box=1:boxcolor=black:enable='gte(t,{end})'[v{i}]")
            graph=';'.join(filters)+ ';[v0][v1]hstack=inputs=2[v]'
            subprocess.run(['ffmpeg','-y','-loglevel','error','-i',str(out/'evaluation/before'/cid/'result_video/rollout.mp4'),'-i',str(out/'evaluation/after'/cid/'result_video/rollout.mp4'),'-filter_complex',graph,'-map','[v]','-c:v','libx264','-crf','20','-pix_fmt','yuv420p','-movflags','+faststart',str(target)],check=True)
            videos.append(dict(**row,label=label,path=str(target.relative_to(out)),duration=duration))
    save(dest/'video_manifest.json',dict(videos=videos,playback='Actual 20 Hz simulation time; held final frames explicitly marked'))
    lines=['# LIBERO-plus 시점 변화 추가 학습','',f"대상: {p['selection']['object']}",'',
           '기본 정책의 성공 시연을 공식 Plus 시점에서 물리 상태가 일치하도록 재생해 데이터로 사용했다. 원본 관측과 선정된 변화 관측을 함께 학습했다. 최종 평가는 보조 제어 없이 실제 카메라 관측으로 실행했다.','',
           '| 조건 | 학습 전 | 학습 후 | 개선된 쌍 | 회귀한 쌍 |','|---|---:|---:|---:|---:|']
    lines += [f"| {g['condition']} | {g['before']}/{g['total']} | {g['after']}/{g['total']} | {g['improved']} | {g['regressed']} |" for g in groups]
    lines += ['', '선정 상태 0–9, 학습 10–29, 검증 30–34, 평가 35–49. 성공 판정은 공식 In 조건이며 그리퍼 해제·안정 유지 조건을 추가하지 않았다.', '',
              '검증 손실로 체크포인트를 선택했다. 최종 시험 결과를 보고 체크포인트를 바꾸지 않았다.']
    (dest/'실험결과.md').write_text('\n'.join(lines)+'\n')


def main():
    ap=argparse.ArgumentParser();ap.add_argument('phase',choices=['prepare','pilot','collect','seal','train-smoke','train','before','after','report'])
    ap.add_argument('--output',type=Path,required=True);ap.add_argument('--screening',type=Path)
    ap.add_argument('--checkpoint',type=Path);ap.add_argument('--student-plan',type=Path);a=ap.parse_args();out=a.output.resolve()
    if a.phase=='prepare':prepare(out,a.screening.resolve(),a.student_plan);return
    setup()
    if a.phase in ['pilot','collect']:collect(out,a.checkpoint,pilot=a.phase=='pilot')
    elif a.phase=='seal':seal_and_audit(out)
    elif a.phase in ['train','train-smoke']:training(out,a.checkpoint,a.phase=='train-smoke')
    elif a.phase in ['before','after']:evaluate(out,a.checkpoint,a.phase)
    elif a.phase=='report':report(out)


if __name__=='__main__':main()
