"""Export only physically successful G1 episodes, split by source trajectory.

Sparse observation anchors are honest: original logs have one RGB/state per
50-action inference chunk. Replay collection provides new RGB at 10 Hz.
No failed actions or unexecuted chunk tails are labelled as demonstrations.
"""
import argparse, hashlib, json, shutil, sys
from pathlib import Path
import numpy as np

p=argparse.ArgumentParser();p.add_argument('--output',required=True)
p.add_argument('--replay-runs',nargs='*',default=[])
p.add_argument('--collection-runs',nargs='*',default=[])
p.add_argument('--collection-only',action='store_true',help='Use only explicitly supplied runs; no historical source folders')
p.add_argument('--base-data',help='Merge an existing training dataset while preserving its source splits')
p.add_argument('--action-bounds',help='Reject labels outside the unchanged deployed normalization contract')
p.add_argument('--min-upright-cosine',type=float,help='Quality gate for newly collected episodes only')
p.add_argument('--max-image-age',type=float,help='Maximum RGB/state age in newly collected labels, seconds')
p.add_argument('--anchor-stride',type=int,default=25,help='Command steps per saved observation anchor; raw collection supplies images every 5 steps')
a=p.parse_args();root=Path(__file__).resolve().parents[1];out=root/a.output
sys.path.insert(0,str(root))
from factory.demo_quality import upright_admitted,image_time_admitted
if a.min_upright_cosine is not None and not -1<=a.min_upright_cosine<=1:p.error('Invalid upright gate')
if a.max_image_age is not None and not 0<a.max_image_age<=1:p.error('Invalid timestamp gate')
if a.anchor_stride<5 or a.anchor_stride%5:p.error('Anchor stride must be a positive multiple of 5')
if out.exists():raise RuntimeError('Choose a new dataset output')
out.mkdir(parents=True)
groups={'sensor_production_07':'train','sensor_production_06':'train','sensor_production_05':'train',
        'sensor_production_01':'train','sensor_production_03':'validation'}
if a.collection_only:groups={}
records=[];episodes=[];seen=set()
contract=json.loads((root/a.action_bounds).read_text()) if a.action_bounds else None
if contract:
    lower=np.array([-np.inf if v is None else v for v in contract['minimum']])
    upper=np.array([np.inf if v is None else v for v in contract['maximum']])
def add_episode(name,group,variant,samples,provenance):
    if not samples:raise RuntimeError('No valid observation/action anchors: '+name)
    if contract:
        for sample in samples:
            values=np.asarray(sample['actions'])
            if values.ndim!=2 or values.shape[1]!=50 or not np.isfinite(values).all():raise RuntimeError('Invalid action labels '+name)
            if np.any(values<lower-1e-6) or np.any(values>upper+1e-6):raise RuntimeError('Unrepresentable action labels '+name)
    digest=hashlib.sha256(json.dumps([(s['state'],s['actions']) for s in samples],sort_keys=True).encode()).hexdigest()
    # Replayed alternate geometry can legitimately share actions but new RGB.
    key=(digest,variant)
    if key in seen:raise RuntimeError('Duplicate trajectory data: '+name)
    seen.add(key)
    for index,sample in enumerate(samples):
        image=Path(sample.pop('image'));target=out/'images'/name/f'{index:05d}.png';target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(image,target);sample['image']=str(target.relative_to(out));sample['image_sha256']=hashlib.sha256(target.read_bytes()).hexdigest()
        sample.update(episode=name,split=groups[group],variant=variant,source_trajectory_group=group)
        records.append(sample)
    episodes.append(dict(episode=name,split=groups[group],variant=variant,anchors=len(samples),trajectory_sha256=digest,**provenance))
for group in groups:
    run=root/'outputs/development'/group
    success=next((r for r in json.loads((run/'supply_trials.json').read_text()) if r.get('job_id')=='job_01' and r['success']),None)
    if success is None:continue
    job=None;selected=False;pending=None;samples=[]
    for line in (run/'events.jsonl').open():
        e=json.loads(line);kind=e['event']
        if kind=='production_job_started':job=e.get('job_id')
        if kind=='supply_trial_initialized':selected=job=='job_01' and e['attempt']==success['attempt']
        if selected and kind=='groot_observation':
            if pending and pending['actions']:samples.append(pending)
            image=Path(e['image']);image=root/image.relative_to('/factory') if image.is_absolute() else root/image
            pending={'image':str(image),'state':e['joint_positions'],'actions':[],'step':e['step'],'image_capture_time_s':e.get('image_capture_time_s'),
                     'capture_timestamp_available':e.get('image_capture_time_s') is not None}
        if selected and kind=='groot_action' and pending is not None:pending['actions'].append(e['action'])
        if selected and kind=='supply_trial_end':
            if pending and pending['actions']:samples.append(pending)
            break
    if not samples:raise RuntimeError('Missing source anchors '+group)
    add_episode(group,group,'normal',samples,{'source_run':str(run.relative_to(root)),'label_source':'existing successful GR00T + sensor/contact release gate'})
excluded=[]
if a.base_data:
    base=root/a.base_data;previous=json.loads((base/'manifest.json').read_text())
    for group,split in previous['split_by_source_trajectory'].items():
        if group in groups and groups[group]!=split:raise RuntimeError('Source group split leakage')
        groups[group]=split
    for episode in previous['episodes']:
        episodes.append(episode);seen.add((episode['trajectory_sha256'],episode['variant']))
    for row in map(json.loads,(base/'samples.jsonl').read_text().splitlines()):
        source=(base if previous.get('image_root')=='dataset' else root)/row['image']
        if hashlib.sha256(source.read_bytes()).hexdigest()!=row['image_sha256']:raise RuntimeError('Base image changed')
        target=out/'images'/'base'/row['episode']/Path(row['image']).name
        target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(source,target)
        records.append(dict(row,image=str(target.relative_to(out))))
    excluded.extend(previous.get('excluded_failed_trials',[]))
for path in a.replay_runs+a.collection_runs:
    run=root/path
    for result in json.loads((run/'trials.json').read_text()):
        if not result['success']:
            excluded.append({'run':path,'trial':result['trial'],'reason':result['reason']});continue
        if not upright_admitted(result,a.min_upright_cosine):
            excluded.append({'run':path,'trial':result['trial'],'reason':'Final upright quality gate failed',
                             'final_upright_cosine':result.get('final_upright_cosine')});continue
        early_carry=result.get('intervention_type') in ['pre_failure_carry','pre_failure_contact_carry'] and result.get('correction_start') is not None
        early_release=result.get('intervention_type')=='pre_failure_release' and result.get('correction_start') is not None
        if (early_carry or early_release) and not result.get('quality_admitted'):
            excluded.append({'run':path,'trial':result['trial'],'reason':'Early intervention failed its declared pose/release quality gate'});continue
        group=result['recipe'].get('source_group') or Path(result['recipe']['source_run']).name
        if 'split' in result['recipe']:
            split=result['recipe']['split']
            if split not in ['train','validation']:raise RuntimeError('Invalid collection split')
            if group in groups and groups[group]!=split:raise RuntimeError('Source group split leakage')
            groups[group]=split
        if group not in groups:raise RuntimeError('Unassigned trajectory split')
        folder=run/f"trial_{result['trial']:03d}";data=np.load(folder/'trajectory.npz');samples=[]
        label_start=result.get('training_start_step')
        if result.get('failure_correction'):
            handoff=result.get('correction_handoff') or {}
            if label_start is None or not (handoff.get('replay_fidelity_pass') or handoff.get('state_continuity_verified')):
                raise RuntimeError('Failure correction lacks a verified handover: '+str(folder))
        for anchor in json.loads((folder/'anchors.json').read_text()):
            step=anchor['step']
            # Two fresh input anchors per second; full 50 Hz target sequences.
            if step%a.anchor_stride or step>=len(data['actions']):continue
            # Failure-state replay is provenance, not a successful action target.
            # Only the physically verified corrective suffix is supervised.
            if label_start is not None and step<label_start:continue
            if not image_time_admitted(anchor,a.max_image_age):
                raise RuntimeError('New observation violates the timestamp contract: '+str(folder))
            correction=result.get('correction_start')
            phase='release' if (correction is not None and step>=correction) or step>=len(data['actions'])-200 else 'transport'
            corrected_label='offline_constrained_IK_and_bounded_release' if result.get('original_action_bounds_enforced') and (result['mode']=='corrective-teacher' or result.get('failure_correction')) else ('offline_bounded_correction_replay' if result.get('original_action_bounds_enforced') else 'offline_IK_correction')
            if early_carry:
                if result.get('carry_release_start_step') is None:raise RuntimeError('Early carry has no verified release transition')
                phase='transport' if step<result['carry_release_start_step'] else 'release'
                corrected_label='offline_bounded_carry_IK_and_navigation_then_release'
            prefix_label='actual_learned_policy' if result['mode']=='policy-correction' else 'offline_action_replay'
            samples.append({'image':str(folder/anchor['image']),'state':data['states'][step].tolist(),
                'actions':data['actions'][step:step+50].tolist(),'step':step,
                'phase':phase,'control_label':corrected_label if correction is not None and step>=correction else prefix_label,
                'image_capture_time_s':anchor['image_capture_time_s'],'simulation_time_s':anchor['simulation_time_s']})
        run_label=(run.parent.name+'_'+run.name) if run.name=='collection' else run.name
        add_episode(run_label+f"_{result['trial']:03d}",group,result['variant'],samples,
            {'source_run':str(run.relative_to(root)),'source_trajectory_group':group,'collection_mode':result['mode'],
             'correction_start':result.get('correction_start'),'initial_condition':result['recipe'],
             'training_start_step':label_start,'failure_correction':result.get('failure_correction',False),
             'correction_handoff':result.get('correction_handoff'),
             'intervention_type':result.get('intervention_type'),
             'policy_failure_observed_before_intervention':result.get('policy_failure_observed_before_intervention'),
             'carry_release_start_step':result.get('carry_release_start_step'),
             'original_action_bounds_enforced':result.get('original_action_bounds_enforced',False),
             'final_upright_cosine':result.get('final_upright_cosine'),
             'label_source':('actual learned policy success before any teacher handover' if result.get('autonomous_policy_success') else 'offline teacher, measured physical release and floor support; not autonomous policy success')})
if not records:
    (out/'rejected_collection.json').write_text(json.dumps(excluded,indent=2))
    raise RuntimeError('No admitted demonstrations; inspect rejected_collection.json before training')
with (out/'samples.jsonl').open('w') as stream:
    for row in records:stream.write(json.dumps(row)+'\n')
manifest={'episodes':episodes,'total_anchors':len(records),'split_by_source_trajectory':groups,
    'new_collection_quality':{'minimum_upright_cosine':a.min_upright_cosine,'maximum_image_age_s':a.max_image_age,
                              'existing_base_dataset_modified':False},
    'image_root':'dataset',
    'action_rate_hz':50,'max_action_horizon':50,'historical_anchor_rate_hz':1,'replay_anchor_rate_hz':50/a.anchor_stride,
    'new_collection_anchor_stride':a.anchor_stride,
    'split_counts':{s:sum(r['split']==s for r in records) for s in ['train','validation']},
    'failed_episodes_excluded':True,'current_round_held_out_test_rollouts_included':False,
    'former_evaluation_used_as_development':any(e.get('failure_correction') for e in episodes),
    'excluded_failed_trials':excluded,
    'action_range_contract':contract,'action_labels_checked_without_modification':bool(contract),
    'preparation_source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    'purpose':'factory adaptation with source-disjoint validation; not broad humanoid generalization'}
shutil.copy2(__file__,out/'preparation_source.py')
(out/'manifest.json').write_text(json.dumps(manifest,indent=2))
print(json.dumps({'episodes':len(episodes),'total_anchors':len(records),
    'split_counts':manifest['split_counts'],'excluded_failed_trials':len(excluded),
    'manifest':str(out/'manifest.json')},indent=2))
