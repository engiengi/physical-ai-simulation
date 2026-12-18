"""Package fresh physical expert demonstrations after whole-motion quality review.

No source-demo duplication, synthetic images or old Mimic episodes are accepted.
Held-out reset conditions are reserved for autonomous physical evaluation.
"""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import shutil
import sys

import numpy as np
from PIL import Image

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from g1_course_common import read,save,digest
from factory.output_paths import prepare_output_directory
from factory.g1_diverse_demo_contract import collection_target_met
from g1_course_collection_helpers import verified_prior_episodes


def phase_at(changes,step):
    eligible=[r for r in changes if r['step']<=step]
    return eligible[-1]['phase'] if eligible else 'approach'


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--collections',nargs='+',type=Path,required=True)
    p.add_argument('--review',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--minimum-per-variant',type=int,default=40)
    p.add_argument('--anchor-stride',type=int,default=20)
    a=p.parse_args();out=a.output.resolve();out.relative_to((ROOT/'outputs/student').resolve())
    if out.exists():raise FileExistsError(out)
    if a.minimum_per_variant<40:raise ValueError('This study requires >=40 quality demonstrations per carton type')
    if a.anchor_stride<5 or a.anchor_stride%5:raise ValueError('Anchor stride must match recorded 10 Hz observations')
    review=read(a.review)
    if not review.get('approved_for_training') or not review.get('review_scope'):
        raise ValueError('Explicit motion-quality review required')
    approved=set(review['approved_trajectory_sha256']);seen=set();selected=[]
    recovered=verified_prior_episodes(a.collections,review.get('teacher_source_sha256'))
    if any(r['original_status']!='completed' for r in recovered['sources']) and not review.get('allow_completed_episodes_from_incomplete_collections'):
        raise ValueError('Explicit per-episode recovery approval required for incomplete batches')
    for collection in a.collections:
        collection=collection.resolve();collection.relative_to((ROOT/'outputs/student').resolve())
        protocol=read(collection/'protocol.json')
        if protocol.get('mimic_api_used') is not False:raise ValueError('Fresh teacher collection required')
        state=read(collection/'status.json')
        if state['status'] not in ('completed','failed','interrupted'):raise ValueError('Collection still running')
        for item in state['results']:
            folder=ROOT/item['source_run'];raw=folder/'trial_000'
            report=read(folder/'quality_report.json')
            sha=digest(raw/'trajectory.npz')
            if not report['quality_screen_passed'] or sha not in approved:continue
            if sha in seen:raise ValueError('Duplicated executed trajectory')
            if sha!=report['trajectory_sha256']:raise ValueError('Reviewed trajectory changed')
            if not read(raw/'result.json')['success']:raise ValueError('Task failure cannot enter training')
            seen.add(sha);selected.append((folder,report))
    counts=Counter(r['case']['variant'] for _,r in selected)
    size_counts={v:dict(Counter(str(round(r['case']['carton_size_m'][0]*1000))
                              for _,r in selected if r['case']['variant']==v)) for v in counts}
    if min(counts.get(v,0) for v in ('normal','open_cut_top'))<a.minimum_per_variant:
        raise ValueError('Quality dataset target not met: '+str(counts))
    if not collection_target_met(counts,size_counts):
        raise ValueError('Each carton type requires at least eight demonstrations at each of 198/200/202 mm: '+str(size_counts))
    prepare_output_directory(out);rows=[];episodes=[]
    bounds=read(ROOT/'configs/g1_original_action_bounds.json')
    low=np.array([-np.inf if v is None else v for v in bounds['minimum']])
    high=np.array([np.inf if v is None else v for v in bounds['maximum']])
    for index,(folder,report) in enumerate(selected):
        raw=folder/'trial_000';trajectory=np.load(raw/'trajectory.npz',allow_pickle=False)
        states,actions=trajectory['states'],trajectory['actions']
        if states.shape!=(len(actions),43) or actions.shape[1:]!=(50,):raise ValueError('Observation/action dimensional mismatch')
        if not np.isfinite(states).all() or not np.isfinite(actions).all():raise ValueError('Nonfinite values')
        if (actions<low-1e-6).any() or (actions>high+1e-6).any():raise ValueError('Original action bounds violated')
        phases=read(raw/'review_phases.json');episode=f'{index:03d}_{folder.name}';count=0
        for anchor in read(raw/'anchors.json'):
            step=anchor['step']
            if step%a.anchor_stride or step+50>len(actions):continue
            if abs(anchor['image_capture_time_s']-anchor['simulation_time_s'])>1e-6:
                raise ValueError('Camera/state synchronization mismatch')
            image=raw/anchor['image']
            with Image.open(image) as decoded:
                if decoded.size!=(640,480):raise ValueError('Unexpected camera resolution')
                decoded.verify()
            target=out/'images'/episode/image.name;target.parent.mkdir(parents=True,exist_ok=True)
            try:os.link(image,target)
            except OSError:shutil.copy2(image,target)
            phase=phase_at(phases,step)
            rows.append(dict(episode=episode,variant=report['case']['variant'],split='train',
                data_origin='fresh_feedback_teacher',source_trajectory_group='reviewed_open_closed_reference_style',
                image=str(target.relative_to(out)),image_sha256=digest(target),state=states[step].tolist(),
                actions=actions[step:step+50].tolist(),step=step,subtask=phase,
                phase='release' if phase in ('align_over_receiver','lower_to_receiver','withdraw_hands') else 'transport',
                control_label='fresh_physical_reference_style_IK_and_feedback_teacher',
                image_capture_time_s=anchor['image_capture_time_s'],simulation_time_s=anchor['simulation_time_s']))
            count+=1
        episodes.append(dict(episode=episode,variant=report['case']['variant'],split='train',anchors=count,
            condition=report['case'],source_run=str(folder.relative_to(ROOT)),
            trajectory_sha256=report['trajectory_sha256'],quality=report['metrics']))
        target=out/'trajectories'/(episode+'.npz');target.parent.mkdir(parents=True,exist_ok=True)
        try:os.link(raw/'trajectory.npz',target)
        except OSError:shutil.copy2(raw/'trajectory.npz',target)
        episodes[-1]['trajectory']=str(target.relative_to(out))
    with (out/'samples.jsonl').open('x') as stream:
        for row in rows:stream.write(json.dumps(row,allow_nan=False)+'\n')
    manifest=dict(episodes=episodes,total_anchors=len(rows),counts_by_variant=dict(counts),counts_by_variant_size=size_counts,image_root='dataset',
        action_rate_hz=50,max_action_horizon=50,anchor_stride=a.anchor_stride,
        samples_sha256=digest(out/'samples.jsonl'),all_demonstrations_fresh_physical_execution=True,
        reference_styles=2,independent_expert_families_claimed=False,
        validation='Separate physical reset conditions; no adjacent-frame split',
        teacher_privileged_inputs_excluded_from_model=True,review_sha256=digest(a.review),
        collection_provenance=recovered['sources'])
    save(out/'manifest.json',manifest)
    save(out/'audit.json',dict(status='passed',samples_sha256=manifest['samples_sha256'],
        fresh_teacher_only=True,minimum_per_variant=a.minimum_per_variant,
        exact_executed_actions=True,camera_state_synchronized=True,quality_review=review))
    print(json.dumps(dict(episodes=len(episodes),anchors=len(rows),counts=dict(counts))))


if __name__=='__main__':main()
