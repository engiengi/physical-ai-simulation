"""Validate collected files and show a real observation/action row without a GPU."""

from pathlib import Path as _RunPath
import sys as _run_sys
_run_sys.path.insert(0, str(next(p for p in _RunPath(__file__).resolve().parents if (p / "course_runs.py").is_file())))
from course_runs import new_output, latest_output

import argparse
import collections
import hashlib
import json
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT=Path(__file__).resolve().parents[1]


def load(path):return json.loads(path.read_text())


def inspect(data, output, row_index=0):
    data=latest_output(data);output=new_output(output)
    groot=(data/'samples.jsonl').exists()
    filename='samples.jsonl' if groot else 'demonstrations.jsonl'
    rows=[json.loads(line) for line in (data/filename).open()]
    if not rows:raise ValueError('Empty dataset')
    if not 0<=row_index<len(rows):raise ValueError('Row outside dataset')
    groups={};counts=collections.Counter();accepted=set();image_ages=[]
    if groot:
        manifest=load(data/'manifest.json')
        image_root=data if manifest.get('image_root')=='dataset' else ROOT
        episode_info={e['episode']:e for e in manifest['episodes']}
    else:
        summary=load(data/'summary.json')
        accepted={r['episode'] for r in summary['results'] if r['teacher_success']}
        protocol=load(data/'study_protocol.json')
    for row in rows:
        if groot:
            state=np.asarray(row['state']);actions=np.asarray(row['actions'])
            if state.shape!=(43,) or actions.ndim!=2 or actions.shape[1]!=50 or not 1<=len(actions)<=50:
                raise ValueError('Invalid G1 observation/action shape')
            group=(row['episode'] if manifest.get('all_demonstrations_fresh_physical_execution')
                   else row['source_trajectory_group']);split=row['split']
            ep=episode_info[row['episode']]
            if ep.get('training_start_step') is not None and row['step']<ep['training_start_step']:
                raise ValueError('Failure prefix included as successful supervision')
            image=image_root/row['image']
            if hashlib.sha256(image.read_bytes()).hexdigest()!=row['image_sha256']:
                raise ValueError('Image hash mismatch')
            captured=row.get('image_capture_time_s');sampled=row.get('simulation_time_s')
            if captured is not None and sampled is not None:
                age=float(sampled)-float(captured)
                if not np.isfinite(age):raise ValueError('Non-finite observation timestamp')
                image_ages.append(age)
        else:
            state=np.asarray(row['eef_pos']+row['eef_quat_xyzw']+row['gripper_qpos'])
            actions=np.asarray(row['action'])
            if state.shape!=(9,) or actions.shape!=(7,):raise ValueError('Invalid PI05 observation/action shape')
            group=row['episode'];split=protocol['demonstration_conditions'][group]['split']
            for name in ['image','image2']:
                if not (data/row['images'][name]).is_file():raise ValueError('Missing camera image')
        if not np.isfinite(state).all() or not np.isfinite(actions).all():raise ValueError('Non-finite values')
        if split not in ['train','validation']:raise ValueError('Unexpected split')
        if group in groups and groups[group]!=split:raise ValueError('Source split leakage')
        groups[group]=split;counts[split]+=1
    row=rows[row_index]
    if groot:
        images=[image_root/row['image']]
        captured=row.get('image_capture_time_s')
        capture_text=f'{captured:.3f} s' if captured is not None else 'not recorded'
        lines=[f"episode: {row['episode']}",f"split: {row['split']} | step: {row['step']}",
               f"state: {len(row['state'])} values | actions: {len(row['actions'])} x 50",
               f"label: {row.get('control_label','unspecified')}",
               f"capture: {capture_text}",
               'Only physically successful accepted episodes are training targets.']
    else:
        images=[data/row['images'][k] for k in ['image','image2']]
        lines=[f"episode: {row['episode']} | step: {row['step']} | {row['phase']}",
               f"EEF: {np.round(row['eef_pos'],3).tolist()}",
               f"gripper: {np.round(row['gripper_qpos'],3).tolist()}",
               f"action: {np.round(row['action'],3).tolist()}",
               f"teacher success: {row['episode'] in accepted}",
               'Training filters rejected episodes; raw recordings remain available.']
    fontpath='/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'
    font=ImageFont.truetype(fontpath,18) if Path(fontpath).is_file() else ImageFont.load_default()
    canvas=Image.new('RGB',(1280,380),'#f6f7fa');draw=ImageDraw.Draw(canvas)
    for i,path in enumerate(images):
        im=Image.open(path).convert('RGB');im.thumbnail((270,280));canvas.paste(im,(18+i*285,55))
        draw.text((18+i*285,20),'Head RGB' if groot else ['Main RGB','Wrist RGB'][i],font=font,fill='#193055')
    x=320 if groot else 600
    for i,line in enumerate(lines):draw.text((x,25+i*45),line,font=font,fill='#193055')
    canvas.save(output/'inspection.png')
    report={'status':'passed','model':'g1' if groot else 'pi05','rows':len(rows),
            'split_rows':dict(counts),'independent_source_groups':len(groups),
            'row_index':row_index,'row':row,'file_sha256':hashlib.sha256((data/filename).read_bytes()).hexdigest()}
    if groot:
        report['observation_alignment']={
            'timestamp_pairs':len(image_ages),'missing_timestamp_pairs':len(rows)-len(image_ages),
            'median_image_age_s':float(np.median(image_ages)) if image_ages else None,
            'max_image_age_s':max(image_ages) if image_ages else None,
            'outside_25ms':sum(not -.001<=age<=.025 for age in image_ages),
            'scope':'File integrity and observation timing are separate checks. New collection rejects image age above 25 ms; existing recorded datasets keep their original timestamps.'}
    if not groot:report['physically_accepted_episodes']=len(accepted)
    (output/'inspection.json').write_text(json.dumps(report,indent=2))
    print(json.dumps({k:v for k,v in report.items() if k!='row'},indent=2))
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--row',type=int,default=0)
    a=p.parse_args();inspect(a.data,a.output,a.row)
