"""Export traceable comparison media after paired evaluation is complete."""
import argparse, collections, json, shutil, subprocess
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from pi05_robustness.plus_manifest import file_sha256


def load(path):return json.loads(path.read_text())
def save(path,value):path.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n')


def choose_example(videos):
    candidates=[v for v in videos if v['condition']!='original' and v['label']=='example']
    if not candidates:raise ValueError('No Plus comparison video')
    return min(candidates,key=lambda v:(not(not v['before'] and v['after']),v['condition'],v['case_id']))


def video_info(path):
    return load_json_command(['ffprobe','-v','error','-count_frames','-select_streams','v:0',
        '-show_entries','stream=width,height,nb_read_frames,avg_frame_rate,codec_name',
        '-show_entries','format=duration','-of','json',str(path)])


def load_json_command(command):return json.loads(subprocess.check_output(command,text=True))


def validate_video_probe(probe,steps):
    from fractions import Fraction
    stream=probe['streams'][0]
    if int(stream['nb_read_frames'])!=steps+1:raise ValueError('Video/action frame count mismatch')
    if Fraction(stream['avg_frame_rate'])!=20:raise ValueError('Unexpected simulation playback FPS')
    if abs(float(probe['format']['duration'])-(steps+1)/20)>.051:raise ValueError('Video duration mismatch')


def audit_evaluation_media(out):
    records=[]
    for name in ['before','after']:
        evaluation=load(out/f'evaluation/{name}/summary.json')
        for row in evaluation['results']:
            root=out/'evaluation'/name/row['case']['case_id']
            for relative in ['input_video/observations.mp4','result_video/rollout.mp4']:
                path=root/relative;probe=video_info(path)
                validate_video_probe(probe,row['steps'])
                subprocess.run(['ffmpeg','-v','error','-xerror','-threads','1','-i',str(path),'-f','null','-'],check=True)
                records.append(dict(path=str(path.relative_to(out)),sha256=file_sha256(path),steps=row['steps'],probe=probe))
    save(out/'report/evaluation_media_audit.json',dict(videos=len(records),full_decode_passed=True,records=records))
    return records


def audit_paired_inputs(out):
    evaluations=[load(out/f'evaluation/{name}/summary.json') for name in ['before','after']]
    maps=[{r['case']['case_id']:r for r in evaluation['results']} for evaluation in evaluations]
    if maps[0].keys()!=maps[1].keys():raise ValueError('Before/after case mismatch')
    records=[]
    for cid,before in maps[0].items():
        after=maps[1][cid]
        for key in ['case','initial_sha256','physical_initial_sha256','n_action_steps']:
            if before[key]!=after[key]:raise ValueError(f'Before/after input differs: {cid}/{key}')
        images={}
        for camera in ['main','wrist']:
            relative=f'{cid}/input_images/initial_{camera}.png'
            hashes=[file_sha256(out/'evaluation'/name/relative) for name in ['before','after']]
            if hashes[0]!=hashes[1]:raise ValueError(f'Before/after initial camera differs: {cid}/{camera}')
            images[camera]=hashes[0]
        records.append(dict(case_id=cid,initial_sha256=before['initial_sha256'],initial_camera_sha256=images))
    save(out/'report/paired_input_audit.json',dict(pairs=len(records),identical_initial_inputs=True,records=records))
    return records


def main_camera_comparison(source,target,row,image_size):
    probe=video_info(source);stream=probe['streams'][0]
    if stream['width']!=4*image_size:raise ValueError('Unexpected four-camera comparison layout')
    header=stream['height']-image_size
    if header<0:raise ValueError('Missing camera image region')
    chains=['[0:v]split=2[left][right]']
    for tag,x,key in [('left',0,'before'),('right',2*image_size,'after')]:
        end=(row[key+'_steps']+1)/20
        chains.append(f'[{tag}]crop={image_size}:{image_size}:{x}:{header},scale=512:512,pad=512:570:0:58:black,'
            f"drawtext=text='{key.upper()} finetuning':x=12:y=5:fontsize=22:fontcolor=white,"
            f"drawtext=text='episode ended - held frame':x=12:y=31:fontsize=18:fontcolor=yellow:enable='gte(t,{end})'[{tag}out]")
    chains.append('[leftout][rightout]hstack=inputs=2[v]')
    subprocess.run(['ffmpeg','-y','-loglevel','error','-threads','1','-i',str(source),
        '-filter_complex',';'.join(chains),'-map','[v]','-c:v','libx264','-threads','2','-crf','18',
        '-pix_fmt','yuv420p','-an','-movflags','+faststart',str(target)],check=True)


def export(out):
    import numpy as np
    from PIL import Image,ImageDraw,ImageFont
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    p=load(out/'protocol.json');dataset=load(out/'dataset/manifest.json')
    summary=load(out/'report/summary.json');selection=load(out/'training/selection.json')
    expected=len(p['cases'])*len(p['splits']['test'])
    for name in ['before','after']:
        evaluation=load(out/f'evaluation/{name}/summary.json')
        if evaluation['completed']!=expected or evaluation['planned']!=expected:raise ValueError('Incomplete paired evaluation')
    audit_paired_inputs(out)
    audit_evaluation_media(out)
    replay=load(out/'dataset/replay_audit.json')
    if not dataset['train_test_physical_states_disjoint'] or not dataset['train_validation_physical_states_disjoint']:
        raise ValueError('Dataset split verification failed')
    if not replay['replay_episodes'] or any(r['max_error']>1e-5 for r in replay['replay_episodes']):
        raise ValueError('Teacher replay verification failed')
    chosen=choose_example(load(out/'report/video_manifest.json')['videos'])
    condition=chosen['condition']
    episode=next(r for r in dataset['episodes'] if r['split']=='train' and r['condition']==condition)
    index=episode['id'].split('_')[-1]
    media=out/'report/lecture_media'
    if media.exists():raise RuntimeError('Preserve prior export; inspect before rerunning')
    media.mkdir()
    sources={
        '01_before':out/'evaluation/before'/chosen['case_id']/'result_video/rollout.mp4',
        '02_success_demonstration':out/'demonstrations'/episode['id']/'result_video/rollout.mp4',
        '03_same_state_comparison':out/chosen['path'],
    }
    manifest=[]
    for role,source in sources.items():
        target=media/(role+'.mp4')
        if role=='03_same_state_comparison':
            main_camera_comparison(source,target,chosen,p['config']['image_size'])
        else:
            subprocess.run(['ffmpeg','-y','-loglevel','error','-threads','1','-i',str(source),
                '-c:v','libx264','-threads','2','-crf','18','-pix_fmt','yuv420p','-an','-movflags','+faststart',str(target)],check=True)
        before=video_info(source);after=video_info(target)
        assert before['streams'][0]['nb_read_frames']==after['streams'][0]['nb_read_frames']
        manifest.append(dict(role=role,path=str(target.relative_to(out)),source=str(source.relative_to(out)),
            source_sha256=file_sha256(source),sha256=file_sha256(target),probe=after,
            edit='main camera from each paired run; scaled equally; held-frame indicator restored' if role=='03_same_state_comparison' else 'H264 transcode; full input layout retained'))
        subprocess.run(['ffmpeg','-y','-loglevel','error','-ss','0.2','-i',str(target),'-frames:v','1',str(media/(role+'.png'))],check=True)
    font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',16)
    rows=[];sample=None
    for c in p['cases']:
        cid=f'train_{c}_{index}'
        with np.load(out/'demonstrations'/cid/'trajectory.npz') as data:
            step=min(40,len(data['actions'])-1)
            images=[Image.fromarray(np.ascontiguousarray(data[k][step][::-1,::-1])) for k in ['image','image2']]
            panel=Image.new('RGB',(544,300),'#15243b');draw=ImageDraw.Draw(panel)
            draw.text((12,7),f'{c} | main camera / wrist camera | step {step}',font=font,fill='white')
            panel.paste(images[0],(8,36));panel.paste(images[1],(280,36));rows.append(panel)
            if c==condition:
                sample=dict(episode=cid,step=step,simulation_time_seconds=step/20,
                    state=data['states'][step].tolist(),action=data['actions'][step].tolist(),
                    instruction=p['cases'][c]['instruction'],normalized_for_training=False)
    board=Image.new('RGB',(544,300*len(rows)))
    for i,row in enumerate(rows):board.paste(row,(0,300*i))
    board.save(media/'demonstration_observations.png');save(media/'demonstration_sample.json',sample)
    metrics=[json.loads(line) for line in (out/'training/metrics.jsonl').read_text().splitlines()]
    train=[r for r in metrics if r['split']=='train'];valid=[r for r in metrics if r['split']=='validation']
    fig,ax=plt.subplots(figsize=(9,4.5))
    ax.plot([r['step'] for r in train],[r['loss'] for r in train],alpha=.2,label='Training loss (raw)')
    if len(train)>=25:
        ax.plot([r['step'] for r in train][24:],np.convolve([r['loss'] for r in train],np.ones(25)/25,'valid'),label='Training loss (25-step mean)')
    ax.plot([r['step'] for r in valid],[r['loss'] for r in valid],'o-',label='Held-out demonstration loss')
    ax.axvline(selection['selected_step'],linestyle='--',color='green',label='Selected checkpoint')
    ax.set_xlabel('Training step');ax.set_ylabel('Flow-matching loss');ax.legend();fig.tight_layout()
    fig.savefig(media/'training_curve.png',dpi=160);plt.close(fig)
    counts=collections.Counter((r['split'],r['condition']) for r in dataset['episodes'])
    facts=dict(study_id=out.name,object=p['selection']['object'],conditions=p['cases'],
        independent_source_trajectories={s:counts[s,'original'] for s in ['train','validation']},
        view_episode_counts={f'{s}/{c}':n for (s,c),n in counts.items()},
        evaluation_per_model=expected,selection=selection,results=summary,
        dataset_physics_replay_verified=True,selected_comparison=chosen,selected_demonstration=episode['id'],
        videos=manifest)
    save(media/'lecture_manifest.json',facts)
    lines=['# 실험 결과 보기','',f"실행 ID: {out.name}",f"대상: {p['selection']['object']}",'',
        '원본 조건에서는 기존 성능이 유지되는지, Plus 조건에서는 추가 학습 뒤 행동이 달라졌는지 확인합니다.',
        '같은 궤적을 여러 카메라 시점으로 기록했으므로 독립 시연 수와 관측 에피소드 수를 구분합니다.','',
        '| 자료 | 원본 파일 | 재생 길이 | 대응 로그 |','|---|---|---|---|']
    for v in manifest:
        lines.append(f"| {v['role']} | `{v['source']}` | 전체 {float(v['probe']['format']['duration']):.2f}초 | `lecture_manifest.json` 및 같은 실행 `result.json` |")
    lines+=['','학습 전 영상과 수집 시연은 서로 다른 초기 상태입니다. 전후 비교 영상에서는 같은 초기 상태에서 파지·운반·배치 결과를 비교하세요.']
    (media/'결과안내.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps(dict(output=str(media),videos=len(manifest),evaluation_per_model=expected),ensure_ascii=False))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True)
    export(p.parse_args().output.resolve())
