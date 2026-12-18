"""Inspect collected HDF5 without allocating a model or starting simulation."""
from __future__ import annotations

from pathlib import Path as _RunPath
import sys as _run_sys
_run_sys.path.insert(0, str(next(p for p in _RunPath(__file__).resolve().parents if (p / "course_runs.py").is_file())))
from course_runs import new_output, latest_output

import argparse, base64, hashlib, html, io, json
from pathlib import Path


def inspect(dataset, output, episode=None, step=40):
    dataset=latest_output(dataset)
    import h5py
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont
    dataset=Path(dataset);output=Path(output)
    with h5py.File(dataset,'r') as data:
        names=sorted(data.keys())
        if not names:raise ValueError('No episodes')
        splits={};rows=[]
        for name in names:
            g=data[name];n=len(g['actions']);split=str(g.attrs['split'])
            if split not in ('train','validation'):raise ValueError('Unexpected dataset split')
            shapes={'image':(n,256,256,3),'image2':(n,256,256,3),'actions':(n,7),
                    'eef_pos':(n,3),'eef_quat':(n,4),'gripper_qpos':(n,2)}
            for key,shape in shapes.items():
                if g[key].shape!=shape:raise ValueError(f'{name}/{key}: shape mismatch')
                if key not in ('image','image2') and not np.isfinite(g[key][:]).all():
                    raise ValueError(f'{name}/{key}: nonfinite values')
            if n==0:raise ValueError('Empty episode')
            sig=hashlib.sha256(np.asarray(g['initial_state']).tobytes()).hexdigest()
            if sig in splits and splits[sig]!=split:raise ValueError('Source trajectory split leakage')
            splits[sig]=split;rows.append({'episode':name,'split':split,'frames':n})
        episode=episode or next((n for n in names if n.startswith('train_A_')),names[0])
        g=data[episode]
        if not 0<=step<len(g['actions']):raise ValueError('Step is outside episode')
        fps=float(data.attrs['fps'])
        if not np.isfinite(fps) or fps<=0:raise ValueError('Invalid FPS')
        sample={'episode':episode,'split':str(g.attrs['split']),'step':step,'time_seconds':step/fps,
                'instruction':str(g.attrs['task']),'eef_pos':g['eef_pos'][step].tolist(),
                'eef_quat_xyzw':g['eef_quat'][step].tolist(),'gripper_qpos':g['gripper_qpos'][step].tolist(),
                'action':g['actions'][step].tolist(),'future_action_count':min(50,len(g['actions'])-step)}
        images=[]
        for key in ('image','image2'):
            # Match the project's policy/display convention; HDF5 stores raw simulator RGB.
            image=Image.fromarray(np.ascontiguousarray(g[key][step][::-1,::-1]))
            buffer=io.BytesIO();image.save(buffer,format='PNG');images.append(buffer.getvalue())
    output=new_output(output)
    for key,image in zip(('main','wrist'),images):(output/(key+'.png')).write_bytes(image)
    # The same inspection is available as a static, shareable result image.
    board=Image.new('RGB',(1280,380),'#f6f7f9');draw=ImageDraw.Draw(board)
    regular='/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'
    try:
        font=ImageFont.truetype(regular,18);title=ImageFont.truetype(regular,22)
    except OSError:
        font=title=ImageFont.load_default()
    draw.text((20,14),f"{episode} | frame {step} | {sample['time_seconds']:.2f} s | {sample['split']}",font=title,fill='#172b4d')
    for x,label,raw in zip((20,300),('Main RGB','Wrist RGB'),images):
        draw.text((x,55),label,font=font,fill='#172b4d');board.paste(Image.open(io.BytesIO(raw)),(x,85))
    fmt=lambda values:'['+', '.join(f'{v:.3f}' for v in values)+']'
    lines=['EEF position: '+fmt(sample['eef_pos']), 'EEF quaternion (xyzw):',fmt(sample['eef_quat_xyzw']),
           'Gripper joints: '+fmt(sample['gripper_qpos']), 'Action (translation / rotation / gripper):',
           fmt(sample['action'][:3])+' / '+fmt(sample['action'][3:6])+' / '+f"{sample['action'][6]:.3f}",
           f"Future actions available: {sample['future_action_count']}"]
    draw.multiline_text((590,86),'\n'.join(lines),font=font,fill='#172b4d',spacing=14)
    board.save(output/'inspection.png')
    summary={'status':'passed','output':str(output),'dataset':dataset.name,'episodes':len(rows),
             'split_counts':{s:sum(r['split']==s for r in rows) for s in ('train','validation')},
             'physical_sources':len(splits),'sample':sample,'records':rows}
    (output/'inspection.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
    cards=''.join('<section><h2>'+label+'</h2><img src="data:image/png;base64,'+base64.b64encode(raw).decode()+'"></section>'
                  for label,raw in zip(('메인 카메라','손목 카메라'),images))
    details=json.dumps(sample,ensure_ascii=False,indent=2)
    body=f'''<!doctype html><html lang="ko"><meta charset="utf-8"><title>수집 시연 확인</title>
<style>body{{font-family:Arial,sans-serif;background:#f6f7f9;color:#172b4d;max-width:1100px;margin:28px auto}}h1{{font-size:28px}}.views{{display:flex;gap:22px}}section{{background:white;border-radius:10px;padding:18px;flex:1}}img{{width:300px;height:300px;object-fit:contain}}pre{{white-space:pre-wrap;font-size:16px;background:white;padding:20px;border-radius:10px}}h2{{font-size:20px}}</style>
<h1>수집 시연의 관측과 행동</h1><p>{html.escape(episode)} · {sample['split']} · {step} 프레임 · {sample['time_seconds']:.2f}초</p>
<div class="views">{cards}</div><p>행동 실행 직전의 관측과 해당 시점의 명령 · 학습 {summary['split_counts']['train']} / 검증 {summary['split_counts']['validation']} 에피소드</p>
<pre>{html.escape(details)}</pre></html>'''
    (output/'index.html').write_text(body)
    print(json.dumps({k:v for k,v in summary.items() if k!='records'},ensure_ascii=False,indent=2))
    return summary


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--dataset',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--episode');p.add_argument('--step',type=int,default=40)
    a=p.parse_args();inspect(a.dataset,a.output,a.episode,a.step)
