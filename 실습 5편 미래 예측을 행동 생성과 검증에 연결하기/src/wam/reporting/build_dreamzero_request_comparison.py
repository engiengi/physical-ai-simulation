"""Show a request's predicted prefix, returned actions and real camera rollout.

No interpolated future frames and no fabricated success. The displayed horizon
is limited to the actions actually executed before the next observation.
"""

from pathlib import Path as _RunPath
import sys as _run_sys
_run_sys.path.insert(0, str(next(p for p in _RunPath(__file__).resolve().parents if (p / "course_runs.py").is_file())))
from course_runs import new_output, latest_output

from pathlib import Path
import argparse
import hashlib
import json
import sys
import subprocess
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont

ROOT=next(p for p in Path(__file__).resolve().parents if (p/'pyproject.toml').is_file())
sys.path.insert(0,str(ROOT/'src'))
from wam.models.serve_dreamzero_recorded import prediction_span
from wam.reporting.collect_dreamzero_sim_predictions import expected_native_frames


def build(episode, prediction, output, title, outcome):
    record=json.loads((episode/'result.json').read_text())
    if record['status']!='completed' or record.get('synthetic'):
        raise ValueError('Requires a completed real rollout')
    actions=np.load(episode/'actions.npy')
    chunks=json.loads((episode/'chunks.json').read_text())
    all_predictions=[np.load(episode/'input_frames'/chunk['folder']/'predicted_actions.npy') for chunk in chunks]
    graph_lo=float(np.floor(min(p.min() for p in all_predictions)*2)/2-.25)
    graph_hi=float(np.ceil(max(p.max() for p in all_predictions)*2)/2+.25)
    future=cv2.VideoCapture(str(prediction))
    if round(future.get(cv2.CAP_PROP_FRAME_COUNT)) != expected_native_frames(len(chunks)):
        raise ValueError('Native future frame count differs; inspect the source before mapping')
    if abs(future.get(cv2.CAP_PROP_FPS)-5)>1e-5:
        raise ValueError('Expected native 5 FPS prediction')
    actual=cv2.VideoCapture(str(episode/'input_video/observed_right_image.mp4'))
    fps=actual.get(cv2.CAP_PROP_FPS)
    if abs(fps-1/record['control_dt'])>1e-3:
        raise ValueError('Camera FPS differs from actual control timing')
    actual_count=round(actual.get(cv2.CAP_PROP_FRAME_COUNT))
    if actual_count not in (len(actions),len(actions)+1):
        raise ValueError('Actual camera length does not match the executed actions')
    frames=[]
    while True:
        ok,frame=future.read()
        if not ok:break
        frames.append(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB))
    future.release()
    if any(f.shape[:2]!=(352,640) for f in frames):
        raise ValueError('Unknown native three-camera layout')
    output.parent.mkdir(parents=True,exist_ok=True)
    output=new_output(output,directory=False,create=False)
    command=['ffmpeg','-v','error','-nostdin','-f','rawvideo','-pix_fmt','rgb24','-s','1440x520',
             '-r',str(fps),'-i','-','-an','-c:v','libx264','-crf','19','-pix_fmt','yuv420p','-movflags','+faststart',str(output)]
    process=subprocess.Popen(command,stdin=subprocess.PIPE)
    font_path='/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'
    font=ImageFont.truetype(font_path,19)
    heading=ImageFont.truetype(font_path,25)
    small=ImageFont.truetype(font_path,16)
    colors=['#f36d72','#5aaaf7','#5ec28d','#d78dce','#e9bd54','#79ced3','#cd9a66','#ffffff']
    total_latents=0
    starts=[]
    for i,chunk in enumerate(chunks):
        count=3 if i%4==0 else 2
        starts.append(prediction_span(total_latents,count))
        total_latents+=count
    current=-1
    mapping=[]
    try:
        for step in range(actual_count):
            ok,real=actual.read()
            if not ok:raise ValueError(f'Truncated actual camera video at {step}')
            idx=max(i for i,c in enumerate(chunks) if c['start_action_step']<=step)
            chunk=chunks[idx]
            offset=step-chunk['start_action_step']
            if idx!=current:
                folder=episode/'input_frames'/chunk['folder']
                predicted=all_predictions[idx]
                n=min(8,len(actions)-step)
                expected=predicted[:n].copy();expected[:,-1]=(expected[:,-1]>.5)
                if not np.allclose(expected,actions[step:step+n],rtol=0,atol=1e-7):
                    raise ValueError('Displayed predicted actions do not match executed prefix')
                observed=np.asarray(Image.open(folder/'exterior_image_0_left.png').convert('RGB'))
                # Server uses 320x180 inputs; prediction canvas uses 320x176 tiles.
                observed=cv2.resize(observed,(320,180))[2:178]
                mapping.append({'request':idx,'start_action_step':step,**starts[idx]})
                current=idx
            tick=min(8,int(np.floor((offset*record['control_dt']+1e-7)*5)))
            if tick==0:
                pred=observed; pred_label='Current input (before first +0.2s prediction)'
            else:
                frame=frames[starts[idx]['future_frame_start']+tick-1]
                pred=frame[176:352,:320]
                pred_label=f'Generated future: +{tick/5:.1f}s in this request'
            canvas=Image.new('RGB',(1440,520),'#14243b')
            draw=ImageDraw.Draw(canvas)
            draw.text((18,12),title,font=heading,fill='white')
            draw.text((18,49),f'Request {idx:03d} | control step {step:04d} | simulation {step/fps:.2f}s | {outcome}',font=font,fill='#d6e1ed')
            draw.text((18,90),'PREDICTED PREFIX',font=heading,fill='#75c7ff')
            draw.text((505,90),'GENERATED ACTIONS',font=heading,fill='#f4cd74')
            draw.text((970,90),'ACTUAL EXECUTION',font=heading,fill='#88d5b2')
            canvas.paste(Image.fromarray(pred).resize((448,246)),(18,135))
            real=cv2.cvtColor(real,cv2.COLOR_BGR2RGB)
            # Match the model exterior-view crop while preserving aspect ratio.
            real=cv2.resize(real,(320,180))[2:178]
            canvas.paste(Image.fromarray(real).resize((448,246)),(970,135))
            draw.text((18,392),pred_label,font=small,fill='white')
            draw.text((970,392),f'Exterior camera | {step/fps:.2f}s',font=font,fill='white')
            gx,gy,gw,gh=545,145,390,220
            draw.rectangle((gx,gy,gx+gw*7/23,gy+gh),fill='#2e4856')
            lo,hi=graph_lo,graph_hi
            for tick_value in np.linspace(lo,hi,5):
                y=gy+gh-(tick_value-lo)/(hi-lo)*gh
                draw.line((gx,y,gx+gw,y),fill='#425367',width=1)
                draw.text((500,y-8),f'{tick_value:.1f}',font=small,fill='#d6e1ed')
            for j in (0,7,23):
                draw.text((gx+j*gw/23-5,gy+gh+3),str(j+1),font=small,fill='#d6e1ed')
            for col,color in enumerate(colors):
                xy=[(gx+j*gw/23,gy+gh-(float(v)-lo)/(hi-lo)*gh) for j,v in enumerate(predicted[:,col])]
                draw.line(xy,fill=color,width=2)
                draw.text((510+(col%4)*104,415+(col//4)*22),f'q{col+1}' if col<7 else 'gripper',font=small,fill=color)
            draw.line((gx+offset*gw/23,gy,gx+offset*gw/23,gy+gh),fill='white',width=2)
            draw.text((505,385),'24 predicted / first 8 executed',font=font,fill='white')
            draw.text((510,459),'q1-q7: radians | gripper: 0-1 command',font=small,fill='#d6e1ed')
            draw.text((18,492),'Compare only the executed prefix; new observations trigger the next request. No frame interpolation.',font=font,fill='#d6e1ed')
            process.stdin.write(np.asarray(canvas).tobytes())
    finally:
        actual.release()
        process.stdin.close()
        status=process.wait()
    if status:raise RuntimeError(f'Video encoder failed: {status}')
    manifest={'source_episode':str(episode),'session_id':record['session_id'],'prediction':str(prediction),
              'prediction_sha256':hashlib.sha256(prediction.read_bytes()).hexdigest(),
              'control_fps':fps,'frames':actual_count,'executed_actions':len(actions),
              'final_post_action_frame_included':actual_count==len(actions)+1,
              'retimed':False,'interpolated':False,
              'camera':'exterior_image_0_left / external_cam','predicted_horizon_seconds':1.6,
              'action_graph_range_fixed_across_episode':[graph_lo,graph_hi],
              'executed_prefix_seconds':8*record['control_dt'],'all_action_prefixes_verified':True,
              'success_label':outcome,'source_frame_mapping':mapping,
              'note':'Native official accumulated latent export; first input displayed until +0.2s predicted frame. Qualitative comparison, not a pixel-error metric.'}
    output.with_suffix('.json').write_text(json.dumps(manifest,indent=2)+'\n')
    return manifest


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--episode',type=Path,required=True)
    p.add_argument('--prediction',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--title',required=True)
    p.add_argument('--outcome',required=True,help='Verified manual outcome or not yet reviewed')
    a=p.parse_args()
    result=build(a.episode,a.prediction,a.output,a.title,a.outcome)
    print(json.dumps({k:result[k] for k in ['session_id','frames','all_action_prefixes_verified']}))
