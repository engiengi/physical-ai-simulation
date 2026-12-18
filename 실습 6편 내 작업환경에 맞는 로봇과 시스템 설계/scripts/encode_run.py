"""Encode actual recorded frames; annotate control provenance without inventing frames."""
import argparse,json,subprocess,hashlib,sys
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('run');p.add_argument('--label')
p.add_argument('--annotated-only',action='store_true',help='Encode labelled frames once; preserve original PNG evidence')
a=p.parse_args()
folder=Path(a.run).resolve();videos=[]
metadata=next((json.loads((folder/name).read_text()) for name in ['summary.json','review.json'] if (folder/name).exists()),{})
fps=metadata.get('video_fps',10)
subtitle=folder/'control_modes.srt'
annotation=subtitle.read_bytes() if subtitle.exists() and '-->' in subtitle.read_text() else (a.label or '').encode()
reuse_contract=None
if a.annotated_only and (folder/'trials.json').exists():
    trials=json.loads((folder/'trials.json').read_text())
    expected=max(r['end_frame_exclusive'] for r in trials)
    reuse_contract={'summary_sha256':hashlib.sha256((folder/'summary.json').read_bytes()).hexdigest(),
        'trials_sha256':hashlib.sha256((folder/'trials.json').read_bytes()).hexdigest(),
        'annotation_sha256':hashlib.sha256(annotation).hexdigest(),'expected_frames':expected,
        'first_frame_sha256':hashlib.sha256((folder/'frames/000000.png').read_bytes()).hexdigest(),
        'last_frame_sha256':hashlib.sha256((folder/'frames'/f'{expected-1:06d}.png').read_bytes()).hexdigest()}
    if (folder/'video_manifest.json').exists():
        existing=json.loads((folder/'video_manifest.json').read_text())
        if all(entry.get('reuse_contract')==reuse_contract
               and entry['encoder_script_sha256']==hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
               and (folder/entry['file']).is_file()
               and entry['sha256']==hashlib.sha256((folder/entry['file']).read_bytes()).hexdigest()
               for entry in existing) and existing:
            print('Reused completed video; same recording summary, annotation, endpoint frames, encoder and video hashes')
            sys.exit(0)
        raise RuntimeError('Existing encoded result differs; preserve it and choose a separate output/version')
for frames,name in [('frames','factory.mp4'),('patrol_frames','patrol.mp4')]:
    if not (folder/frames/'000000.png').exists():continue
    filters=[]
    if a.annotated_only and frames=='frames':
        name='factory_annotated.mp4'
        if subtitle.exists() and '-->' in subtitle.read_text():
            filters=['-vf','subtitles=control_modes.srt']
        elif a.label:
            (folder/'video_label.txt').write_text(a.label)
            filters=['-vf','drawtext=textfile=video_label.txt:fontcolor=white:fontsize=16:box=1:boxcolor=black@0.7:x=15:y=15']
        else:raise RuntimeError('Annotated-only requires a label or subtitles')
    target=folder/name
    subprocess.run(['ffmpeg','-hide_banner','-loglevel','error','-y','-framerate',str(fps),
        '-i',str(folder/frames/'%06d.png'),*filters,'-c:v','libx264','-threads','2','-pix_fmt','yuv420p','-crf','22','-movflags','+faststart',str(target)],cwd=folder,check=True)
    videos.append(target)
if not a.annotated_only and subtitle.exists() and '-->' in subtitle.read_text() and (folder/'factory.mp4').exists():
    target=folder/'factory_annotated.mp4'
    subprocess.run(['ffmpeg','-hide_banner','-loglevel','error','-y','-i','factory.mp4',
        '-vf','subtitles=control_modes.srt','-c:v','libx264','-threads','2','-pix_fmt','yuv420p','-crf','22',target.name],cwd=folder,check=True)
    videos.append(target)
elif not a.annotated_only and a.label and (folder/'factory.mp4').exists():
    (folder/'video_label.txt').write_text(a.label)
    target=folder/'factory_annotated.mp4'
    subprocess.run(['ffmpeg','-hide_banner','-loglevel','error','-y','-i','factory.mp4','-vf',
        'drawtext=textfile=video_label.txt:fontcolor=white:fontsize=16:box=1:boxcolor=black@0.7:x=15:y=15',
        '-c:v','libx264','-threads','2','-pix_fmt','yuv420p','-crf','22',target.name],cwd=folder,check=True)
    videos.append(target)
manifest=[]
for target in videos:
    probe=subprocess.run(['ffprobe','-v','error','-show_entries','format=duration:stream=width,height,nb_frames',
        '-of','json',str(target)],capture_output=True,text=True,check=True)
    manifest.append({'file':target.name,'sha256':hashlib.sha256(target.read_bytes()).hexdigest(),
                     'encoder_script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                     'reuse_contract':reuse_contract,
                     'probe':json.loads(probe.stdout),'source':f'actual simulation RGB frames, {fps} fps; not wall-time playback'})
(folder/'video_manifest.json').write_text(json.dumps(manifest,indent=2))
print(json.dumps(manifest,indent=2))
