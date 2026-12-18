"""Present the synchronized external and physical wrist cameras, with real results."""
import argparse
import hashlib
import json
import subprocess
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps

p = argparse.ArgumentParser()
p.add_argument('run', type=Path)
a = p.parse_args()
run = a.run.resolve()
summary = json.loads((run/'summary.json').read_text())
events = [json.loads(line) for line in (run/'events.jsonl').read_text().splitlines()]
fps = summary['video_fps']
samples = [e for e in events if e['event'] == 'inspection_motion_sample']
assert len(samples) == summary['video_frames']
assert all((run/'wrist_frames'/f'{s["video_frame"]:06d}.png').is_file() for s in samples)
phases = []
decision = None
evaluations = {r['object_id']: r for r in summary.get('results', [])}
inline_reject = summary.get('inline_reject', False)
for e in events:
    if e['event'] == 'inspection_station_initialization':
        decision = None
    if e['event'] == 'inspection_defect_confirmed':
        decision = 'defect'
    if e['event'] == 'inspection_view_aggregation':
        decision = e['decision']
    if e['event'] != 'inspection_motion_sample':
        continue
    phase = e['phase'].replace('inspection_', '').replace('_', ' ')
    if decision and phase == 'decision':
        phase += ': Cosmos = '+decision.upper()
        evaluated = evaluations.get(e['object_id'])
        if evaluated:
            phase += ' | truth: '+evaluated['truth'].upper()+(' (MATCH)' if evaluated['correct'] else ' (ERROR)')
    elif decision and inline_reject and (phase.startswith(('reject', 'good forward')) or phase == 'route result'):
        phase += ' | Cosmos = '+decision.upper()
    label = e['object_id']+' | '+phase
    if phases and phases[-1]['label'] == label:
        phases[-1]['end'] = e['video_frame']+1
    else:
        phases.append({'start': e['video_frame'], 'end': e['video_frame']+1, 'label': label})

def stamp(frame):
    ms = round(frame/fps*1000)
    return f'{ms//3600000:02d}:{ms//60000%60:02d}:{ms//1000%60:02d},{ms%1000:03d}'

subtitles = []
for i, phase in enumerate(phases):
    subtitles.append(f'{i+1}\n{stamp(phase["start"])} --> {stamp(phase["end"])}\n'
                     f'{phase["label"]}\n'
                     'Camera motion: Lula IK / joint drives | Quality: real Cosmos Reason1-7B\n'
                     '20 fps simulation time; inference pauses excluded; independent inspection cell\n'
                     + ('Forward pass / sideways reject at inspection stop; no reverse transfer\n' if inline_reject else ''))
(run/'active_inspection.srt').write_text('\n'.join(subtitles))
target = run/('inline_inspection_reject.mp4' if inline_reject else 'active_inspection.mp4')
graph = ("[0:v]scale=960:540,setsar=1[left];"
         "[1:v]pad=640:540:0:30:black,setsar=1[right];"
         "[left][right]hstack,pad=1600:720:0:0:black,"
         "drawtext=text='ROBOT AND CONVEYOR':fontcolor=white:fontsize=22:box=1:boxcolor=black@0.6:x=18:y=14,"
         "drawtext=text='RAW WRIST CAMERA':fontcolor=white:fontsize=22:box=1:boxcolor=black@0.6:x=980:y=14,"
         "subtitles=active_inspection.srt:force_style='FontSize=14,MarginV=14'[out]")
subprocess.run(['ffmpeg', '-hide_banner', '-loglevel', 'error', '-y',
                '-framerate', str(fps), '-i', 'frames/%06d.png',
                '-framerate', str(fps), '-i', 'wrist_frames/%06d.png',
                '-filter_complex_threads', '2', '-filter_complex', graph, '-map', '[out]',
                '-c:v', 'libx264', '-threads', '2', '-pix_fmt', 'yuv420p', '-crf', '21',
                '-movflags', '+faststart', target.name], cwd=run, check=True)
probe = json.loads(subprocess.check_output(['ffprobe', '-v', 'error', '-show_entries',
    'format=duration:stream=width,height,nb_frames,r_frame_rate', '-of', 'json', str(target)]))
assert int(probe['streams'][0]['nb_frames']) == summary['video_frames']

results = summary.get('results', [])
if results:
    font_path = '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'
    font = ImageFont.truetype(font_path, 15)
    heading = ImageFont.truetype(font_path, 23)
    canvas = Image.new('RGB', (1600, 80+len(results)*350), '#f4f6f9')
    draw = ImageDraw.Draw(canvas)
    draw.text((20, 15), 'Actual model-input RGB / Cosmos judgments — all tested cases', font=heading, fill='#101d30')
    draw.text((20, 49), 'Camera-roll rectification, when recorded, is lossless. No ground-truth labels sent to the model.', font=font, fill='#3e4b5d')
    for i, result in enumerate(results):
        y = 80+i*350
        draw.text((20, y), f'{result["variant"]} | yaw: {result.get("carton_yaw_deg", 0):g} deg | truth: {result["truth"]} | final: {result["decision"]}',
                  font=heading, fill='#101d30' if result['correct'] else '#b21e24')
        for j, view in enumerate(result['views']):
            x = j*320
            image = run/'inspection_inputs'/Path(view['image']).name
            tile = ImageOps.contain(Image.open(image).convert('RGB'), (320, 240))
            canvas.paste(tile, (x+(320-tile.width)//2, y+38+(240-tile.height)//2))
            model = view.get('response', {}).get('model', {})
            draw.text((x+8, y+283), view['view']+' / '+model.get('decision', 'not evaluated'), font=font, fill='#101d30')
            facts = model.get('observed_facts', {})
            draw.text((x+8, y+306), 'lid: '+str(facts.get('lid_state', '?')), font=font, fill='#3e4b5d')
            draw.text((x+8, y+327), 'wall: '+str(facts.get('wall_state', '?'))+' | edge: '+str(facts.get('edge_state', '?')), font=font, fill='#3e4b5d')
    canvas.save(run/'inspection_views.png')

manifest = {'file': target.name, 'sha256': hashlib.sha256(target.read_bytes()).hexdigest(),
            'probe': probe, 'source': 'synchronized actual rendered camera pairs, unchanged order, no frame cuts',
            'playback': f'{fps} fps simulation time; inference pauses excluded, not wall-time playback',
            'encoder_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
(run/'active_video_manifest.json').write_text(json.dumps(manifest, indent=2))
print(json.dumps(manifest, indent=2))
