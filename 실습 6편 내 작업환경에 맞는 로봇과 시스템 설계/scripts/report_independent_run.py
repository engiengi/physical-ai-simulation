"""Label actual independent trials and optionally extract exact episode clips."""
import argparse,json,subprocess,statistics,hashlib
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('run');p.add_argument('--clips',action='store_true');a=p.parse_args()
folder=Path(a.run);summary=json.loads((folder/'summary.json').read_text())
fps=summary['video_fps'];results=summary['results'];subs=[]
def stamp(seconds):
    ms=round(seconds*1000)
    return f'{ms//3600000:02}:{ms//60000%60:02}:{ms//1000%60:02},{ms%1000:03}'
lines=['# Independent learned-policy trials','',
       'Robot/object resets occur BETWEEN episodes. No task fallback or attachment was used.',
       'Simulation-time video; inference and startup wall time are in summary.json.','',
       '| Episode | Measured result | Simulation video seconds | Wall seconds | Clip |',
       '|---|---|---:|---:|---|']
for r in results:
    start=r['first_frame']/fps;end=r['end_frame_exclusive']/fps
    status='SUCCESS' if r['success'] else 'FAILURE'
    name=f'episode_{r["episode"]:02d}_{status.lower()}.mp4'
    subs.append(f'{r["episode"]+1}\n{stamp(start)} --> {stamp(end)}\n'
                f'Independent episode {r["episode"]+1}: {status} (post-run measurement)\n'
                'Learned policy; no task fallback / explicit reset before each episode\n')
    if a.clips:
        # Decode from source frames, so boundaries do not depend on GOP seeking.
        subprocess.run(['ffmpeg','-hide_banner','-loglevel','error','-y','-framerate',str(fps),
                        '-start_number',str(r['first_frame']),'-i',str(folder/'frames/%06d.png'),
                        '-frames:v',str(r['end_frame_exclusive']-r['first_frame']),'-c:v','libx264',
                        '-threads','2','-pix_fmt','yuv420p','-crf','22',str(folder/name)],check=True)
    lines.append(f'| {r["episode"]+1} | {status}: {r["reason"]} | {end-start:.2f} | {r["wall_s"]:.2f} | [{name}]({name}) |')
(folder/'control_modes.srt').write_text('\n'.join(subs))
(folder/'review.md').write_text('\n'.join(lines)+'\n')
if (folder/'resources.jsonl').exists():
    end=(folder/'summary.json').stat().st_mtime;start=end-summary['wall_s']
    samples=[json.loads(x) for x in (folder/'resources.jsonl').read_text().splitlines()]
    gpu=[]
    for sample in samples:
        if not start<=sample['wall_time_unix']<=end or sample.get('error'):continue
        try:gpu.append([float(x.strip()) for x in sample['gpu_util_power_temp_mem'].split(',')[:3]])
        except ValueError:continue
    events=[json.loads(x) for x in (folder/'events.jsonl').read_text().splitlines()]
    latency=[r['inference']['latency_ms'] for r in events if r['event']=='vla_action' and r['inference']['replanned']]
    report={'scope':'device-wide samples; other model weights remain resident','samples':len(gpu),
            'simulation_video_s':summary['video_frames']/fps,'wall_including_initialization_s':summary['wall_s'],
            'episode_loop_wall_s':sum(r['wall_s'] for r in results),
            'gb10_memory_used':'N/A from nvidia-smi; host unified memory samples retained'}
    if gpu:report.update(mean_gpu_utilization_pct=statistics.mean(x[0] for x in gpu),
                        maximum_power_w=max(x[1] for x in gpu),maximum_temperature_C=max(x[2] for x in gpu))
    if latency:report['policy_replan_latency_median_ms']=statistics.median(latency)
    (folder/'resource_summary.json').write_text(json.dumps(report,indent=2))
clips=[]
for video in sorted(folder.glob('episode_*_*.mp4')):
    probe=subprocess.run(['ffprobe','-v','error','-show_entries','format=duration:stream=codec_name,nb_frames',
                          '-of','json',str(video)],capture_output=True,text=True,check=True)
    clips.append({'file':video.name,'sha256':hashlib.sha256(video.read_bytes()).hexdigest(),'probe':json.loads(probe.stdout)})
(folder/'episode_video_manifest.json').write_text(json.dumps(clips,indent=2))
print(json.dumps({'episodes':len(results),'successes':sum(r['success'] for r in results),'clips':a.clips}))
