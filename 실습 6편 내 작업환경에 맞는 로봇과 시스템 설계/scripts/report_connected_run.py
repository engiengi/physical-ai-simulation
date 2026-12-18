"""Derive stage evidence and video subtitles from recorded events, never invent success."""
import argparse,json,hashlib
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('run');a=p.parse_args();root=Path(a.run)
fps=json.loads((root/'summary.json').read_text()).get('video_fps',10)
rows=[json.loads(line) for line in (root/'events.jsonl').read_text().splitlines()]
observations=[row for row in rows if row['event']=='loading_observation']
g1_only=not observations and any(row['event']=='supply_object_observed' for row in rows)
if g1_only:observations=[row for row in rows if row['event']=='supply_object_observed']
def label(phase):
    if phase=='g1_stabilize' or (g1_only and phase=='stabilize'):return 'G1: learned Homie standing | upper-body neutral hold'
    if phase=='g1_learned_GR00T':return 'G1: actual GR00T + Homie | learned supply success evaluated separately'
    if phase.startswith('g1_') or g1_only:
        assist=any(r['event']=='temporary_grasp_assist_attached' for r in rows)
        return 'G1 RECOVERY: traditional arm IK + learned Homie'+(' | TEMPORARY GRASP ATTACHMENT' if assist else ' | contact grasp attempt')
    if phase=='learned_PI05':return 'VLA: actual PI05 policy actions | success evaluated separately'
    if phase in ['feed_to_inspection','inspect']:return 'INSPECTION: real camera -> Cosmos Reason1 + independent CV'
    if phase=='conveyor_transfer':return 'TRANSFER: quality-gated physical conveyor | same parcel_000'
    if phase in ['dispatch','await_nav2']:return 'DISPATCH: physical cargo gate -> RTX / AMCL / Nav2'
    return 'RECOVERY: traditional Lula IK + physical grasp | NOT VLA success'
def stamp(seconds):
    ms=round(seconds*1000);h,ms=divmod(ms,3600000);m,ms=divmod(ms,60000);s,ms=divmod(ms,1000)
    return f'{h:02}:{m:02}:{s:02},{ms:03}'
segments=[]
for i,row in enumerate(observations):
    title=label(row['phase'])
    if not segments or segments[-1]['title']!=title:segments.append({'start_s':i/fps,'end_s':(i+1)/fps,'title':title})
    else:segments[-1]['end_s']=(i+1)/fps
(root/'control_modes.srt').write_text('\n\n'.join(f"{i+1}\n{stamp(s['start_s'])} --> {stamp(s['end_s'])}\n{s['title']}" for i,s in enumerate(segments))+'\n')
tasks=[r for r in rows if r['event']=='production_task']
handoffs=[r for r in rows if r['event']=='physical_handoff']
lat=[r['inference']['latency_ms'] for r in rows if r['event']=='vla_action']
data={'vla_action_count':len(lat),'mean_vla_action_call_ms':sum(lat)/len(lat) if lat else None,
      'report_generator_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
      'groot_action_count':sum(r['event']=='groot_action' for r in rows),
      'temporary_g1_grasp_assist_used':any(r['event']=='temporary_grasp_assist_attached' for r in rows),
      'task_transitions':tasks,'physical_handoffs':handoffs,
      'patrol_waypoints':sum(r['event']=='patrol_waypoint_reached' for r in rows),
      'patrol_alerts':sum(r['event']=='restricted_zone_entry' for r in rows),'video_segments':segments,
      'video_timing':f'{fps} fps simulation frames; inspection async waits continue physics when logged; other HTTP pauses add wall time only'}
data['task_wall_s']={}
for task in sorted({r['task_id'] for r in tasks}):
    subset=[r for r in tasks if r['task_id']==task]
    data['task_wall_s'][task]={'elapsed_s':subset[-1]['elapsed_s']-subset[0]['elapsed_s'],
                             'last_status':subset[-1]['status'],'failures':sum(r['status']=='failed' for r in subset)}
data['sampled_inference_ms']={}
for kind in ['g1_wbc_control','go2_rl_control']:
    samples=[r['inference_ms'] for r in rows if r['event']==kind and 'inference_ms' in r]
    if samples:data['sampled_inference_ms'][kind]={'samples':len(samples),'mean':sum(samples)/len(samples),'max':max(samples),'device':'CPU'}
resource=root/'resources.jsonl'
if resource.exists():
    samples=[]
    for line in resource.read_text().splitlines():
        row=json.loads(line)
        try:samples.append([float(v.strip()) for v in row['gpu_util_power_temp_mem'].split(',')[:3]])
        except (KeyError,ValueError):continue
    if samples:data['shared_gpu_resources']={'samples':len(samples),
        'mean_utilization_percent':sum(v[0] for v in samples)/len(samples),'max_power_W':max(v[1] for v in samples),
        'max_temperature_C':max(v[2] for v in samples),'scope':'whole GPU shared by models and renderer; not per-robot memory attribution'}
(root/'stage_evidence.json').write_text(json.dumps(data,indent=2,ensure_ascii=False))
lines=['# Recorded connected experiment','',f"Actual PI05 actions: {len(lat)}. Learned task success is reported separately in summary/review.",'',
       '| Video seconds | Control source |','|---|---|']
lines += [f"| {s['start_s']:.1f}–{s['end_s']:.1f} | {s['title']} |" for s in segments]
lines+=['','## Physical handoffs','']
lines += [f"- {r['object_id']} → {r['recipient']}: accepted={r['accepted']}; fresh={r['fresh']}, inside={r['inside']}, stable={r['stable']}, quality={r['quality']}" for r in handoffs]
lines+=['',f"Independent patrol: {data['patrol_waypoints']} waypoints, {data['patrol_alerts']} alerts.",
        '','Video time follows simulated motion. Synchronous HTTP pauses add wall time only; inspection_async_wait events identify waits during which independent robots and physics continue.']
(root/'stage_evidence.md').write_text('\n'.join(lines)+'\n')
print(json.dumps({k:v for k,v in data.items() if k not in ['task_transitions','physical_handoffs','video_segments']}))
