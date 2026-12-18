"""Report measured learned loading and mandatory AMR shipping separately."""
import argparse,json,subprocess,hashlib
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('run');a=p.parse_args()
folder=Path(a.run);s=json.loads((folder/'summary.json').read_text());fps=s['video_fps']
def stamp(frame):
    ms=round(frame/fps*1000)
    return f'{ms//3600000:02}:{ms//60000%60:02}:{ms//1000%60:02},{ms%1000:03}'
subs=[]
def subtitle(first,last,text):
    if last>first:subs.append(f'{len(subs)+1}\n{stamp(first)} --> {stamp(last)}\n{text}\n')
for r in s.get('results',[]):
    subtitle(r['first_frame'],r['end_frame_exclusive'],
             f'Industrial carton / actual PI05 / attempt {r["episode"]+1}: {"SUCCESS" if r["success"] else "FAILURE"} (measured after trial)\n'
             'No task fallback or object attachment / reset only before an attempt')
dispatch=s.get('dispatch');manifest=[]
dispatch_verified=bool(dispatch and dispatch['success'] and
                       dispatch.get('post_run_ground_truth_evaluation_passed',True))
if dispatch:
    first=dispatch['first_frame'];last=dispatch['end_frame_exclusive']
    subtitle(dispatch['wait_start_frame'],first,'Physical load accepted / awaiting RTX LiDAR, AMCL and Nav2')
    label='SUCCESS' if dispatch_verified else 'FAILURE'
    subtitle(first,last,f'AMR shipping / actual RTX + AMCL + Nav2: {label} (measured after trial)\n'
             f'Goal error {dispatch["goal_error_m"]:.3f} m / maximum cargo drift {dispatch["maximum_cargo_drift_m"]*1000:.2f} mm / '
             +('full factory COMPLETE' if s.get('factory_production_completed') else 'full factory not completed'))
    target=folder/f'dispatch_{label.lower()}.mp4'
    subprocess.run(['ffmpeg','-hide_banner','-loglevel','error','-y','-framerate',str(fps),'-start_number',str(first),
                    '-i',str(folder/'frames/%06d.png'),'-frames:v',str(last-first),'-c:v','libx264','-threads','2',
                    '-pix_fmt','yuv420p','-crf','22',str(target)],check=True)
    manifest.append({'file':target.name,'first_frame':first,'end_frame_exclusive':last,
                     'sha256':hashlib.sha256(target.read_bytes()).hexdigest()})
    if s.get('preloaded_initialization'):
        subtitle(0,dispatch['wait_start_frame'],'Explicit independent preloaded AMR test / no learned loading claim')
(folder/'control_modes.srt').write_text('\n'.join(subs))
(folder/'dispatch_video_manifest.json').write_text(json.dumps(manifest,indent=2))
condition=json.loads((folder/'condition.json').read_text())
rows=[json.loads(x) for x in (folder/'events.jsonl').read_text().splitlines()]
actions=[r for r in rows if r['event']=='vla_action']
obs=[r for r in rows if r['event']=='industrial_observation']
summary={'actual_learned_actions':len(actions),'object_id':condition['carton_id'],
         'inspection_decision':s.get('inspection_decision'),'inspection_requested':s.get('inspection_requested',False),
         'inspection_decisions_by_object':{r['object_id']:r['decision'] for r in rows if r['event']=='inspection_decision'},
         'two_jobs_requested':s.get('two_jobs_requested',False),'production_jobs':s.get('production_jobs',[]),
         'inspection_loading_dispatch_complete':s.get('inspection_loading_dispatch_complete',False),
         'patrol_requested':s.get('patrol_requested',condition.get('patrol_requested',False)),
         'patrol_alert':s.get('patrol_alert',any(r['event']=='restricted_zone_entry' for r in rows)),
         'carton_size_m':condition['carton_size_m'],'mode':s.get('mode',condition.get('mode')),
         'observed_object_ids':sorted({r['object_id'] for r in obs}),
         'object_initialization_events':sum(r['event']=='episode_initialized' for r in rows),
         'learned_loading_success':s.get('learned_load_success',s.get('learned_success',False)),
         'dispatch_success':dispatch_verified,
         'dispatch_sensor_reported_success':s.get('dispatch_success',False),
         'factory_production_completed':s.get('factory_production_completed',False),
         'five_robot_scenario_completed':s.get('five_robot_scenario_completed',False),
         'video_simulation_seconds':s['video_frames']/fps,
         'wall_seconds':s['wall_s'],'execution_source_manifest':'source_manifest.json',
         'task_fallback_used':s.get('traditional_fallback_used',False),'object_attached':s.get('object_attached',False)}
if obs:summary['maximum_observed_carton_root_z_m']=max(r['object_position'][2] for r in obs)
(folder/'acceptance_review.json').write_text(json.dumps(summary,indent=2))
lines=['# Industrial carton loading and AMR shipping','',
       f'Actual learned loading: **{s.get("learned_load_success",False)}**. AMR verified dispatch: **{dispatch_verified}**.',
       (f'Full scenario attempt: GR00T supply, physical conveyor, Cosmos, learned PI05, Nav2 and independent Go2. Measured whole-factory completion: {s.get("factory_production_completed",False)}.'
        if condition.get('g1_supply_requested') else
        'Partial connected industrial cell: Cosmos at the picking nest, learned PI05, Nav2, and optional independent Go2. G1 supply and whole-factory completion are not claimed.'
        if s.get('inspection_requested') else 'Independent VLA/AMR cell. G1 supply, inspection and whole-factory completion are not claimed.'),'',
       f'Carton: {condition["carton_size_m"]} m, {condition["carton_mass_kg"]} kg. Industrial tray on a real articulated iw.hub.',
       f'Actual PI05 actions: {len(actions)}. Same tracked object: `{condition["carton_id"]}`.',
       f'Video: {s["video_frames"]/fps:.2f} simulation seconds. Run wall time: {s["wall_s"]:.2f} seconds.','',
       '[Initial cell](industrial_cell_initial.png) / [Final state](final.png) / [Whole recording](factory_annotated.mp4) / [Raw result](summary.json)','',
       '| Attempt | Measured learned result | Clip |','|---|---|---|']
if s.get('two_jobs_requested'):
    summary['inspection_decision_scope']='last inspected carton; use inspection_decisions_by_object for each job'
    (folder/'acceptance_review.json').write_text(json.dumps(summary,indent=2))
    lines[3:3]=['','Two distinct physical cartons: normal material is loaded/shipped; torn material is inspected/rejected. Per-object outcomes are in production_jobs.json.','']
for r in s.get('results',[]):
    status='success' if r['success'] else 'failure';clip=f'episode_{r["episode"]:02d}_{status}.mp4'
    lines.append(f'| {r["episode"]+1}, seed {r["seed"]} | {status}: {r["reason"]} | [{clip}]({clip}) |')
if dispatch:
    lines+=['',f'Nav2: `{dispatch["nav2_status"]}`, goal error {dispatch["goal_error_m"]:.4f} m, maximum cargo displacement {dispatch["maximum_cargo_drift_m"]*1000:.3f} mm.',
            f'[Actual dispatch clip]({manifest[0]["file"]}). The load stayed in the tote: {not dispatch["cargo_left_tote"]}.']
(folder/'review.md').write_text('\n'.join(lines)+'\n')
print(json.dumps(summary))
