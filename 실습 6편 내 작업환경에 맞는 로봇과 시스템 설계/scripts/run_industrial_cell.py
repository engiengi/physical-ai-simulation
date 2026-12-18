"""Reproducible industrial VLA/AMR trial with project-owned Nav2 and evidence."""

from pathlib import Path as _RunPath
import sys as _run_sys
_run_sys.path.insert(0, str(next(p for p in _RunPath(__file__).resolve().parents if (p / "course_runs.py").is_file())))
from course_runs import new_output, latest_output

import argparse,hashlib,json,os,subprocess,sys,time,urllib.request
from pathlib import Path
from datetime import datetime
p=argparse.ArgumentParser();p.add_argument('--output')
p.add_argument('--mode',choices=['learned-load-dispatch','transport-preloaded'],default='learned-load-dispatch')
p.add_argument('--episodes',type=int,default=6);p.add_argument('--steps',type=int,default=400);p.add_argument('--seed',type=int,default=42)
p.add_argument('--policy-url',default='http://127.0.0.1:18765')
p.add_argument('--groot-policy-url',default='http://127.0.0.1:18769')
p.add_argument('--groot-execution-horizon',type=int,default=50,choices=range(1,51))
p.add_argument('--groot-wait-command',choices=['stop','continue-bounded'],default='stop')
p.add_argument('--retry-fixture')
p.add_argument('--carton-size',type=float,nargs=3,default=[.16,.06,.08]);p.add_argument('--gui',action='store_true')
p.add_argument('--inspection',action='store_true');p.add_argument('--patrol',action='store_true')
p.add_argument('--inspection-two-views',action='store_true')
p.add_argument('--student-fault',choices=['none','inspection-unavailable'],default='none',help='Exercise fault: withhold inspection input; never forge a model decision')
p.add_argument('--inspection-active',action='store_true')
p.add_argument('--g1',action='store_true');p.add_argument('--groot-episodes',type=int,default=8);p.add_argument('--groot-actions',type=int,default=2000)
p.add_argument('--wide-jaws',action='store_true')
p.add_argument('--large-tote',action='store_true')
p.add_argument('--arm-height-offset',type=float,default=0.)
p.add_argument('--vacuum-tool',action='store_true')
p.add_argument('--two-jobs',action='store_true')
p.add_argument('--torn-style',choices=['open_top','side_tear','open_cut_top'],default='open_top')
p.add_argument('--patrol-profile')
p.add_argument('--supply-retry-layouts')
p.add_argument('--supply-contact-evidence',action='store_true')
p.add_argument('--route',choices=['short','shipping','survey'],default='short')
p.add_argument('--map',default='maps/factory_v2.yaml');p.add_argument('--map-provenance')
p.add_argument('--map-calibration')
p.add_argument('--odometry',choices=['wheel','simulator'],default='wheel')
p.add_argument('--sensor-localization',action=argparse.BooleanOptionalAction,default=True)
p.add_argument('--sensor-handoffs',action=argparse.BooleanOptionalAction,default=True)
p.add_argument('--production-fixtures',action='store_true')
p.add_argument('--wide-supply-apron',action='store_true')
p.add_argument('--carton-clearance-guides',action='store_true')
p.add_argument('--runtime-profile',choices=['baseline','optimized'],default='baseline')
p.add_argument('--scene-style',choices=['baseline','industrial','industrial_detail'],default='baseline')
p.add_argument('--camera-latency',choices=['pipelined','zero'],default='pipelined')
p.add_argument('--livestream',action='store_true');p.add_argument('--record-video',action='store_true')
a=p.parse_args();root=Path(__file__).resolve().parents[1];os.chdir(root)
if a.student_fault!='none' and not a.inspection:p.error('The inspection fault requires --inspection')
if a.gui and a.livestream:p.error('Choose --gui or --livestream')
if a.retry_fixture and not a.g1:
    p.error('--retry-fixture requires --g1; omit it for independent loading')
required=[]
if a.mode=='learned-load-dispatch':required.append(('PI05',18765))
if a.inspection:required.append(('Cosmos',18768))
if a.g1:required.append(('GR00T',18769))
if a.patrol:required.append(('person detector',18766))
service_health={}
for name,port in required:
    try:
        url=a.policy_url if name=='PI05' else a.groot_policy_url if name=='GR00T' else f'http://127.0.0.1:{port}'
        with urllib.request.urlopen(url+'/health',timeout=5) as response:
            service_health[name]=json.load(response)
    except Exception as exc:raise SystemExit(f'{name} service unavailable on {port}; simulation not started: {exc}')
relative=Path(a.output or 'outputs/development/industrial_'+datetime.now().strftime('%Y%m%d_%H%M%S'))
if relative.is_absolute() or '..' in relative.parts or relative.parts[0]!='outputs':raise SystemExit('Use a project outputs/ folder')
out=root/relative
out=new_output(out);relative=out.relative_to(root)
if a.gui:
    state=subprocess.run(['docker','inspect','-f','{{.State.Running}}','physical-ai-factory-gui'],capture_output=True,text=True)
    if state.stdout.strip()=='true':raise SystemExit('Close the existing project GUI first')
out.chmod(0o2775)
(out/'services_at_start.json').write_text(json.dumps(service_health,indent=2))
subprocess.run(['docker','restart','physical-ai-factory-nav2'],check=True,stdout=subprocess.DEVNULL)
navlog=(out/'nav2.log').open('w')
navparams='configs/nav2_iwhub.yaml' if a.route=='short' else 'configs/nav2_iwhub_long.yaml'
for value in [a.map,navparams]+([a.map_provenance] if a.map_provenance else [])+([a.map_calibration] if a.map_calibration else []):
    path=Path(value)
    if path.is_absolute() or '..' in path.parts or not path.is_file():raise SystemExit('Use an existing project-relative map/config path')
    target=out/'navigation_inputs'/path.name;target.parent.mkdir(exist_ok=True)
    target.write_bytes(path.read_bytes())
if a.map_provenance and not json.loads(Path(a.map_provenance).read_text()).get('loop_completed'):
    raise SystemExit('The supplied survey did not finish its physical loop')
if a.map_provenance:
    import yaml
    provenance=json.loads(Path(a.map_provenance).read_text())
    if Path('/factory/'+a.map)!=Path(provenance['map']):
        # Evidence paths inside the simulation can be project-relative.
        if Path(a.map)!=Path(provenance['map']):raise SystemExit('Map and provenance refer to different files')
    grid=Path(a.map).parent/yaml.safe_load(Path(a.map).read_text())['image']
    if hashlib.sha256(grid.read_bytes()).hexdigest()!=provenance['image_sha256']:raise SystemExit('Saved SLAM map hash mismatch')
    (out/'navigation_inputs'/grid.name).write_bytes(grid.read_bytes())
if a.map_calibration or a.g1:
    import yaml
    sys.path.insert(0,str(root))
    from factory.map_frames import world_to_map
    calibration=json.loads(Path(a.map_calibration).read_text()) if a.map_calibration else None
    if calibration:
        grid=Path(a.map).parent/yaml.safe_load(Path(a.map).read_text())['image']
        if hashlib.sha256(grid.read_bytes()).hexdigest()!=calibration['slam_image_sha256']:raise SystemExit('Map calibration is for a different SLAM image')
    parameters=yaml.safe_load(Path(navparams).read_text())
    initial=[4.166072,-2.542649] if a.g1 else [3.05,-3.4]
    x,y=world_to_map(initial,calibration) if calibration else initial
    parameters['amcl']['ros__parameters']['initial_pose'].update(x=float(x),y=float(y),yaw=-calibration['map_to_world_yaw_rad'] if calibration else 0.)
    calibrated=out/'navigation_inputs/nav2_calibrated.yaml';calibrated.write_text(yaml.safe_dump(parameters,sort_keys=False))
    navparams=str(calibrated.relative_to(root))
nav=subprocess.Popen(['docker','exec','-e','FASTDDS_BUILTIN_TRANSPORTS=UDPv4','-e','ROS_DOMAIN_ID=87',
    'physical-ai-factory-nav2','bash','-lc','source /opt/ros/jazzy/setup.bash\n'
    f'ros2 launch nav2_bringup bringup_launch.py map:=/factory/{a.map} '
    f'params_file:=/factory/{navparams} use_sim_time:=true'],stdout=navlog,stderr=subprocess.STDOUT)
go2_nav=None;go2_navlog=None
if a.sensor_localization and a.patrol:
    go2_navlog=(out/'go2_localization.log').open('w')
    go2_nav=subprocess.Popen(['docker','exec','-e','FACTORY_PATROL_PROFILE=/factory/'+str(a.patrol_profile),
        '-e','FACTORY_MAP_CALIBRATION='+('/factory/'+a.map_calibration if a.map_calibration else ''),
        '-e','FASTDDS_BUILTIN_TRANSPORTS=UDPv4','-e','ROS_DOMAIN_ID=87',
        'physical-ai-factory-nav2','bash','-lc','source /opt/ros/jazzy/setup.bash\nsource /factory/ros2_sensor_ws/install/setup.bash\nros2 launch /factory/configs/go2_localization.launch.py'],stdout=go2_navlog,stderr=subprocess.STDOUT)
slam=None;slamlog=None
if a.route=='survey':
    slamlog=(out/'slam.log').open('w')
    slam=subprocess.Popen(['docker','exec','-e','FASTDDS_BUILTIN_TRANSPORTS=UDPv4','-e','ROS_DOMAIN_ID=87',
        'physical-ai-factory-nav2','bash','-lc','source /opt/ros/jazzy/setup.bash\n'
        'ros2 launch /factory/configs/warehouse_survey.launch.py'],stdout=slamlog,stderr=subprocess.STDOUT)
monitor=subprocess.Popen([sys.executable,'scripts/monitor_resources.py','--output',str(out/'resources.jsonl'),'--stop-file',str(out/'MONITOR_STOP')])
extra=['--mode',a.mode,'--episodes',str(a.episodes),'--steps',str(a.steps),'--seed',str(a.seed),'--carton-size',*map(str,a.carton_size),'--nav2']
extra+=['--policy-url',a.policy_url,'--runtime-profile',a.runtime_profile,'--camera-latency',a.camera_latency]
extra+=['--scene-style',a.scene_style,'--student-fault',a.student_fault]
extra+=['--groot-policy-url',a.groot_policy_url]
extra+=['--groot-execution-horizon',str(a.groot_execution_horizon),'--groot-wait-command',a.groot_wait_command]
extra+=['--torn-style',a.torn_style]
if a.inspection_two_views:extra+=['--inspection-two-views']
if a.inspection_active:extra+=['--inspection-active']
if a.supply_contact_evidence:extra+=['--supply-contact-evidence']
if a.retry_fixture:
    fixture=Path(a.retry_fixture)
    if fixture.is_absolute() or '..' in fixture.parts or not fixture.is_file():raise SystemExit('Use a project-relative retry fixture')
    extra+=['--retry-fixture','/factory/'+a.retry_fixture]
extra+=['--route',a.route,'--odometry',a.odometry]
if a.sensor_handoffs:extra+=['--sensor-handoffs']
if a.production_fixtures:extra+=['--production-fixtures']
if a.wide_supply_apron:extra+=['--wide-supply-apron']
if a.carton_clearance_guides:extra+=['--carton-clearance-guides']
if a.sensor_localization:extra+=['--sensor-localization','--localization-map','/factory/'+a.map]
if a.map_provenance:extra+=['--map-provenance','/factory/'+a.map_provenance]
if a.map_calibration:extra+=['--map-calibration','/factory/'+a.map_calibration]
if a.inspection:extra+=['--inspection']
if a.patrol:extra+=['--patrol']
if a.g1:extra+=['--g1','--groot-episodes',str(a.groot_episodes),'--groot-actions',str(a.groot_actions)]
if a.wide_jaws:extra+=['--wide-jaws']
if a.large_tote:extra+=['--large-tote']
if a.arm_height_offset:extra+=['--arm-height-offset',str(a.arm_height_offset)]
if a.vacuum_tool:extra+=['--vacuum-tool']
if a.two_jobs:extra+=['--two-jobs']
if a.patrol_profile:
    profile=Path(a.patrol_profile)
    if profile.is_absolute() or '..' in profile.parts or not profile.is_file():raise SystemExit('Use a project-relative patrol profile')
    extra+=['--patrol-profile','/factory/'+str(profile)]
if a.supply_retry_layouts:
    profile=Path(a.supply_retry_layouts)
    if profile.is_absolute() or '..' in profile.parts or not profile.is_file():raise SystemExit('Use a project-relative supply initialization profile')
    extra+=['--supply-retry-layouts','/factory/'+str(profile)]
if a.livestream:extra+=['--livestream']
if a.gui or a.livestream:extra+=['--wait-for-start','--hold-gui']
if a.record_video:extra+=['--record-video']
manifest={'mode':a.mode,'nav2_pid':nav.pid,'monitor_pid':monitor.pid,'output':str(relative),'extra':extra}
(out/'launcher.json').write_text(json.dumps(manifest,indent=2))
try:
    if a.gui:
        subprocess.run([sys.executable,'scripts/open_gui.py','--experiment','industrial-cell','--output',str(relative),'--launcher-output','--',*extra],check=True)
        while not (out/'summary.json').exists():
            state=subprocess.run(['docker','inspect','-f','{{.State.Running}}','physical-ai-factory-gui'],capture_output=True,text=True,check=True)
            if state.stdout.strip()!='true':break
            time.sleep(2)
        with (out/'simulation.log').open('w') as log:subprocess.run(['docker','logs','physical-ai-factory-gui'],stdout=log,stderr=subprocess.STDOUT)
    else:
        cmd=['docker','exec','-w','/factory','-e','ISAACSIM_HOST='+os.environ.get('ISAACSIM_HOST','')]
        for value in ['FASTDDS_BUILTIN_TRANSPORTS=UDPv4','ROS_DOMAIN_ID=87','ROS_DISTRO=jazzy',
                      'RMW_IMPLEMENTATION=rmw_fastrtps_cpp','LD_LIBRARY_PATH=/isaac-sim/exts/isaacsim.ros2.core/jazzy/lib']:
            cmd+=['-e',value]
        cmd+=['physical-ai-factory-dev','/isaac-sim/python.sh','experiments/industrial_loading_cell.py','--output',str(relative),*extra]
        with (out/'simulation.log').open('w') as log:result=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT)
        manifest['simulation_exit_code']=result.returncode
finally:
    (out/'MONITOR_STOP').touch();monitor.wait(timeout=10)
    # Stop only this project's navigation process after the simulation has ended.
    subprocess.run(['docker','restart','physical-ai-factory-nav2'],stdout=subprocess.DEVNULL,check=True)
    nav.wait(timeout=15);navlog.close()
    if slam:slam.wait(timeout=15);slamlog.close()
    if go2_nav:go2_nav.wait(timeout=15);go2_navlog.close()
    (out/'launcher.json').write_text(json.dumps(manifest,indent=2))
if (out/'summary.json').exists():
    summary=json.loads((out/'summary.json').read_text())
    if summary.get('error'):
        raise RuntimeError('Simulation failed: '+str(summary.get('error'))+'; see '+str(out/'simulation.log'))
    if a.record_video and summary.get('results'):subprocess.run([sys.executable,'scripts/report_independent_run.py',str(relative),'--clips'],check=True)
    if a.record_video and summary.get('video_frames') and (out/'condition.json').exists():
        subprocess.run([sys.executable,'scripts/report_industrial_run.py',str(relative)],check=True)
    label=('GR00T supply / Cosmos inspection / PI05 loading / Nav2 dispatch / independent Go2 RL' if a.g1 else 'Industrial carton / actual PI05 / AMR dispatch requires verified load' if a.mode=='learned-load-dispatch'
           else 'Independent preloaded industrial AMR transport / RTX + AMCL + Nav2 / no VLA loading claim')
    if a.record_video:subprocess.run([sys.executable,'scripts/encode_run.py',str(relative),'--label',label],check=True,stdout=subprocess.DEVNULL)
    if a.record_video and summary.get('factory_production_completed'):
        # The loading-only highlight below deliberately begins after supply.
        # Give the actual complete recording an unambiguous separate filename.
        full=out/'full_factory_cycle.mp4';full.symlink_to('factory_annotated.mp4')
        (out/'full_factory_cycle_manifest.json').write_text(json.dumps({
            'file':full.name,'source':'factory_annotated.mp4',
            'sha256':hashlib.sha256(full.read_bytes()).hexdigest(),
            'start_frame':0,'frame_count':summary['video_frames'],'fps':summary['video_fps'],
            'scope':'one actual run: normal carton learned supply/inspection/loading/shipping and torn carton learned supply/inspection/reject; retries retained' if a.two_jobs else 'one actual run: learned G1 supply, same carton inspection/loading/dispatch; retries retained',
            'factory_production_completed':True,
            'five_robot_scenario_completed':summary.get('five_robot_scenario_completed',False)},indent=2))
    if a.record_video and summary.get('learned_loading_dispatch_complete'):
        trial=next(r for r in summary['results'] if r['success'])
        fps=summary['video_fps'];first=trial['first_frame']
        # This loading/shipping clip must stop before a second reject work order.
        count=summary['dispatch']['end_frame_exclusive']-first
        video=out/'successful_load_dispatch.mp4'
        subprocess.run(['ffmpeg','-hide_banner','-loglevel','error','-y','-ss',str(first/fps),
                        '-i',str(out/'factory_annotated.mp4'),'-t',str(count/fps),'-c:v','libx264',
                        '-threads','2','-pix_fmt','yuv420p','-crf','22',str(video)],check=True)
        (out/'successful_cycle_manifest.json').write_text(json.dumps({
            'file':video.name,'sha256':hashlib.sha256(video.read_bytes()).hexdigest(),
            'source':'factory_annotated.mp4','start_frame_in_full_recording':first,'frame_count':count,
            'fps':fps,'simulation_seconds':count/fps,
            'scope':'successful independent attempt followed by Nav2 dispatch; no reset between loading and dispatch',
            'factory_production_completed':False},indent=2))
    print(json.dumps(summary,indent=2))
    if summary.get('status')=='failed':
        raise RuntimeError('Task did not complete; actual failed episodes and videos are preserved in '+str(relative))
else:raise RuntimeError('Simulation failed before summary; see simulation.log')
