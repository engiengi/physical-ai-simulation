"""Run isolated, sensor-based lecture feedback experiments in DDS domain 89."""

from pathlib import Path as _RunPath
import sys as _run_sys
_run_sys.path.insert(0, str(next(p for p in _RunPath(__file__).resolve().parents if (p / "course_runs.py").is_file())))
from course_runs import new_output, latest_output

import argparse,json,math,shlex,subprocess,sys,time
from pathlib import Path
import yaml
p=argparse.ArgumentParser();p.add_argument('experiment',choices=['go2','qr']);p.add_argument('--output',required=True)
p.add_argument('--offset',type=float,nargs=3);p.add_argument('--round-trip',action='store_true');p.add_argument('--seconds',type=float,default=250.)
p.add_argument('--motion-profile',choices=['baseline','responsive','efficient'],default='baseline')
p.add_argument('--vision-profile',choices=['baseline','multiscale'],default='baseline')
p.add_argument('--scene-style',choices=['baseline','industrial','industrial_detail'],default='baseline')
p.add_argument('--livestream',action='store_true');p.add_argument('--record-video',action='store_true')
p.add_argument('--settings',type=Path)
a=p.parse_args();root=Path(__file__).resolve().parents[1]
if a.experiment=='go2' and (a.livestream or a.record_video):p.error('Live practice is available for qr; use the Go2 lesson for patrol')
if a.livestream:
    from factory.live_practice import require_stream_host
    require_stream_host(p)
out=Path(a.output)
if out.is_absolute():out=out.relative_to(root)
out=new_output(root/out,create=False).relative_to(root)
logs=root/(str(out)+'_launch');logs.mkdir(parents=True)
from_os=lambda f:'/factory/'+str(f.relative_to(root))
profile='configs/patrol_factory_obstacles_v13.json'
map_path='outputs/development/warehouse_survey_02/survey/warehouse_slam.yaml'
calibration=json.loads((root/'configs/warehouse_map_calibration.json').read_text())
sys.path.insert(0,str(root));from factory.map_frames import world_to_map
sys.path.insert(0,str(root))
from factory.learner_settings import navigation_settings
settings=navigation_settings(json.loads(a.settings.read_text()) if a.settings else {})
(logs/'settings.json').write_text(json.dumps(settings,indent=2))
parameters=yaml.safe_load((root/'configs/nav2_iwhub_long.yaml').read_text())
x,y=world_to_map([4.166072,-2.542649],calibration)
parameters['amcl']['ros__parameters']['initial_pose'].update(x=float(x),y=float(y),yaw=-calibration['map_to_world_yaw_rad'])
parameters['controller_server']['ros__parameters']['FollowPath']['max_vel_x']=settings['nav_speed_m_s']
parameters['amcl']['ros__parameters'].update(min_particles=settings['amcl_min_particles'],max_particles=settings['amcl_max_particles'])
params=logs/'nav2_params.yaml';params.write_text(yaml.safe_dump(parameters,sort_keys=False))
processes=[];streams=[];monitor=None
def launch(name,command,environment=()):
 pid=logs/(name+'.pid');log=(logs/(name+'.log')).open('w');streams.append(log)
 shell='source /opt/ros/jazzy/setup.bash\nsource /factory/ros2_sensor_ws/install/setup.bash\necho $$ > '+shlex.quote(from_os(pid))+'\nexec '+shlex.join(command)
 cmd=['docker','exec','-e','ROS_DOMAIN_ID=89','-e','FASTDDS_BUILTIN_TRANSPORTS=UDPv4']
 for env in environment:cmd+=['-e',env]
 cmd+=['physical-ai-factory-nav2','bash','-lc',shell]
 child=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT);processes.append((child,pid))
try:
 if a.experiment=='go2' or a.round_trip:
  launch('nav2',['ros2','launch','nav2_bringup','bringup_launch.py','map:=/factory/'+map_path,'params_file:='+from_os(params),'use_sim_time:=true'])
 if a.experiment=='go2':
  launch('go2_localization',['ros2','launch','/factory/configs/go2_localization.launch.py'],['FACTORY_PATROL_PROFILE=/factory/'+profile,'FACTORY_MAP_CALIBRATION=/factory/configs/warehouse_map_calibration.json'])
 cmd=['docker','exec','-w','/factory']
 for env in ['ROS_DOMAIN_ID=89','FASTDDS_BUILTIN_TRANSPORTS=UDPv4','ROS_DISTRO=jazzy','RMW_IMPLEMENTATION=rmw_fastrtps_cpp','LD_LIBRARY_PATH=/isaac-sim/exts/isaacsim.ros2.core/jazzy/lib']:cmd+=['-e',env]
 if a.livestream:
  import os
  cmd+=['-e','ISAACSIM_HOST='+os.environ.get('ISAACSIM_HOST','')]
 cmd+=['physical-ai-factory-dev','/isaac-sim/python.sh','experiments/'+('go2_obstacle_patrol.py' if a.experiment=='go2' else 'amr_qr_dock.py'),'--output',str(out)]
 if a.livestream:cmd+=['--livestream']
 if a.record_video:cmd+=['--record-video']
 if a.experiment=='go2':cmd+=['--seconds',str(a.seconds)]
 elif a.round_trip:cmd+=['--round-trip']
 elif a.offset:cmd+=['--offset',*[str(v) for v in a.offset]]
 if a.experiment=='qr':cmd+=['--settings',from_os(logs/'settings.json')]
 if a.experiment=='qr':cmd+=['--motion-profile',a.motion_profile,'--vision-profile',a.vision_profile,'--scene-style',a.scene_style]
 (logs/'command.json').write_text(json.dumps(cmd,indent=2))
 monitor=subprocess.Popen([sys.executable,'scripts/monitor_resources.py','--output',str(logs/'resources.jsonl'),'--stop-file',str(logs/'MONITOR_STOP')],cwd=root)
 with (logs/'simulation.log').open('w') as f:result=subprocess.run(cmd,cwd=root,stdout=f,stderr=subprocess.STDOUT)
 (logs/'exit_code.json').write_text(json.dumps({'simulator_exit_code':result.returncode,'experiment_summary':str(out/'summary.json')}))
finally:
 if monitor:(logs/'MONITOR_STOP').touch();monitor.wait(timeout=15)
 for child,pid in processes:
  if pid.exists():subprocess.run(['docker','exec','physical-ai-factory-nav2','kill','-INT',pid.read_text().strip()],check=False)
 for child,pid in processes:
  try:child.wait(timeout=25)
  except subprocess.TimeoutExpired:print('Own ROS launch still shutting down:',pid,file=sys.stderr)
 for stream in streams:stream.close()
if (root/out/'summary.json').exists():
 if a.record_video:subprocess.run([sys.executable,'scripts/encode_run.py',str(out)],cwd=root,check=True)
 print((root/out/'summary.json').read_text())
