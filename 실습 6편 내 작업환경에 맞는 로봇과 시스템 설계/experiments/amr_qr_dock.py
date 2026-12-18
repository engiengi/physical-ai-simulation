"""Independent real rendered-camera docking; optional saved-map round trip.

Carton is explicitly preloaded at initialization, never reported as VLA loading.
"""
import argparse,json,math,sys,time,traceback
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--round-trip',action='store_true')
# Recorded saved-map arrival with clearance from the loading pedestal.
p.add_argument('--offset',type=float,nargs=3,default=[.762,-.187,.249])
p.add_argument('--motion-profile',choices=['baseline','responsive','efficient'],default='baseline')
p.add_argument('--vision-profile',choices=['baseline','multiscale'],default='baseline')
p.add_argument('--scene-style',choices=['baseline','industrial','industrial_detail'],default='baseline');p.add_argument('--livestream',action='store_true');p.add_argument('--record-video',action='store_true');p.add_argument('--settings',type=Path);a=p.parse_args()
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from factory.learner_settings import navigation_settings
settings=navigation_settings(json.loads(a.settings.read_text()) if a.settings else {})
from factory.evidence import Evidence,FrameRecorder,save_rgb
out=Path(a.output)
if out.exists():raise RuntimeError('Choose a new run')
e=Evidence(out,'independent preloaded QR docking'+(' with actual Nav2 shipping and return' if a.round_trip else '; no navigation/learning claim'))
from isaacsim import SimulationApp
from factory.live_practice import LivePractice,stream_arguments
app=SimulationApp({'headless':True,'hide_ui':False,'renderer':'RaytracedLighting','anti_aliasing':0,'extra_args':stream_arguments(a.livestream)})
live=LivePractice(app,'Exercise 3-5 | Navigation and QR') if a.livestream else None
recorder=None;nav=None
try:
 import numpy as np,omni.usd
 from scipy.spatial.transform import Rotation
 from isaacsim.core.utils.stage import open_stage
 from isaacsim.core.api import World
 from isaacsim.core.prims import SingleArticulation,SingleRigidPrim
 from isaacsim.sensors.camera import Camera
 from isaacsim.core.utils.viewports import set_camera_view
 from isaacsim.core.utils.types import ArticulationAction
 from factory.qr_docking import QRDock,install_marker,DOCK_ORIGIN
 if a.round_trip:
  from isaacsim.core.utils.extensions import enable_extension
  enable_extension('isaacsim.ros2.bridge');app.update()
 source=Path('/factory/outputs/development/lecture6_uncut_normal_v3_02')
 config=json.loads((source/'condition.json').read_text())
 open_stage(str(source/'initial_scene.usda'));stage=omni.usd.get_context().get_stage()
 for path in ['/World/FactoryG1','/World/Robots/Go2']:stage.RemovePrim(path)
 marker=install_marker(stage);(out/'marker.json').write_text(json.dumps(marker,indent=2))
 from factory.scene_dressing import install,physics_signature
 signature=physics_signature(stage);decor=install(stage,a.scene_style)
 if signature!=physics_signature(stage):raise RuntimeError('Scene dressing changed physics')
 (out/'conditions.json').write_text(json.dumps({'settings':settings,'motion_profile':a.motion_profile,'vision_profile':a.vision_profile,'scene_style':a.scene_style,
     'offset':a.offset,'round_trip':a.round_trip,'scene_dressing':decor},indent=2))
 pose=DOCK_ORIGIN.copy();yaw=0.
 if not a.round_trip:pose[:2]+=a.offset[:2];yaw=a.offset[2]
 q=Rotation.from_euler('z',yaw).as_quat()[[3,0,1,2]]
 world=World(physics_dt=.005,rendering_dt=.05);world.get_physics_context().enable_fabric(True)
 amr=world.scene.add(SingleArticulation('/World/Robots/ShippingAMR/Model',name='amr',position=pose,orientation=q))
 arm=world.scene.add(SingleArticulation('/World/Robots/LoadingFranka',name='arm'))
 inspect=world.scene.add(SingleArticulation('/World/Robots/InspectionFranka',name='inspection'))
 cargo_center=np.asarray(config['target_position'])+[0,0,.012]
 cargo_center=pose+Rotation.from_euler('z',yaw).apply(cargo_center-DOCK_ORIGIN)
 carton=world.scene.add(SingleRigidPrim('/World/Products/industrial_carton_000',name='carton',position=cargo_center,
   orientation=(Rotation.from_euler('z',yaw)*Rotation.from_quat(np.asarray(config['supply']['source_quaternion'])[[1,2,3,0]])).as_quat()[[3,0,1,2]]))
 # Explicit preload initialization aligns the actual referenced carton mesh,
 # whose prim origin is not its bottom centre, with the actual tray floor.
 # This is performed before physics and is never used during navigation.
 from pxr import UsdGeom,Usd
 cache=UsdGeom.BBoxCache(Usd.TimeCode.Default(),[UsdGeom.Tokens.default_,UsdGeom.Tokens.render])
 bound=cache.ComputeWorldBound(stage.GetPrimAtPath('/World/Products/industrial_carton_000')).ComputeAlignedRange()
 floor=cache.ComputeWorldBound(stage.GetPrimAtPath(config['tray_path']+'/Bottom')).ComputeAlignedRange()
 lo=np.asarray(bound.GetMin());hi=np.asarray(bound.GetMax());flo=np.asarray(floor.GetMin());fhi=np.asarray(floor.GetMax())
 delta=np.r_[(flo[:2]+fhi[:2])/2-(lo[:2]+hi[:2])/2,fhi[2]+.008-lo[2]]
 carton.set_world_pose(position=cargo_center+delta)
 carton.set_default_state(position=cargo_center+delta)
 (out/'preload.json').write_text(json.dumps({'scope':'initialization only; no learned loading claim','mesh_bounds_before':[lo.tolist(),hi.tolist()],'tray_floor_bounds':[flo.tolist(),fhi.tolist()],'initialization_translation':delta.tolist()}))
 record=Camera('/World/QRDockRecord',resolution=(1280,720))
 dock=QRDock(amr,e.event,out,motion_profile=a.motion_profile,vision_profile=a.vision_profile,speed_scale=settings['dock_speed_scale'])
 world.reset();world.step(render=False)
 aq=np.asarray(config['initial_joints']);iq=np.array([0.,-.785,0.,-2.356,0.,1.571,.785,.015,.015])
 arm.set_joint_positions(aq);inspect.set_joint_positions(iq)
 record.initialize();record.set_focal_length(2.4);record.set_horizontal_aperture(2.8)
 dock.initialize();wheels=np.array([amr.get_dof_index(n) for n in ['left_wheel_joint','right_wheel_joint']])
 if a.round_trip:
  from factory.amr_ros import AMRROS
  import omni.replicator.core as rep
  calibration=json.loads(Path('/factory/configs/warehouse_map_calibration.json').read_text())
  provenance=json.loads(Path('/factory/outputs/development/warehouse_survey_02/survey/provenance.json').read_text())
  nav=AMRROS(amr,e.event,lidar_height=settings['lidar_height_m'],calibration=calibration,map_provenance=provenance,initial_xy_yaw=(*pose[:2],yaw),spin_budget=16)
  rep.orchestrator.set_capture_on_play(True)
 set_camera_view(pose+[-2.1,-2.0,2.1],pose+[0,0,.4],camera_prim_path=record.prim_path)
 for _ in range(16):world.render()
 recorder=FrameRecorder();tick=0;frame=0;visual=False;command=np.zeros(2);phase='settle';scan_blocked=False
 cargo_reference=None;cargo_max_shift=0.
 def truth():
  global cargo_reference,cargo_max_shift
  position,quat=amr.get_world_pose();r=Rotation.from_quat(quat[[1,2,3,0]])
  cargo_local=r.inv().apply(carton.get_world_pose()[0]-position)
  if cargo_reference is None:cargo_reference=cargo_local.copy()
  cargo_max_shift=max(cargo_max_shift,float(np.linalg.norm(cargo_local-cargo_reference)))
  return {'position':position.tolist(),'target_error_m':float(np.linalg.norm(position[:2]-DOCK_ORIGIN[:2])),
          'yaw_error_rad':float(r.as_euler('xyz')[2]),'evaluation_only':True,
          'cargo_position_body':cargo_local.tolist(),'cargo_max_relative_shift_m':cargo_max_shift}
 def advance(seconds):
  global tick,frame,command,scan_blocked
  if (out/'STOP').exists():raise RuntimeError('Operator stopped physical docking trial; evidence preserved')
  for _ in range(round(seconds/.005)):
   arm.apply_action(ArticulationAction(joint_positions=aq));inspect.apply_action(ArticulationAction(joint_positions=iq))
   if tick%10==0:
    if visual:
     command,state=dock.command(world.current_time)
     if nav:
      scan=nav.latest_scan
      if scan is None or world.current_time-nav.last_scan>.6:command[:]=0.;state='lidar_missing_or_stale'
      else:
       angles=scan.angle_min+np.arange(len(scan.ranges))*scan.angle_increment
       rear=np.abs(np.arctan2(np.sin(angles-np.pi),np.cos(angles-np.pi)))<math.radians(35)
       ranges=np.asarray(scan.ranges);valid=rear & np.isfinite(ranges) & (ranges>scan.range_min)
       if np.any(valid) and ranges[valid].min()<.82:command[:]=0.;state='rear_clearance_stop';scan_blocked=True
      nav.visual_docking_command(command,world.current_time)
     measured=truth()
     e.event('qr_dock_control',simulation_time_s=world.current_time,command_v_w=command.tolist(),state=state,**measured)
     if cargo_max_shift>.05:raise RuntimeError('Cargo shifted more than 5 cm; docking stopped')
    if nav:nav.update(world.current_time,.05)
    else:
     speeds=np.array([command[0]-.265*command[1],command[0]+.265*command[1]])/.08
     amr.apply_action(ArticulationAction(joint_velocities=speeds,joint_indices=wheels))
   if live:live.gate(world.render,'Phase: '+phase)
   world.step(render=False);tick+=1
   if tick%10==0:
    dock.mount();position=amr.get_world_pose()[0]
    eye=position+np.array([-2.1,-2.,2.1]);look=position+np.array([0.,0.,.4])
    set_camera_view(eye,look,camera_prim_path=record.prim_path);world.render()
    if visual:dock.observe(world.current_time)
    if a.record_video:recorder.save(record,out/'frames'/f'{frame:06d}.png');frame+=1
    if frame%10==0:e.event('docking_record',video_frame=frame-1,phase=phase,**truth())
 advance(2.);initial=truth();route_results=[]
 if cargo_max_shift>.05:raise RuntimeError("Preloaded cargo moved during settling; abort before navigation")
 if a.round_trip:
  from lifecycle_msgs.srv import GetState
  client=nav.node.create_client(GetState,'/bt_navigator/get_state');future=None
  for _ in range(600):
   advance(.1)
   if future is None and client.service_is_ready():future=client.call_async(GetState.Request())
   if future is not None and future.done():
    if future.result().current_state.id==3 and nav.counts['amcl'] and nav.estimated_world_xy() is not None:break
    future=None
  else:raise TimeoutError('Nav2 readiness')
  route=[[6.2,-2.542649,0.],[7.,-3.4,math.pi/2],[7.,14.,math.pi],[-3.,14.,0.],
         [7.,14.,-math.pi/2],[7.,-3.4,math.pi],[5.0,-2.542649,0.]]
  for index,goal in enumerate(route):
   phase='outbound' if index<4 else 'return';nav.send_goal(*goal)
   for _ in range(2200):
    advance(.1)
    if nav.status()!='running':break
   status=nav.status();nav.enabled=False
   row={'leg':index,'goal':goal,'status':status,'video_frame':frame-1,'ground_truth_evaluation':truth()}
   route_results.append(row);e.event('round_trip_leg_end',**row)
   if status!='succeeded':raise RuntimeError('Nav2 route leg failed')
  advance(1.)
 before=truth()
 if a.round_trip:
  before.update(commanded_staging_goal=route[-1],position_error_to_commanded_goal_m=float(np.linalg.norm(np.asarray(before['position'])[:2]-route[-1][:2])),
                remaining_distance_to_dock_m=before['target_error_m'])
 e.event('map_only_arrival',**before,scope='general navigation staging pose, final dock is farther back; use error to its own commanded goal for the navigation comparison')
 phase='qr_docking';visual=True;start=world.current_time
 for _ in range(1800):
  advance(.1)
  if dock.finished:break
 command[:]=0.;visual=False
 if nav:nav.visual_docking_command(command,world.current_time)
 advance(1.);final=truth()
 passed=bool(dock.finished and final['target_error_m']<.015 and abs(final['yaw_error_rad'])<math.radians(1.5) and cargo_max_shift<.05)
 recorder.close();save_rgb(record,out/'final.png')
 e.finish('succeeded' if passed else 'failed',preloaded_initialization=True,learned_loading_executed=False,
  route_results=route_results,initial=initial,map_only=before,qr_final=final,sensor_gate=dock.finished,
  final_ground_truth_used_only_for_evaluation=True,docking_sim_seconds=world.current_time-start,
  cargo_retained=cargo_max_shift<.05,cargo_max_relative_shift_m=cargo_max_shift,
  visual_observation_frames=dock.frame,scan_clearance_stop=scan_blocked,video_frames=frame,video_fps=20)
 if live:live.hold(world.render)
except Exception as exc:
 (out/'exception.txt').write_text(traceback.format_exc())
 if not e.stream.closed:e.finish('failed',error=repr(exc),preloaded_initialization=True,learned_loading_executed=False,video_fps=20)
finally:
 if recorder:recorder.close()
 if nav:nav.close()
 app.close()
