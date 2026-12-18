"""Independent real scan-localized obstacle patrol with the official Go2 RL policy."""
import argparse,json,math,sys,traceback
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--output',required=True)
p.add_argument('--profile',default='/factory/configs/patrol_factory_obstacles_v13.json')
p.add_argument('--seconds',type=float,default=250.)
a=p.parse_args();sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from factory.evidence import Evidence,FrameRecorder,save_rgb
out=Path(a.output)
if out.exists():raise RuntimeError('Choose a new output directory')
e=Evidence(out,'independent actual LiDAR / RF2O / AMCL / A* / official Go2 RL obstacle patrol')
from isaacsim import SimulationApp
app=SimulationApp({'headless':True,'renderer':'RaytracedLighting','anti_aliasing':0})
recorder=None;nav=None
try:
 import numpy as np,omni.usd,carb
 from isaacsim.core.utils.extensions import enable_extension
 enable_extension('isaacsim.ros2.bridge');app.update()
 from isaacsim.core.utils.stage import open_stage
 from isaacsim.core.api import World
 from isaacsim.core.prims import SingleArticulation
 from isaacsim.core.utils.types import ArticulationAction
 from factory.amr_ros import AMRROS
 from factory.go2_localization import Go2Localization
 from factory.go2_controller import Go2Patrol
 from factory.patrol_planner import PatrolPlanner
 from factory.patrol_vision import PatrolVision
 from factory.tasks import FactoryTasks
 import omni.replicator.core as rep
 profile=json.loads(Path(a.profile).read_text());(out/'profile.json').write_text(json.dumps(profile,indent=2))
 source=Path('/factory/outputs/development/lecture6_uncut_normal_v3_02')
 config=json.loads((source/'condition.json').read_text())
 open_stage(str(source/'full_factory_layout.usda'));stage=omni.usd.get_context().get_stage()
 for path in ['/World/FactoryG1','/World/Robots/G1','/World/Products']:stage.RemovePrim(path)
 carb.settings.get_settings().set_int('/persistent/physics/numThreads',4)
 world=World(physics_dt=.005,rendering_dt=.05);world.get_physics_context().enable_fabric(True)
 robot=world.scene.add(SingleArticulation('/World/Robots/Go2/Model',name='go2',position=np.asarray(profile['initial_position']),orientation=np.asarray(profile['initial_quaternion_wxyz'])))
 amr=world.scene.add(SingleArticulation('/World/Robots/ShippingAMR/Model',name='amr'))
 arm=world.scene.add(SingleArticulation('/World/Robots/LoadingFranka',name='arm'))
 inspector=world.scene.add(SingleArticulation('/World/Robots/InspectionFranka',name='inspector'))
 watch=PatrolVision(robot,FactoryTasks(e.event,inspection_authority='reasoner'),e.event,out,profile)
 world.reset();world.step(render=False)
 aq=np.asarray(config['initial_joints']);iq=np.array([0.,-.785,0.,-2.356,0.,1.571,.785,.015,.015])
 arm.set_joint_positions(aq);inspector.set_joint_positions(iq)
 patrol=Go2Patrol(robot,e.event,cruise_speed=profile['cruise_speed_m_s'],waypoints=profile['waypoints'],motion_profile=profile,backend='onnx',localization_pending=True)
 calibration=json.loads(Path('/factory/configs/warehouse_map_calibration.json').read_text())
 provenance=json.loads(Path('/factory/outputs/development/warehouse_survey_02/survey/provenance.json').read_text())
 nav=AMRROS(amr,e.event,calibration=calibration,map_provenance=provenance,initial_xy_yaw=(*config['amr_chassis_initial_position'][:2],0.),spin_budget=32)
 q=profile['initial_quaternion_wxyz'];yaw=math.atan2(2*(q[0]*q[3]+q[1]*q[2]),1-2*(q[2]**2+q[3]**2))
 map_yaml='/factory/outputs/development/warehouse_survey_02/survey/warehouse_slam.yaml'
 localization=Go2Localization(robot,nav.node,e.event,out,map_yaml,[*profile['initial_position'][:2],yaw],calibration)
 patrol.localization=localization;watch.localization=localization
 patrol.route_planner=PatrolPlanner(map_yaml,calibration,localization,e.event,out)
 rep.orchestrator.set_capture_on_play(True);watch.initialize();watch.pose(0.)
 for _ in range(16):world.render()
 stage.GetRootLayer().Export(str(out/'initial_scene.usda'));recorder=FrameRecorder();frame=0;valid_count=0;min_clearance=float('inf')
 for tick in range(round(a.seconds/.005)):
  if tick%200==0 and (out/'STOP').exists():raise RuntimeError('Operator stopped; evidence retained')
  arm.apply_action(ArticulationAction(joint_positions=aq));inspector.apply_action(ArticulationAction(joint_positions=iq))
  if tick%10==0:nav.update(world.current_time,.05);localization.acquire(world.current_time)
  patrol.update();world.step(render=False)
  if tick%10==0:
   watch.pose(world.current_time);world.render()
   if tick%100==0:watch.inspect(tick)
   recorder.save(watch.record,out/'frames'/f'{frame:06d}.png');frame+=1
   pos=robot.get_world_pose()[0];valid_count+=int(localization.valid())
   for obstacle in profile['route_obstacles']:
    delta=np.maximum(np.abs(pos[:2]-obstacle['center_xy'])-np.asarray(obstacle['size_m'][:2])/2,0.)
    min_clearance=min(min_clearance,float(np.linalg.norm(delta)))
   e.event('patrol_record',video_frame=frame-1,simulation_time_s=world.current_time,
           position=pos.tolist(),evaluation_only=True,estimated_pose=localization.pose().tolist(),
           localization_valid=localization.valid(),waypoint=patrol.waypoint)
  if patrol.fallen or patrol.stalled or patrol.waypoint>=len(patrol.points):break
 recorder.close();save_rgb(watch.record,out/'final.png')
 crossed=[i for i,state in watch.threshold_state.items() if state=='crossed']
 passed=patrol.waypoint>=len(patrol.points) and not patrol.fallen and len(crossed)==len(watch.thresholds)
 e.finish('succeeded' if passed else 'failed',waypoints_reached=patrol.waypoint,waypoint_count=len(patrol.points),
          fallen=patrol.fallen,stalled=patrol.stalled,distance_m=patrol.distance_m,sim_seconds=world.current_time,
          thresholds_crossed=crossed,threshold_count=len(watch.thresholds),restricted_zone_alert=watch.alerted,
          min_body_origin_clearance_to_crates_m=min_clearance,clearance_is_evaluation_only=True,
          valid_localization_recorded_frames=valid_count,video_frames=frame,video_fps=20,
          policy='unchanged official Isaac Lab flat Go2 RL; no terrain-policy training claim')
except Exception as exc:
 (out/'exception.txt').write_text(traceback.format_exc())
 if not e.stream.closed:e.finish('failed',error=repr(exc),video_fps=20)
finally:
 if recorder:recorder.close()
 if nav:nav.close()
 app.close()
