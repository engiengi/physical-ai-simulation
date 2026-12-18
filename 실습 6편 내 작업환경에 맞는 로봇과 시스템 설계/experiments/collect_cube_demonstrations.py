"""OFFLINE TRAINING DATA ONLY: measured classical-controller demonstrations.

This program never runs in the production coordinator, never calls a VLA, and
never reports learned-policy/factory success. Failed demonstrations are retained.
RGB/state/action records use the same frame contract as the actual PI05 client.
"""
import argparse,json,sys,time
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--source',required=True);p.add_argument('--output',required=True)
p.add_argument('--episodes',type=int,default=1)
p.add_argument('--study-protocol')
p.add_argument('--livestream',action='store_true')
p.add_argument('--record-video',action='store_true')
a=p.parse_args()
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from factory.evidence import Evidence,FrameRecorder,save_rgb
out=Path(a.output)
if out.exists():raise RuntimeError('Use a fresh training output directory')
source=Path(a.source);config=json.loads((source/'condition.json').read_text())
e=Evidence(out,'offline classical demonstration collection; not learned execution')
protocol=json.loads(Path(a.study_protocol).read_text()) if a.study_protocol else None
if protocol:
    (out/'study_protocol.json').write_text(json.dumps(protocol,indent=2))
    if a.episodes!=len(protocol['demonstration_conditions']):raise ValueError('Collect all declared demonstrations')
from isaacsim import SimulationApp
from factory.live_practice import LivePractice,stream_arguments
app=SimulationApp({'headless':True,'hide_ui':False,'renderer':'RaytracedLighting','anti_aliasing':0,'extra_args':stream_arguments(a.livestream)})
live=LivePractice(app,'PI05 teacher data collection') if a.livestream else None
try:
    import numpy as np,omni.usd
    from scipy.spatial.transform import Rotation
    from isaacsim.core.api import World
    from isaacsim.core.prims import SingleRigidPrim,SingleArticulation,XFormPrim
    from isaacsim.core.utils.stage import open_stage
    from isaacsim.core.utils.types import ArticulationAction
    from isaacsim.robot.manipulators.examples.franka import Franka,KinematicsSolver
    from isaacsim.sensors.camera import Camera
    from factory.pi05_frames import LiberoFrames
    from factory.industrial_cell import cargo_geometry
    open_stage(str(source/'initial_scene.usda'));stage=omni.usd.get_context().get_stage()
    if not config.get('dock_clearance_change'):
        from factory.full_supply import clear_loading_dock
        clear_loading_dock(stage,config)
    fixture=None
    if protocol:
        from factory.production_fixtures import install
        from factory.learning_conditions import LightingConditions,episode_pose
        from pxr import UsdGeom,Gf
        fixture=config['production_fixtures'] if stage.GetPrimAtPath('/World/ProductionAlignment/Stop') and config.get('production_fixtures') else install(stage,config)
        UsdGeom.Xformable(stage.GetPrimAtPath(fixture['path'])).GetOrderedXformOps()[0].Set(
            Gf.Vec3d(*(np.asarray(fixture['stop_position'])+[0,0,-fixture['stop_stroke_m']])))
        lighting=LightingConditions(stage)
    for path in ['/World/FactoryG1','/World/Robots/G1','/World/Robots/Go2','/World/Robots/InspectionFranka']:stage.RemovePrim(path)
    world=World(stage_units_in_meters=1,physics_dt=.005,rendering_dt=.05);world.get_physics_context().enable_fabric(True)
    arm=world.scene.add(Franka('/World/Robots/LoadingFranka',name='arm'))
    amr=world.scene.add(SingleArticulation('/World/Robots/ShippingAMR/Model',name='amr'))
    product=world.scene.add(SingleRigidPrim('/World/Products/industrial_carton_000',name='product'))
    tray=XFormPrim(config['tray_path'])
    lift=world.scene.add(SingleRigidPrim('/World/Robots/ShippingAMR/Model/lift',name='cargo_lift'))
    external=Camera('/World/IndustrialPolicyExternal',resolution=(256,256))
    wrist=Camera('/World/Robots/LoadingFranka/panda_hand/IndustrialWrist',resolution=(256,256))
    camera=Camera('/World/IndustrialRecord',resolution=(1280,720))
    world.reset()
    for c in [external,wrist,camera]:c.initialize()
    for _ in range(16):world.render()
    from factory.industrial_cell import RigidMountedFrame
    tray=RigidMountedFrame(lift,tray,e.event)
    from omni.kit.viewport.utility import get_active_viewport
    viewport=get_active_viewport()
    if viewport:
        viewport.updates_enabled=a.livestream
        if a.livestream:viewport.camera_path='/World/IndustrialRecord'
    mapping=LiberoFrames(*arm.get_world_pose(),profile='object')
    solver=KinematicsSolver(arm,end_effector_frame_name='panda_hand')
    solver.get_kinematics_solver().set_robot_base_pose(*arm.get_world_pose())
    wheels=np.array([amr.get_dof_index(x) for x in ['left_wheel_joint','right_wheel_joint']])
    q=np.asarray(config['initial_joints']);size=np.asarray(config['carton_size_m'])
    if not np.allclose(size,[.2,.2,.2]):raise ValueError('This explicit teacher geometry is for the 20 cm cube only')
    recorder=FrameRecorder();frame=0;results=[];episode=0;step=0
    records=(out/'demonstrations.jsonl').open('w',buffering=1)
    def advance(seconds,phase):
        global frame
        for tick in range(round(seconds/.005)):
            amr.apply_action(ArticulationAction(joint_velocities=np.zeros(2),joint_indices=wheels))
            if live:live.gate(world.render,'Teacher: '+phase)
            world.step(render=False)
            if tick%10==9:
                world.render()
                if a.record_video:recorder.save(camera,out/'frames'/f'{frame:06d}.png')
                frame+=1
                e.event('teacher_observation',episode=episode,phase=phase,video_frame=frame-1,
                        object_position=product.get_world_pose()[0].tolist(),
                        tray_position=tray.get_world_poses(usd=False)[0][0].tolist(),
                        amr_position=amr.get_world_pose()[0].tolist(),simulation_time_s=world.current_time)
    # The factory arm is mounted at yaw pi. Its measured initial downward tool
    # orientation is close to Ry(pi); avoid an unnecessary half-turn in yaw.
    desired_rotation=Rotation.from_euler('y',np.pi)
    def command(goal,closed,phase):
        global step
        hand,rot=solver.compute_end_effector_pose();rotation=Rotation.from_matrix(rot)
        grip=hand+rotation.apply(mapping.grip_offset);delta=np.asarray(goal)-grip
        delta*=min(1.,.015/max(np.linalg.norm(delta),1e-9))
        turn=(desired_rotation*rotation.inv()).as_rotvec();turn*=min(1.,.05/max(np.linalg.norm(turn),1e-9))
        action=np.r_[mapping.rotation.inv().apply(delta)/.05,mapping.rotation.inv().apply(turn)/.5,1. if closed else -1.]
        state_pos,state_q=mapping.observation(hand,rot)
        pictures={}
        for key,c in [('image',external),('image2',wrist)]:
            path=out/'observations'/f'{episode:03d}'/f'{step:04d}_{key}.png';save_rgb(c,path)
            pictures[key]=str(path.relative_to(out))
        target,orientation=mapping.target(hand,rot,action)
        command,ok=solver.compute_inverse_kinematics(target,orientation,position_tolerance=.001,orientation_tolerance=.025)
        if not ok:raise RuntimeError('Teacher IK failed; no demonstration success')
        arm.apply_action(command)
        arm.apply_action(ArticulationAction(joint_positions=np.full(2,0. if closed else .04),joint_indices=np.array([7,8])))
        row={'episode':episode,'step':step,'phase':phase,'action':action.tolist(),
             'eef_pos':state_pos.tolist(),'eef_quat_xyzw':state_q.tolist(),
             'gripper_qpos':(arm.get_joint_positions()[-2:]*[1,-1]).tolist(),'images':pictures,
             'instruction':'Pick up the cardboard box and place it in the blue tray.',
             'source':'classical demonstration teacher, NOT learned PI05'}
        records.write(json.dumps(row)+'\n');e.event('teacher_action',**{k:v for k,v in row.items() if k!='images'})
        step+=1;advance(.05,phase)
        return float(np.linalg.norm(grip-goal)),float(np.linalg.norm((desired_rotation*rotation.inv()).as_rotvec()))
    def move(goal,closed,phase):
        for _ in range(180):
            distance,angle=command(goal,closed,phase)
            if distance<.006 and angle<.04:return
        raise RuntimeError('Teacher reach budget exhausted: '+phase)
    for episode in range(a.episodes):
        first=frame;step=0
        amr.set_world_pose(np.asarray(config['amr_chassis_initial_position']),np.array([1.,0.,0.,0.]))
        amr.set_linear_velocity(np.zeros(3));amr.set_angular_velocity(np.zeros(3));amr.set_joint_velocities(np.zeros(amr.num_dof))
        arm.set_joint_positions(q);arm.set_joint_velocities(np.zeros(9));arm.apply_action(ArticulationAction(joint_positions=q))
        jitter=np.random.default_rng(1000+episode).uniform(-.008,.008,2) if episode else np.zeros(2)
        initial=np.asarray(config['source_position'])+np.r_[jitter,.1]
        orientation=np.array([1.,0,0,0])
        condition=protocol['demonstration_conditions'][episode] if protocol else None
        if condition:
            initial,orientation=episode_pose(config,condition,fixture)
            e.event('teacher_condition',episode=episode,condition=condition,lighting=lighting.apply(condition['light_scale']))
        product.set_world_pose(initial,orientation);product.set_linear_velocity(np.zeros(3));product.set_angular_velocity(np.zeros(3))
        advance(1.,'teacher_initialization')
        initial=product.get_world_pose()[0]
        target=tray.get_world_poses(usd=False)[0][0].copy()
        # Grasp the upper side faces with clearance for the wide-tool bridge.
        grasp=initial+np.array([0.,0.,.075]);place=target+np.array([0.,0.,.186])
        e.event('teacher_targets',initial=initial.tolist(),grasp=grasp.tolist(),place=place.tolist(),
                authored_target=config['target_position'],arm_base=arm.get_world_pose()[0].tolist())
        try:
            move(grasp+[0,0,.15],False,'teacher_approach')
            move(grasp,False,'teacher_descend')
            for _ in range(20):command(grasp,True,'teacher_close')
            move(grasp+[0,0,.20],True,'teacher_lift')
            lift=float(product.get_world_pose()[0][2]-initial[2]);e.event('teacher_lift_measured',episode=episode,lift_m=lift)
            if lift<.10:raise RuntimeError('No measured contact grasp/lift; exclude this demonstration')
            move(place+[0,0,.20],True,'teacher_transfer')
            move(place,True,'teacher_place')
            for _ in range(20):command(place,False,'teacher_release')
            move(place+[0,0,.20],False,'teacher_retract')
            advance(.7,'teacher_settle')
            geom=cargo_geometry(product,tray,size,config['tray_inner_size_m'],origin='center')
            success=bool(geom['inside'] and np.linalg.norm(product.get_linear_velocity())<.03)
            reason='physical demonstration placement' if success else 'placement geometry rejected demonstration'
        except Exception as exc:success=False;reason=str(exc)
        row={'episode':episode,'teacher_success':success,'reason':reason,'steps':step,'first_frame':first,'end_frame_exclusive':frame,
             'geometry':cargo_geometry(product,tray,size,config['tray_inner_size_m'],origin='center')}
        if condition:row['condition']=condition
        results.append(row);e.event('teacher_episode_end',**row);save_rgb(camera,out/f'episode_{episode:03d}_final.png')
        (out/'episodes.json').write_text(json.dumps(results,indent=2))
    recorder.flush();records.close()
    (out/'condition.json').write_text(json.dumps({'source_scene':a.source,'purpose':'offline demonstrations only',
        'policy_executed':False,'traditional_teacher':True,'factory_production_completed':False,
        'initial_scene_configuration':config},indent=2))
    e.finish('succeeded' if any(r['teacher_success'] for r in results) else 'failed',results=results,
             teacher_successes=sum(r['teacher_success'] for r in results),policy_executed=False,
             factory_production_completed=False,video_frames=frame if a.record_video else 0,video_fps=20)
    if live:live.hold(world.render)
except Exception as exc:
    import traceback
    (out/'exception.txt').write_text(traceback.format_exc())
    if 'recorder' in locals():recorder.flush()
    e.finish('failed',error=repr(exc),policy_executed=False,factory_production_completed=False,
             video_frames=locals().get('frame',0),video_fps=20)
finally:
    if 'recorder' in locals():recorder.close()
    app.close()
