"""Factory transfer evaluation: learned PI05 actions -> bounded delta pose -> Lula IK.

LIBERO's checkpoint is not trained on this cell. Failure is a valid evaluation result.
No scripted pick/place, object teleport, or grasp attachment is used.
"""
import argparse, base64, io, json, sys, time, urllib.request
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--steps',type=int,default=240)
p.add_argument('--inject-policy-failure-step',type=int,default=-1)
p.add_argument('--gui',action='store_true',help='Show the local Isaac Sim window')
a=p.parse_args();sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from factory.evidence import Evidence, save_rgb
from factory.tasks import FactoryTasks, ObjectState
e=Evidence(a.output,'pi05_factory_transfer')
tasks=FactoryTasks(e.event)
tasks.transition('load_product_000','loading_franka','started')
tasks.transition('load_product_000','loading_franka','running')
from isaacsim import SimulationApp
app=SimulationApp({'headless':not a.gui,'renderer':'RaytracedLighting'})
try:
    import numpy as np
    from PIL import Image
    from scipy.spatial.transform import Rotation
    from isaacsim.core.api import World
    from isaacsim.core.api.objects import FixedCuboid, DynamicCuboid
    from isaacsim.core.utils.stage import add_reference_to_stage
    from isaacsim.core.utils.viewports import set_camera_view
    from isaacsim.core.utils.types import ArticulationAction
    from isaacsim.robot.manipulators.examples.franka import Franka, KinematicsSolver
    from isaacsim.sensors.camera import Camera
    root='https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.0'
    w=World(stage_units_in_meters=1,physics_dt=1/120,rendering_dt=1/20)
    add_reference_to_stage(root+'/Isaac/Environments/Simple_Warehouse/warehouse.usd','/World/Warehouse')
    w.scene.add(FixedCuboid('/World/Table',name='table',position=np.array([.4,0,.35]),scale=np.array([1.2,1.1,.7])))
    arm=w.scene.add(Franka('/World/Franka',name='franka',usd_path=root+'/Isaac/Robots/FrankaRobotics/FrankaPanda/franka.usd',position=np.array([0,0,.7])))
    product=w.scene.add(DynamicCuboid('/World/Products/product_000',name='product_000',position=np.array([.48,-.15,.735]),scale=np.array([.05,.05,.05]),mass=.08,color=np.array([.03,.5,.08])))
    target=np.array([.48,.22,.72])
    w.scene.add(FixedCuboid('/World/Tray',name='tray',position=target,scale=np.array([.2,.2,.04]),color=np.array([.05,.1,.5])))
    cameras=[]
    for name,eye,look in [('image',[1.2,-1.1,1.5],[.4,0,.85]),('image2',[.5,.0,1.7],[.45,0,.7])]:
        camera=Camera('/World/Franka/panda_hand/WristCamera' if name=='image2' else '/World/'+name,resolution=(256,256));cameras.append((name,camera,eye,look))
    for prim in list(w.stage.Traverse()):
        if str(prim.GetPath()).startswith('/World/Franka/') and prim.IsInstanceable():prim.SetInstanceable(False)
    w.reset()
    initial=np.array([0,-.6,0,-2.2,0,1.6,.8,.04,.04])
    arm.set_joint_positions(initial);arm.set_joints_default_state(positions=initial)
    arm.apply_action(ArticulationAction(joint_positions=initial))
    solver=KinematicsSolver(arm);solver.get_kinematics_solver().set_robot_base_pose(*arm.get_world_pose())
    e.event('controller_configuration',position_scale_m=.05,rotation_scale_rad=.5,
            position_tolerance_m=.0005,orientation_tolerance_rad=.01,
            source='installed robosuite/controllers/config/osc_pose.json output_max; Lula IK replaces OSC dynamics')
    for name,cam,eye,look in cameras:
        cam.initialize();cam.set_focal_length(2.4);cam.set_horizontal_aperture(2.4)
        e.event('camera_clipping_before',camera=name,range=list(cam.get_clipping_range()))
        cam.set_clipping_range(near_distance=.01,far_distance=100.)
        if name=='image2':
            # Exact eye_in_hand local pose/FOV from installed robosuite Panda XML.
            cam.set_horizontal_aperture(2*2.4*np.tan(np.deg2rad(75/2)))
            cam.set_local_pose(np.array([.05,0,0]),np.array([0,2**-.5,2**-.5,0]),camera_axes='usd')
        else:
            set_camera_view(np.array(eye),np.array(look),camera_prim_path=cam.prim_path)
    if a.gui:set_camera_view(np.array([1.6,-1.6,1.6]),np.array([.4,0,.85]))
    for _ in range(30):w.step(render=True)
    for name,cam,_,_ in cameras:
        camera_pos,camera_quat=cam.get_world_pose(camera_axes='usd')
        e.event('camera_calibration',camera=name,position=camera_pos.tolist(),quaternion_wxyz=camera_quat.tolist(),clipping_range=list(cam.get_clipping_range()))
    initial_pos=product.get_world_pose()[0].copy();latencies=[];ik_failures=0;success=False;consecutive_ik_failures=0;retried=False;transport_recoveries=0
    for step in range(a.steps):
        pos,rot=solver.compute_end_effector_pose()
        quat=Rotation.from_matrix(rot).as_quat()
        pictures={}
        for name,cam,_,_ in cameras:
            rgb=cam.get_rgba()[...,:3].astype(np.uint8)
            buffer=io.BytesIO();Image.fromarray(rgb).save(buffer,format='PNG')
            pictures[name]=base64.b64encode(buffer.getvalue()).decode()
        request={'step':step,'reset':step==0 or consecutive_ik_failures==20,'images':pictures,'eef_pos':pos.tolist(),
                 'eef_quat_xyzw':quat.tolist(),'gripper_qpos':(arm.get_joint_positions()[-2:]*np.array([1,-1])).tolist(),
                 'instruction':'Pick up the green product and place it in the blue tray.'}
        for attempt in range(2):
            try:
                if step==a.inject_policy_failure_step and attempt==0:
                    e.event('fault_injected',step=step,fault_type='simulated transport exception',physical_state_unchanged=True)
                    raise ConnectionError('deliberately injected policy transport failure')
                req=urllib.request.Request('http://127.0.0.1:18765',data=json.dumps(request).encode(),headers={'Content-Type':'application/json'})
                with urllib.request.urlopen(req,timeout=180) as response:result=json.load(response)
                if attempt:
                    transport_recoveries+=1;e.event('recovery_completed',step=step,policy_response_received=True)
                break
            except (ConnectionError,urllib.error.URLError,TimeoutError) as exc:
                tasks.transition('load_product_000','loading_franka','failed',reason=repr(exc))
                if attempt:raise
                tasks.transition('load_product_000','loading_franka','retrying',recovery='reset policy queue and request fresh action from unchanged physical observation')
                tasks.transition('load_product_000','loading_franka','started')
                tasks.transition('load_product_000','loading_franka','running')
                request['reset']=True
        action=np.array(result['action']);latencies.append(result['latency_ms'])
        if action.shape!=(7,) or not np.isfinite(action).all():raise ValueError('Invalid policy action')
        delta=np.clip(action,-1,1)
        # Preserve the learned direction; line search reduces unreachable increments.
        # There are no pick/place waypoints in this controller.
        ok=False
        for gain in (1.,.5,.25,.125):
            goal=pos+delta[:3]*.05*gain
            goal_q=(Rotation.from_rotvec(delta[3:6]*.5*gain)*Rotation.from_quat(quat)).as_quat()
            command,ok=solver.compute_inverse_kinematics(goal,goal_q[[3,0,1,2]],position_tolerance=.0005,orientation_tolerance=.01)
            if ok:break
        if ok:
            arm.apply_action(command);consecutive_ik_failures=0
        else:
            ik_failures+=1;consecutive_ik_failures+=1
            if consecutive_ik_failures==20 and not retried:
                tasks.transition('load_product_000','loading_franka','failed',reason='20 consecutive IK failures')
                tasks.transition('load_product_000','loading_franka','retrying',recovery='reset learned action queue; replan from current RGB and state')
                tasks.transition('load_product_000','loading_franka','started')
                tasks.transition('load_product_000','loading_franka','running');retried=True
        finger=.0 if delta[6]>0 else .04
        arm.apply_action(ArticulationAction(joint_positions=np.array([finger,finger]),joint_indices=np.array([7,8])))
        control_start=w.current_time
        for _ in range(6):w.step(render=False)
        w.render()
        measured_dt=w.current_time-control_start
        if abs(measured_dt-.05)>1e-6:raise RuntimeError(f'VLA control dt mismatch: {measured_dt}')
        observed=product.get_world_pose()[0];velocity=product.get_linear_velocity()
        inside=bool(np.all(np.abs(observed[:2]-target[:2])<.075) and .74<observed[2]<.8)
        success=inside and float(np.linalg.norm(velocity))<.02
        e.event('policy_control_observation',step=step,sim_time=w.current_time,measured_control_dt=measured_dt,policy_output=action.tolist(),inference=result,
                controller='delta pose + backtracking Lula IK + physical gripper',ik_success=bool(ok),eef_position=pos.tolist(),target_position=goal.tolist(),
                object_id='product_000',object_position=observed.tolist(),object_velocity=velocity.tolist(),
                physically_in_tray=inside,success=bool(success))
        tasks.observe(ObjectState('product_000',tuple(observed.tolist()),tuple(velocity.tolist()),time.monotonic()))
        save_rgb(cameras[0][1],Path(a.output)/'frames'/f'{step:06d}.png')
        if step%10==0:save_rgb(cameras[1][1],Path(a.output)/'wrist'/f'{step:06d}.png')
        if success:break
    tasks.transition('load_product_000','loading_franka','succeeded' if success else 'failed',reason='physical target gate' if success else 'episode budget exhausted')
    handoff=tasks.confirm_handoff('product_000','nova_carter',target+[0,0,.045],[.075,.075,.035])
    e.event('shipping_gate',dispatch_allowed=handoff,reason='requires physical load and upstream quality evidence',production_completed=False)
    e.finish('succeeded' if success else 'failed',steps=step+1,physical_task_success=bool(success),
             policy_executed=True,ik_failures=ik_failures,transport_recoveries=transport_recoveries,initial_object_position=initial_pos.tolist(),
             final_object_position=observed.tolist(),mean_action_latency_ms=float(np.mean(latencies)),
             limitations=['LIBERO-to-Isaac factory domain shift','wrist pose/FOV and right-finger sign adapted from robosuite; external camera still differs',
                          'Lula IK differs from LIBERO operational-space dynamics'],video_fps=20)
except Exception as exc:
    e.finish('failed',error=repr(exc));raise
finally:app.close()
