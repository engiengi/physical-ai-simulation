"""Bounded real PI05 trial. No scripted waypoints are returned as policy actions."""
import base64
import io
import json
import urllib.request
import hashlib,time
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation
from isaacsim.core.utils.types import ArticulationAction
from isaacsim.robot.manipulators.examples.franka import KinematicsSolver


def try_pi05(arm, product, cameras, advance, emit, steps=120, attempt=0,observation_dir=None,
             cargo_center=(2.45,-3.18,.2725),cargo_half_extent=(.10,.10,.035),
             instruction='Pick up the small cardboard box from the conveyor and place it on the mobile robot cargo tray.',reference_profile='spatial',seed=None,
             workspace_bounds=((1.45,-3.55,.38),(2.8,-1.65,1.5)),placement_validator=None,gripper_adapter=None,
             server_url='http://127.0.0.1:18765',release_distance=.12,object_observer=None,infer_wait=None,action_steps=None):
    from factory.pi05_frames import LiberoFrames
    solver=KinematicsSolver(arm,end_effector_frame_name='panda_hand')
    solver.get_kinematics_solver().set_robot_base_pose(*arm.get_world_pose())
    frames=LiberoFrames(*arm.get_world_pose(),profile=reference_profile)
    emit('vla_frame_contract',state='LIBERO grip-site position and right_hand orientation',
         ik_frame='panda_hand',reference_base=frames.reference_base.tolist(),factory_base=frames.origin.tolist(),
         grip_offset=frames.grip_offset.tolist(),action_frame='LIBERO world -> measured factory base rotation',
         reference_profile=reference_profile,action_source='unchanged learned PI05 output; no task waypoints')
    failures=0;stable_released_steps=0
    for step in range(steps):
        pos,rot=solver.compute_end_effector_pose()
        policy_pos,policy_quat=frames.observation(pos,rot)
        quat=Rotation.from_matrix(rot).as_quat();pictures={};inputs={};prepared_at=time.perf_counter()
        for name,cam in cameras.items():
            buffer=io.BytesIO()
            Image.fromarray(cam.get_rgba()[...,:3].astype(np.uint8)).save(buffer,format='PNG',compress_level=1)
            pictures[name]=base64.b64encode(buffer.getvalue()).decode()
            if observation_dir:
                path=Path(observation_dir)/f'attempt_{attempt}'/f'{step:04d}_{name}.png';path.parent.mkdir(parents=True,exist_ok=True)
                path.write_bytes(buffer.getvalue());inputs[name]={'path':str(path),'sha256':hashlib.sha256(buffer.getvalue()).hexdigest(),'image_capture_time_s':float(cam.get_current_frame()['rendering_time'])}
        preparation_ms=(time.perf_counter()-prepared_at)*1000
        request={'step':attempt*steps+step,'reset':step==0,'images':pictures,
                 'eef_pos':policy_pos.tolist(),'eef_quat_xyzw':policy_quat.tolist(),
                 'gripper_qpos':gripper_adapter.observation() if gripper_adapter else (arm.get_joint_positions()[-2:]*[1,-1]).tolist(),
                 'instruction':instruction}
        if step==0 and seed is not None:request['seed']=seed
        if step==0 and action_steps is not None:request['action_steps']=action_steps
        req=urllib.request.Request(server_url,json.dumps(request).encode(),{'Content-Type':'application/json'})
        requested_at=time.perf_counter()
        def infer():
            with urllib.request.urlopen(req,timeout=180) as response:return json.load(response)
        result=infer_wait(infer) if infer_wait else infer()
        http_ms=(time.perf_counter()-requested_at)*1000
        action=np.asarray(result['action'],float)
        if action.shape!=(7,) or not np.isfinite(action).all():raise ValueError('Invalid learned action')
        delta=np.clip(action,-1,1);ok=False;guard=False
        for gain in [1.,.5,.25,.125]:
            target,orientation=frames.target(pos,rot,delta,gain)
            # Protect the pedestal/conveyor from unbounded domain-shift motion.
            # A rejected action ends this learned attempt, never becomes a scripted action.
            if not (np.all(target>np.asarray(workspace_bounds[0])) and np.all(target<np.asarray(workspace_bounds[1]))):
                guard=True;continue
            command,ok=solver.compute_inverse_kinematics(target,orientation,position_tolerance=.001,orientation_tolerance=.025)
            if ok:break
        emit('vla_action',attempt=attempt,step=step,policy_output=action.tolist(),inference=result,
             client_http_wall_ms=http_ms,observation_preparation_wall_ms=preparation_ms,
             observation_images=inputs,eef_quat_xyzw=quat.tolist(),gripper_qpos=request['gripper_qpos'],
             policy_eef_position=policy_pos.tolist(),policy_eef_quat_xyzw=policy_quat.tolist(),
             measured_joint_positions=arm.get_joint_positions().tolist(),
             commanded_joint_positions=np.asarray(command.joint_positions).tolist() if ok and command.joint_positions is not None else None,
             target_hand_position_world=target.tolist(),
             eef_position=pos.tolist(),ik_success=bool(ok),workspace_guard=guard,
             control_source='learned_PI05_delta_pose_to_Lula_IK')
        if not ok:
            failures+=1
            if guard or failures>=10:return False,'workspace guard' if guard else 'consecutive IK failures'
        else:
            failures=0;arm.apply_action(command)
        if gripper_adapter:gripper_adapter.command(delta[6],attempt,step)
        finger=.04 if gripper_adapter else (0. if delta[6]>0 else .04)
        arm.apply_action(ArticulationAction(joint_positions=np.array([finger,finger]),joint_indices=np.array([7,8])))
        advance(.05,'learned_PI05')
        measured=object_observer() if object_observer else None
        if object_observer and measured is None:
            stable_released_steps=0
            emit('vla_placement_unobserved',attempt=attempt,step=step,accepted=False)
            continue
        obj=np.asarray(measured['position']) if measured else product.get_world_pose()[0]
        object_speed=float(np.linalg.norm(measured['velocity'] if measured else product.get_linear_velocity()))
        hand_now,hand_rotation=solver.compute_end_effector_pose()
        inside=bool(np.all(np.abs(obj-np.asarray(cargo_center))<np.asarray(cargo_half_extent)))
        if placement_validator is not None:
            validation=placement_validator()
            inside=bool(validation['inside'])
            emit('vla_cargo_geometry',attempt=attempt,step=step,**validation)
        # Wide tooling stops at ~0.025 m while holding the 20 cm carton.
        # Require an actual open command and near-open measured fingers, so a
        # seated but still squeezed carton cannot pass the release proxy.
        released=bool(delta[6]<=0 and np.min(arm.get_joint_positions()[-2:])>.035
                      and np.linalg.norm(hand_now-obj)>release_distance)
        if gripper_adapter:released=gripper_adapter.released(product,hand_now,hand_rotation,attempt,step)
        stable=bool(object_speed<.03)
        stable_released_steps=stable_released_steps+1 if inside and released and stable else 0
        emit('vla_placement_gate',attempt=attempt,step=step,object_position=obj.tolist(),inside=inside,
             released_proxy=released,stable=stable,stable_released_steps=stable_released_steps,
             commanded_open=bool(delta[6]<=0),measured_finger_positions=arm.get_joint_positions()[-2:].tolist(),
             minimum_hand_distance_m=release_distance,
             target=list(cargo_center),object_speed_m_s=object_speed,position_source='RGB-D' if object_observer else 'simulator evaluation')
        if stable_released_steps>=10:return True,'physical cargo stable with open/retracted gripper for 0.5 simulation seconds'
        # A legitimate learned placement must descend from the .77 m belt
        # to the .27 m tray. The old .60 m cutoff rejected that path itself.
        if obj[2]<.15:return False,'carton reached floor instead of cargo tray'
    return False,'learned action budget exhausted'
