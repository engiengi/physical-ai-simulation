"""Experimental OFFLINE early-carry demonstrator, never a policy fallback.

Only joint/navigation targets enter the unchanged Homie stack. Object state is
read for collection feedback, never written, attached or kinematically driven.
An unsuccessful intervention is retained and excluded from training.
"""
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from factory.g1_arm_kinematics import G1ArmKinematics
from experiments.g1_constrained_release_teacher import ReleaseTeacher


class UprightReleaseTeacher(ReleaseTeacher):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.ik.solve=lambda k,position,rotation,**unused:G1ArmKinematics.solve(
            self.ik,k,position,rotation,orientation_weight=.08)
        self.emit('offline_upright_release_orientation',orientation_weight=.08,autonomous_policy=False)
        self.bad_tilt_steps=0

    def action_at(self,step):
        q=self.product.get_world_pose()[1]
        upright=float((Rotation.from_quat(q[[1,2,3,0]])*self.source_rotation.inv()).apply([0,0,1])[2])
        self.bad_tilt_steps=self.bad_tilt_steps+1 if upright<.7 else 0
        if self.bad_tilt_steps>=6:raise RuntimeError('Offline release data-quality guard: upright below .7 for six consecutive command samples (~0.1 sim s)')
        return super().action_at(step)


class CarryTeacher:
    def __init__(self,stage,robot,product,controller,last_action,receiver,source_rotation,variant,emit,options):
        self.stage=stage;self.robot=robot;self.product=product;self.controller=controller
        self.receiver=np.asarray(receiver);self.source_rotation=source_rotation
        self.variant=variant;self.emit=emit;self.options=options
        self.action=np.asarray(last_action).copy();self.action[43:46]=0.;self.action[47:50]=0.
        self.ik=G1ArmKinematics(stage,robot,emit)
        contract=json.loads(Path('/factory/configs/g1_original_action_bounds.json').read_text())
        self.lower=np.array([-np.inf if x is None else x for x in contract['minimum']])
        self.upper=np.array([np.inf if x is None else x for x in contract['maximum']])
        for indices in self.ik.indices:
            self.ik.bounds[indices,0]=np.maximum(self.ik.bounds[indices,0],self.lower[indices])
            self.ik.bounds[indices,1]=np.minimum(self.ik.bounds[indices,1],self.upper[indices])
        pos,q=product.get_world_pose();root,rq=robot.get_world_pose()
        self.initial_rotation=Rotation.from_quat(q[[1,2,3,0]])
        relative=self.initial_rotation*source_rotation.inv()
        carton_yaw=relative.as_euler('xyz')[2]
        flat=Rotation.from_euler('z',carton_yaw)*source_rotation
        self.upright_delta=(flat*self.initial_rotation.inv()).as_rotvec()
        self.initial_yaw=float(Rotation.from_quat(rq[[1,2,3,0]]).as_euler('xyz')[2])
        self.root_offset=Rotation.from_euler('z',-self.initial_yaw).apply(pos-root)
        self.height=float(pos[2]);self.hand_offsets=[];self.hand_rotations=[]
        self.lift_m=float(options.get('carry_lift_m',0.))
        self.preload_m=float(options.get('carry_preload_m',0.))
        self.navigation_start=int(options.get('carry_navigation_start_step',50))
        self.measured_feedback=bool(options.get('carry_measured_feedback',False))
        self.navigation_started=False
        if not 0<=self.lift_m<=.12 or not 0<=self.preload_m<=.01:raise ValueError('Offline lift/preload outside pilot limits')
        measured=robot._articulation_view._physics_view.get_link_transforms()[0,self.ik.palms]
        self.initial_position_bias=[];self.rotation_bias=[]
        commanded_palms=[]
        for k,indices in enumerate(self.ik.indices):
            commanded=self.ik.forward(k,self.action[indices]);self.ik.last[k]=self.action[indices].copy()
            commanded_palms.append(commanded[:3,3].tolist())
            physical_rotation=Rotation.from_quat(measured[k,3:])
            commanded_rotation=Rotation.from_matrix(commanded[:3,:3])
            grasp_position=measured[k,:3] if self.measured_feedback else commanded[:3,3]
            grasp_rotation=physical_rotation if self.measured_feedback else commanded_rotation
            self.hand_offsets.append(self.initial_rotation.inv().apply(grasp_position-pos))
            self.hand_rotations.append(self.initial_rotation.inv()*grasp_rotation)
            self.initial_position_bias.append(commanded[:3,3]-measured[k,:3])
            self.rotation_bias.append(physical_rotation.inv()*commanded_rotation)
        self.initial_position_bias=np.asarray(self.initial_position_bias)
        self.position_bias=self.initial_position_bias.copy()
        self.release=None;self.release_start=None;self.bad_tilt_steps=0
        separation=np.asarray(self.hand_offsets[0])-np.asarray(self.hand_offsets[1]);separation[2]=0.
        self.squeeze_axis=separation/max(float(np.linalg.norm(separation)),1e-6)
        measured_palms=robot._articulation_view._physics_view.get_link_transforms()[0,self.ik.palms,:3]
        emit('offline_carry_teacher_start',carton_position=pos.tolist(),
             initial_upright=float(relative.apply([0,0,1])[2]),
             commanded_grasp_preload_preserved=True,original_action_bounds=True,
             commanded_palms=commanded_palms,measured_palms=measured_palms.tolist(),
             additional_preload_per_arm_m=self.preload_m,lift_m=self.lift_m,navigation_start_step=self.navigation_start,
             measured_feedback=self.measured_feedback,initial_commanded_minus_measured_palm_m=self.initial_position_bias.tolist(),
             control='offline measured-pose bounded dual-palm IK and navigation; learned Homie unchanged',
             object_pose_writes=False,attachments=False,autonomous_policy=False)

    def action_at(self,step):
        if self.release is not None:return self.release.action_at(step-self.release_start)
        pos,q=self.product.get_world_pose();root,rq=self.robot.get_world_pose()
        yaw=float(Rotation.from_quat(rq[[1,2,3,0]]).as_euler('xyz')[2])
        rot=Rotation.from_quat(q[[1,2,3,0]])*self.source_rotation.inv()
        upright=float(rot.apply([0,0,1])[2])
        self.bad_tilt_steps=self.bad_tilt_steps+1 if upright<.7 else 0
        if self.bad_tilt_steps>=6:raise RuntimeError('Offline carry data-quality guard: upright below .7 for six consecutive command samples (~0.1 sim s)')
        goal=self.receiver.copy();goal[0]-=.04
        delta=goal-pos
        if not self.options.get('carry_contact_release',False) and step>=150 and abs(delta[0])<.06 and abs(delta[1])<.07 and upright>=.9:
            self.release=UprightReleaseTeacher(self.stage,self.robot,self.product,self.controller,
                self.action,self.receiver,self.source_rotation,self.variant,self.emit,self.options)
            self.release_start=step
            self.emit('offline_carry_reached_receiver',step=step,position=pos.tolist(),upright=upright)
            return self.release.action_at(0)
        # Recover orientation gradually while preserving the commanded grasp.
        alpha=min(1.,(step+1)/200.);alpha=.5-.5*np.cos(np.pi*alpha)
        desired_rotation=(Rotation.from_euler('z',yaw-self.initial_yaw)*
            Rotation.from_rotvec(alpha*self.upright_delta)*self.initial_rotation)
        lift_alpha=np.clip((step-50)/150.,0.,1.);lift_alpha=.5-.5*np.cos(np.pi*lift_alpha)
        squeeze_alpha=min(1.,(step+1)/50.);squeeze_alpha=.5-.5*np.cos(np.pi*squeeze_alpha)
        center=root+Rotation.from_euler('z',yaw).apply(self.root_offset);center[2]=self.height+self.lift_m*lift_alpha
        errors=[];physical_errors=[]
        measured=self.robot._articulation_view._physics_view.get_link_transforms()[0,self.ik.palms,:3]
        for k,indices in enumerate(self.ik.indices):
            physical_target=center+desired_rotation.apply(self.hand_offsets[k])
            tracking_error=physical_target-measured[k];physical_errors.append(float(np.linalg.norm(tracking_error)))
            offset=self.hand_offsets[k]+(-1 if k==0 else 1)*self.squeeze_axis*self.preload_m*squeeze_alpha
            target=center+desired_rotation.apply(offset)
            orientation=desired_rotation*self.hand_rotations[k]
            if self.measured_feedback:
                # Integrate actual tracking error, excluding the intentional
                # contact preload. The initial bias preserves existing PD load.
                correction=np.sign(tracking_error)*np.maximum(np.abs(tracking_error)-.003,0.)
                self.position_bias[k]+=.04*correction
                self.position_bias[k]=self.initial_position_bias[k]+np.clip(
                    self.position_bias[k]-self.initial_position_bias[k],-.08,.08)
                target+=self.position_bias[k];orientation=orientation*self.rotation_bias[k]
            angles,error=self.ik.solve(k,target,orientation,orientation_weight=.08)
            self.action[indices]+=np.clip(angles-self.action[indices],-.015,.015);errors.append(error)
        local=Rotation.from_euler('z',-yaw).apply(delta)
        heading=np.arctan2(delta[1],delta[0]);yaw_error=np.arctan2(np.sin(heading-yaw),np.cos(heading-yaw))
        ramp=min(1.,max(0.,(step-self.navigation_start)/150.))
        self.action[43]=ramp*np.clip(.65*local[0],0.,.22)
        self.action[44]=ramp*np.clip(.65*local[1],-.10,.10)
        self.action[45]=ramp*np.clip(.6*yaw_error,-.25,.08)
        if max(errors)>.06:self.action[43:46]=0.
        cargo_error=float(np.linalg.norm(pos-center))
        lift_ready=bool(pos[2]>=self.height+self.lift_m-.025 and max(physical_errors)<.035 and cargo_error<.07 and upright>=.9)
        if self.measured_feedback:
            if not lift_ready:self.action[43:46]=0.
            if np.linalg.norm(self.action[43:46])>.01:self.navigation_started=True
            if step>=500 and not self.navigation_started:
                raise RuntimeError('Offline actual grasp/lift not achieved within 10 sim seconds; no empty-hand navigation')
            if self.navigation_started and cargo_error>.18:
                raise RuntimeError('Offline cargo tracking lost; stop collection rather than walking without the carton')
        if np.any(self.action<self.lower-1e-6) or np.any(self.action>self.upper+1e-6):
            raise RuntimeError('Early carry action is outside unchanged model action bounds')
        if step%25==0:self.emit('offline_carry_teacher_step',step=step,position=pos.tolist(),
            upright=upright,ik_errors_m=errors,navigation=self.action[43:46].tolist(),
            desired_center=center.tolist(),physical_palm_errors_m=physical_errors,
            position_bias_m=self.position_bias.tolist(),cargo_tracking_error_m=cargo_error,
            lift_ready=lift_ready,autonomous_policy=False)
        return self.action.copy()
