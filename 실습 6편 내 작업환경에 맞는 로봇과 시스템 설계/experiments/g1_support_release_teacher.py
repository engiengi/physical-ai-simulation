"""OFFLINE only: upright, lower onto real support, then separate both arms.

Reads actual rigid-body state and contacts. Writes only the original 50D action
to Homie. Never attaches, teleports, resets, or directly drives the carton.
"""
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from factory.g1_arm_kinematics import G1ArmKinematics


class SupportReleaseTeacher:
    def __init__(self, stage, robot, product, controller, last_action, receiver,
                 source_rotation, variant, emit, options, *, contacts):
        self.robot=robot;self.product=product;self.receiver=np.asarray(receiver)
        self.source_rotation=source_rotation;self.variant=variant;self.emit=emit;self.contacts=contacts
        self.ik=G1ArmKinematics(stage,robot,emit)
        self.action=np.asarray(last_action).copy();self.action[43:46]=0.;self.action[47:50]=0.
        contract=json.loads(Path('/factory/configs/g1_original_action_bounds.json').read_text())
        self.lower=np.array([-np.inf if x is None else x for x in contract['minimum']])
        self.upper=np.array([np.inf if x is None else x for x in contract['maximum']])
        for indices in self.ik.indices:
            self.ik.bounds[indices,0]=np.maximum(self.ik.bounds[indices,0],self.lower[indices])
            self.ik.bounds[indices,1]=np.minimum(self.ik.bounds[indices,1],self.upper[indices])
        pos,q=product.get_world_pose();self.start=np.array(pos)
        self.initial=Rotation.from_quat(q[[1,2,3,0]])
        relative=self.initial*source_rotation.inv()
        self.goal_rotation=Rotation.from_euler('z',relative.as_euler('xyz')[2])*source_rotation
        self.rotation_delta=(self.goal_rotation*self.initial.inv()).as_rotvec()
        self.offsets=[];self.rotations=[]
        for k,indices in enumerate(self.ik.indices):
            fk=self.ik.forward(k,self.action[indices]);self.ik.last[k]=self.action[indices].copy()
            self.offsets.append(self.initial.inv().apply(fk[:3,3]-pos))
            self.rotations.append(self.initial.inv()*Rotation.from_matrix(fk[:3,:3]))
        self.goal=self.start.copy()
        self.goal[:2]=self.receiver[:2]+np.clip(pos[:2]-self.receiver[:2],-.10,.10)
        initial_root,initial_q=robot.get_world_pose()
        self.root_goal=np.asarray(initial_root).copy();self.root_goal[:2]+=self.goal[:2]-self.start[:2]
        self.root_yaw=float(Rotation.from_quat(initial_q[[1,2,3,0]]).as_euler('xyz')[2])
        # Carton half-height is .1 m. Target measured receiving floor, not a
        # limited displacement from the incoming (possibly high) carry pose.
        self.goal[2]=self.receiver[2]+.105
        self.initial_height=float(self.action[46])
        self.goal_height=max(float(self.lower[46]),min(self.initial_height,float(options.get('crouch_height_m',.68))))
        self.lowering=0.;self.support_steps=0;self.release_start=None
        self.release_targets=None;self.release_from=None
        self.emit('offline_support_release_start',position=pos.tolist(),upright=float(relative.apply([0,0,1])[2]),
                  preserved_commanded_preload=True,actual_support_required=True,object_pose_writes=False,
                  original_action_bounds=True,autonomous_policy=False)

    def action_at(self,step):
        pos,q=self.product.get_world_pose()
        upright=float((Rotation.from_quat(q[[1,2,3,0]])*self.source_rotation.inv()).apply([0,0,1])[2])
        contact=self.contacts.measure(str(self.product.prim_path))
        supported='/World/SharedInfeed/Floor' in contact['active_environment_colliders']
        speed=float(np.linalg.norm(self.product.get_linear_velocity()))
        # Do not spread palms over unsupported or badly tilted cartons.
        self.support_steps=self.support_steps+1 if supported and upright>=.9 and speed<.04 else 0
        if self.release_start is None:
            blend=.5-.5*np.cos(np.pi*min(1.,(step+1)/200.))
            rotation=Rotation.from_rotvec(blend*self.rotation_delta)*self.initial
            center=self.start.copy();center[:2]=(1-blend)*self.start[:2]+blend*self.goal[:2]
            lower_blend=.5-.5*np.cos(np.pi*np.clip((step-250)/300.,0.,1.))
            center[2]=(1-lower_blend)*self.start[2]+lower_blend*self.goal[2]
            self.action[46]=(1-lower_blend)*self.initial_height+lower_blend*self.goal_height
            if step>=550 and upright>=.85 and not supported:self.lowering=min(.10,self.lowering+.0007)
            center[2]-=self.lowering
            errors=[]
            for k,indices in enumerate(self.ik.indices):
                target=center+rotation.apply(self.offsets[k])
                angles,error=self.ik.solve(k,target,rotation*self.rotations[k],orientation_weight=.08)
                self.action[indices]+=np.clip(angles-self.action[indices],-.015,.015);errors.append(error)
            root,rq=self.robot.get_world_pose()
            yaw=float(Rotation.from_quat(rq[[1,2,3,0]]).as_euler('xyz')[2])
            local=Rotation.from_euler('z',-yaw).apply(self.root_goal-root)
            ramp=min(1.,(step+1)/100.)
            self.action[43:45]=ramp*np.clip(.6*local[:2],-.10,.10)
            yaw_error=np.arctan2(np.sin(self.root_yaw-yaw),np.cos(self.root_yaw-yaw))
            self.action[45]=np.clip(.6*yaw_error,-.15,.15)
            self.action[43:46]=np.clip(self.action[43:46],self.lower[43:46],self.upper[43:46])
            if supported:self.action[43:46]=0.
            if self.support_steps>=15:
                self.release_start=step;self.release_from=self.action.copy();self.release_targets=self.action.copy()
                left=self.robot.dof_names.index('left_shoulder_roll_joint')
                right=self.robot.dof_names.index('right_shoulder_roll_joint')
                self.release_targets[left]=self.upper[left]-.02;self.release_targets[right]=self.lower[right]+.02
                self.emit('offline_verified_support_release',step=step,upright=upright,speed=speed,contact=contact)
        else:
            self.action[43:46]=0.
            blend=.5-.5*np.cos(np.pi*min(1.,(step-self.release_start+1)/150.))
            for indices in self.ik.indices:
                self.action[indices]=(1-blend)*self.release_from[indices]+blend*self.release_targets[indices]
            errors=[]
        if np.any(self.action<self.lower-1e-6) or np.any(self.action>self.upper+1e-6):
            raise RuntimeError('Teacher exceeded original action normalization bounds')
        if step%25==0:self.emit('offline_support_release_step',step=step,upright=upright,
            supported=supported,support_steps=self.support_steps,release_start=self.release_start,
            lowering=self.lowering,ik_errors_m=errors,position=pos.tolist())
        return self.action.copy()
