"""Offline staged demonstrator pilot. Same Homie/actions/physics, no state writes.

Starts from a measured, already lifted grasp. This pilot does NOT establish a
clean lift-from-shelf demonstration, nor autonomous learned-policy success.
"""
import numpy as np
from scipy.spatial.transform import Rotation
from experiments.g1_carry_correction_teacher import CarryTeacher
from experiments.g1_support_release_teacher import SupportReleaseTeacher
from experiments.g1_carry_navigation import cargo_velocity
from factory.demo_quality import carry_release_ready


def smooth(t):
    t=float(np.clip(t,0.,1.));return t*t*t*(10+t*(-15+6*t))


class StagedSupportRelease(SupportReleaseTeacher):
    """Align, lower onto measured support, then Cartesian arm withdrawal."""
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.phase='align';self.phase_start=0;self.navigation=np.zeros(3)
        self.support_lost=0;self.support_confirmed=False
        self.release_positions=None;self.release_rotations=None

    def transition(self,phase,step):
        self.phase=phase;self.phase_start=step
        self.emit('clean_release_phase',phase=phase,release_step=step)

    def action_at(self,step):
        pos,q=self.product.get_world_pose()
        rot=Rotation.from_quat(q[[1,2,3,0]])
        upright=float((rot*self.source_rotation.inv()).apply([0,0,1])[2])
        contact=self.contacts.measure(str(self.product.prim_path))
        supported='/World/SharedInfeed/Floor' in contact['active_environment_colliders']
        speed=float(np.linalg.norm(self.product.get_linear_velocity()))
        self.support_steps=self.support_steps+1 if supported and upright>=.97 and speed<.04 else 0
        if upright<.9:raise RuntimeError('Clean release rejected: carton tilt exceeds safe pilot envelope')
        elapsed=(step-self.phase_start)/50.
        if self.phase=='align' and elapsed>=2.:
            self.transition('lower',step);elapsed=0.
        if self.phase=='lower' and self.support_steps>=15:
            self.support_confirmed=True;self.transition('withdraw',step);elapsed=0.
            self.release_positions=[];self.release_rotations=[]
            for k,idx in enumerate(self.ik.indices):
                fk=self.ik.forward(k,self.action[idx])
                self.release_positions.append(fk[:3,3].copy());self.release_rotations.append(Rotation.from_matrix(fk[:3,:3]))
            axis=self.release_positions[0]-self.release_positions[1];axis[2]=0.
            self.withdraw_axis=axis/max(np.linalg.norm(axis),1e-6)
        if self.phase=='lower' and elapsed>5.:
            raise RuntimeError('Clean release rejected: support not achieved within five seconds')
        if self.phase=='withdraw':
            self.support_lost=0 if supported else self.support_lost+1
            if self.support_lost>=5:raise RuntimeError('Clean release rejected: support lost while withdrawing')
        if step>650:raise RuntimeError('Clean release rejected: phase budget exceeded')
        center=self.start.copy()
        center[:2]=(1-smooth(step/100.))*self.start[:2]+smooth(step/100.)*self.goal[:2]
        rotation=Rotation.from_rotvec(smooth(step/100.)*self.rotation_delta)*self.initial
        if self.phase=='lower':
            blend=smooth(elapsed/3.)
            center[2]=(1-blend)*self.start[2]+blend*self.goal[2]-.04*smooth((elapsed-3.)/1.5)
            self.action[46]=(1-blend)*self.initial_height+blend*self.goal_height
        errors=[]
        for k,idx in enumerate(self.ik.indices):
            if self.phase=='withdraw':
                blend=smooth(elapsed/2.)
                target=self.release_positions[k]+blend*((1 if k==0 else -1)*.10*self.withdraw_axis+np.array([0.,0.,.035]))
                orientation=self.release_rotations[k]
            else:
                target=center+rotation.apply(self.offsets[k]);orientation=rotation*self.rotations[k]
            angles,error=self.ik.solve(k,target,orientation,orientation_weight=.08)
            self.action[idx]+=np.clip(angles-self.action[idx],-.008,.008);errors.append(error)
        root,rq=self.robot.get_world_pose();yaw=Rotation.from_quat(rq[[1,2,3,0]]).as_euler('xyz')[2]
        local=Rotation.from_euler('z',-yaw).apply(self.root_goal-root)
        yaw_error=np.arctan2(np.sin(self.root_yaw-yaw),np.cos(self.root_yaw-yaw))
        desired=np.r_[np.clip(.4*local[:2],-.04,.04),np.clip(.4*yaw_error,-.05,.05)]
        if supported or self.phase=='withdraw':desired[:]=0.
        self.navigation+=np.clip(desired-self.navigation,-.002,.002)
        self.action[43:46]=np.clip(self.navigation,self.lower[43:46],self.upper[43:46])
        if step%5==0:self.emit('clean_release_sample',release_step=step,phase=self.phase,elapsed_in_phase_s=elapsed,
            supported=supported,support_steps=self.support_steps,upright=upright,speed_m_s=speed,ik_errors_m=errors)
        if not np.isfinite(self.action).all() or np.any(self.action<self.lower-1e-6) or np.any(self.action>self.upper+1e-6):
            raise RuntimeError('Clean release action outside original contract')
        return self.action.copy()


class CleanCarryTeacher(CarryTeacher):
    def __init__(self,*args,contacts,**kwargs):
        super().__init__(*args,**kwargs)
        self.contacts=contacts;self.phase='settle_grasp';self.phase_start=0
        self.grasp=self.action.copy();self.previous_navigation=np.zeros(3);self.navigation_integral=np.zeros(2)
        self.stable_steps=0;self.lost_steps=0;self.reached_steps=0
        self.clean_mode=self.options.get('clean_mode','fixed_grasp_legacy_release')
        if self.clean_mode not in ('fixed_grasp_legacy_release','fixed_grasp_staged_release'):raise ValueError('Unknown clean teacher variant')
        self.emit('clean_teacher_contract',mode=self.clean_mode,starting_scope='already lifted grasp',
                  control='fixed grasp joints + measured cargo navigation + unchanged Homie',
                  state_writes=False,attachments=False,training_data_eligible=False)

    def action_at(self,step):
        pos,q=self.product.get_world_pose();root,rq=self.robot.get_world_pose()
        rotation=Rotation.from_quat(q[[1,2,3,0]]);yaw=float(Rotation.from_quat(rq[[1,2,3,0]]).as_euler('xyz')[2])
        upright=float((rotation*self.source_rotation.inv()).apply([0,0,1])[2])
        contact=self.contacts.measure(str(self.product.prim_path));hands=contact['active_robot_colliders']
        held=all(any('/'+side+'_hand_' in n for n in hands)for side in ['left','right'])
        speed=float(np.linalg.norm(self.product.get_linear_velocity()))
        angular_speed=float(np.linalg.norm(self.product.get_angular_velocity()))
        drift=float(np.linalg.norm(Rotation.from_euler('z',-yaw).apply(pos-root)-self.root_offset))
        if step%5==0:self.emit('clean_teacher_sample',step=step,phase=self.phase,upright=upright,
            speed_m_s=speed,angular_speed_rad_s=angular_speed,grasp_drift_m=drift,bilateral=held,
            receiver_distance_xy_m=float(np.linalg.norm((self.receiver-pos)[:2])))
        if self.release is not None:
            self.action=self.release.action_at(step-self.release_start)
            return self.action.copy()
        self.lost_steps=0 if held else self.lost_steps+1
        if self.lost_steps>=5:raise RuntimeError('Clean carry rejected: bilateral contact absent for 0.1 seconds')
        if upright<.9 or drift>.12:raise RuntimeError('Clean carry rejected: tilt or grasp drift')
        if self.phase=='settle_grasp':
            ready=held and upright>=.97 and speed<.08 and angular_speed<.3
            self.stable_steps=self.stable_steps+1 if ready else 0
            self.action=self.grasp.copy();self.action[43:46]=0.
            if self.stable_steps>=25:
                self.phase='transport';self.phase_start=step
                self.emit('clean_teacher_phase',step=step,phase=self.phase)
            elif step>=150:raise RuntimeError('Clean carry rejected: grasp did not settle within three seconds')
            return self.action.copy()
        reached=carry_release_ready(pos-self.receiver,upright,contact)
        self.reached_steps=self.reached_steps+1 if reached else 0
        if self.reached_steps>=10:
            self.phase='stop_before_release';self.previous_navigation+=np.clip(-self.previous_navigation,-.002,.002)
            self.action[43:46]=self.previous_navigation
            if np.linalg.norm(self.previous_navigation)<.003 and speed<.08:
                cls=StagedSupportRelease if self.clean_mode=='fixed_grasp_staged_release'else SupportReleaseTeacher
                self.release=cls(self.stage,self.robot,self.product,self.controller,self.action,self.receiver,
                    self.source_rotation,self.variant,self.emit,self.options,contacts=self.contacts)
                self.release_start=step;self.phase='release';self.phase_start=step
                self.emit('clean_teacher_phase',step=step,phase=self.phase)
                self.action=self.release.action_at(0)
            return self.action.copy()
        self.phase='transport';self.action=self.grasp.copy()
        error=Rotation.from_euler('z',-yaw).apply(self.receiver-pos)[:2]
        desired=np.zeros(3)
        desired[:2],self.navigation_integral=cargo_velocity(error,self.navigation_integral,ready=held and upright>=.97)
        desired[:2]=np.clip(desired[:2],[0.,-.06],[.12,.06])
        yaw_error=np.arctan2(np.sin(self.initial_yaw-yaw),np.cos(self.initial_yaw-yaw))
        desired[2]=np.clip(.5*yaw_error,-.06,.06)
        if not held or upright<.97:desired[:]=0.
        self.previous_navigation+=np.clip(desired-self.previous_navigation,-.0015,.0015)
        self.action[43:46]=np.clip(self.previous_navigation,self.lower[43:46],self.upper[43:46])
        if np.any(self.action<self.lower-1e-6)or np.any(self.action>self.upper+1e-6):raise RuntimeError('Clean carry action outside original contract')
        return self.action.copy()
