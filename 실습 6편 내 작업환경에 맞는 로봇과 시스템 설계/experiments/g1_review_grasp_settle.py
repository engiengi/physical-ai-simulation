"""Review-only grasp settling; unchanged contact and success criteria.

Compare more settling time with a small, smooth shoulder preload. Both changes
are ordinary 50D target commands, not object/physics modifications.
"""
import numpy as np
from scipy.spatial.transform import Rotation
from experiments.g1_review_teacher import ReviewCarryTeacher
from experiments.g1_clean_teacher import smooth


class ReviewGraspSettleTeacher(ReviewCarryTeacher):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.settle_seconds = float(self.options.get('review_settle_seconds',6.))
        self.preload_roll = float(self.options.get('review_preload_roll_rad',0.))
        if not 3. <= self.settle_seconds <= 8. or not 0. <= self.preload_roll <= .04:
            raise ValueError('Grasp settling options outside bounded review range')
        self.initial_grasp = self.grasp.copy()
        self.emit('review_grasp_settle_contract',max_settle_seconds=self.settle_seconds,
                  shoulder_preload_rad=self.preload_roll,
                  readiness='unchanged: bilateral, upright>=.97, speed<.08, angular speed<.3 for .5s',
                  delivery_success_gate_unchanged=True)

    def action_at(self,step):
        if self.phase != 'settle_grasp':
            return super().action_at(step)
        pos,q=self.product.get_world_pose();root,rq=self.robot.get_world_pose()
        rot=Rotation.from_quat(q[[1,2,3,0]])
        yaw=Rotation.from_quat(rq[[1,2,3,0]]).as_euler('xyz')[2]
        upright=float((rot*self.source_rotation.inv()).apply([0,0,1])[2])
        c=self.contacts.measure(str(self.product.prim_path))
        held=all(any('/'+side+'_hand_' in n for n in c['active_robot_colliders'])for side in ('left','right'))
        speed=float(np.linalg.norm(self.product.get_linear_velocity()))
        angular=float(np.linalg.norm(self.product.get_angular_velocity()))
        drift=float(np.linalg.norm(Rotation.from_euler('z',-yaw).apply(pos-root)-self.root_offset))
        self.lost_steps=0 if held else self.lost_steps+1
        if self.lost_steps>=5 or upright<.9 or drift>.12:
            raise RuntimeError('Review settling lost grasp/pose; candidate rejected')
        for side,sign in [('left',-1),('right',1)]:
            i=self.robot.dof_names.index(side+'_shoulder_roll_joint')
            self.grasp[i]=np.clip(self.initial_grasp[i]+sign*self.preload_roll*smooth(step/100.),self.lower[i],self.upper[i])
        self.action=self.grasp.copy();self.action[43:46]=0.
        ready=held and upright>=.97 and speed<.08 and angular<.3
        self.stable_steps=self.stable_steps+1 if ready else 0
        if self.stable_steps>=25:
            self.phase='transport';self.phase_start=step
            self.emit('clean_teacher_phase',step=step,phase=self.phase)
        elif step>=round(self.settle_seconds*50):
            raise RuntimeError(f'Review grasp did not settle within {self.settle_seconds:g} seconds')
        if step%5==0:
            self.emit('clean_teacher_sample',step=step,phase=self.phase,upright=upright,
                      speed_m_s=speed,angular_speed_rad_s=angular,grasp_drift_m=drift,
                      bilateral=held,receiver_distance_xy_m=float(np.linalg.norm((self.receiver-pos)[:2])),
                      ready_consecutive_steps=self.stable_steps)
        return self.action.copy()
