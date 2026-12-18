"""Review-only change to carrying direction. Grasp and release are preserved."""
import numpy as np
from scipy.spatial.transform import Rotation

from experiments.g1_review_grasp_settle import ReviewGraspSettleTeacher
from experiments.g1_review_teacher import ReviewCarryTeacher
from experiments.g1_forward_navigation import ForwardNavigation
from experiments.g1_continuous_navigation import ContinuousNavigation
from experiments.g1_support_release_teacher import SupportReleaseTeacher
from factory.demo_quality import carry_release_ready


class ForwardCarryTeacher(ReviewGraspSettleTeacher):
    def __init__(self,*args,**kwargs):
        continuous=bool(args[9].get('review_continuous_turn',False))
        if continuous:
            # The original prefix has already established a lifted bilateral
            # grasp and is turning. Preserve its velocity without static settle.
            ReviewCarryTeacher.__init__(self,*args,**kwargs)
        else:
            super().__init__(*args,**kwargs)
        self.compensate_drift=bool(self.options.get('review_lateral_drift_compensation',False))
        self.center_receiver=bool(self.options.get('review_center_receiver',False))
        self.receiver_x_window=float(self.options.get('review_receiver_x_window_m',.08))
        if not .08<=self.receiver_x_window<=.12:raise ValueError('Receiving handover window outside reviewed area')
        self.navigator=ForwardNavigation(self.compensate_drift)
        from factory.g1_diverse_demo_contract import ArrivalLatch
        self.arrival_latch = ArrivalLatch()
        if continuous:
            self.navigator=ContinuousNavigation(args[4][43:46],
                float(self.options.get('review_forward_speed',.24)))
            self.phase='transport'
            self.action[43:46]=self.navigator.command
            self.emit('continuous_carry_handoff',initial_command=self.navigator.command.tolist(),
                static_settle=False,forward_speed_command_limit=self.navigator.forward_speed,
                moving_grasp_guard='bilateral, upright and relative grasp drift checked every action',
                physical_success_gate_unchanged=True)
        self.emit('forward_carry_contract',
            transport=('continuous recorded-turn handoff, blend into faster forward walking'
                       if continuous else 'turn toward receiver, then forward-only walking'),
            lateral_transport='actual sideways velocity feedback' if self.compensate_drift else 'zero command',
            center_receiver_before_release=self.center_receiver,grasp_and_release_unchanged=True,
            homie_unchanged=True,object_state_writes=False,attachments=False)

    def action_at(self,step):
        if self.phase=='settle_grasp':
            return super().action_at(step)
        if self.release is not None:
            self.action=self.release.action_at(step-self.release_start)
            return self.action.copy()
        pos,q=self.product.get_world_pose();root,rq=self.robot.get_world_pose()
        yaw=float(Rotation.from_quat(rq[[1,2,3,0]]).as_euler('xyz')[2])
        upright=float((Rotation.from_quat(q[[1,2,3,0]])*
                       self.source_rotation.inv()).apply([0,0,1])[2])
        contact=self.contacts.measure(str(self.product.prim_path))
        held=all(any('/'+side+'_hand_' in n for n in contact['active_robot_colliders'])
                 for side in ('left','right'))
        speed=float(np.linalg.norm(self.product.get_linear_velocity()))
        drift=float(np.linalg.norm(Rotation.from_euler('z',-yaw).apply(pos-root)-self.root_offset))
        self.lost_steps=0 if held else self.lost_steps+1
        if self.lost_steps>=5 or upright<.9 or drift>.12:
            raise RuntimeError('Forward carry lost grasp/pose; candidate rejected')
        reached=carry_release_ready(pos-self.receiver,upright,contact)
        if self.center_receiver:
            reached=reached and abs(pos[0]-self.receiver[0])<self.receiver_x_window and abs(pos[1]-self.receiver[1])<.10
        self.reached_steps=self.reached_steps+1 if reached else 0
        stopping = self.reached_steps >= 10
        if self.options.get('review_diverse_teacher', False):
            stopping = self.arrival_latch.update(reached)
        if stopping:
            self.phase='stop_before_release'
            self.navigator.command+=np.clip(-self.navigator.command,-.002,.002)
            self.action=self.grasp.copy();self.action[43:46]=self.navigator.command
            if np.linalg.norm(self.navigator.command)<.003 and speed<.08:
                release_class = SupportReleaseTeacher
                if self.options.get('review_diverse_teacher', False):
                    from experiments.g1_feedback_support_release import FeedbackSupportReleaseTeacher
                    release_class = FeedbackSupportReleaseTeacher
                self.release=release_class(self.stage,self.robot,self.product,self.controller,
                    self.action,self.receiver,self.source_rotation,self.variant,self.emit,self.options,
                    contacts=self.contacts)
                self.release_start=step;self.phase='release';self.phase_start=step
                self.emit('clean_teacher_phase',step=step,phase=self.phase)
                self.action=self.release.action_at(0)
            return self.action.copy()
        self.phase='transport';self.action=self.grasp.copy()
        velocity=np.asarray(self.robot.get_linear_velocity())
        body_velocity=Rotation.from_euler('z',-yaw).apply(velocity)
        nav,metrics=self.navigator.update(root[:2],yaw,pos[:2],self.receiver[:2],
                                          ready=held and upright>=.97,body_velocity=body_velocity)
        self.action[43:46]=np.clip(nav,self.lower[43:46],self.upper[43:46])
        if step%5==0:
            self.emit('forward_navigation_sample',step=step,**metrics,
                body_velocity_m_s=body_velocity.tolist(),command=nav.tolist(),
                upright=upright,bilateral=held,grasp_drift_m=drift)
        if np.any(self.action<self.lower-1e-6) or np.any(self.action>self.upper+1e-6):
            raise RuntimeError('Forward carry exceeded original action bounds')
        return self.action.copy()
