"""Offline IK constrained to the deployed GR00T action representation.

Relax palm orientation to permit lowering and separation without the large
shoulder/wrist branch rotations found by unconstrained six-dimensional IK.
This class is used for data collection only, never policy evaluation.
"""
import json
from pathlib import Path
import numpy as np
from factory.g1_offline_release_teacher import ReleaseTeacher as UnconstrainedTeacher


class ReleaseTeacher(UnconstrainedTeacher):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        contract=json.loads(Path('/factory/configs/g1_original_action_bounds.json').read_text())
        self.lower=np.array([-np.inf if x is None else x for x in contract['minimum']])
        self.upper=np.array([np.inf if x is None else x for x in contract['maximum']])
        for indices in self.ik.indices:
            self.ik.bounds[indices,0]=np.maximum(self.ik.bounds[indices,0],self.lower[indices])
            self.ik.bounds[indices,1]=np.minimum(self.ik.bounds[indices,1],self.upper[indices])
        solve=self.ik.solve
        self.ik.solve=lambda k,position,rotation,**unused:solve(k,position,rotation,orientation_weight=.01)
        self.release_goal=None
        self.release_joint_start=None
        options=args[-1] if args else kwargs['options']
        self.initial_height=float(self.action[46]);self.crouch_height=float(options.get('crouch_height_m',self.initial_height))
        self.emit('offline_constrained_ik_contract',action_statistics_sha256=contract['statistics_sha256'],
                  orientation_weight=.01,original_normalization_unchanged=True,
                  initial_height=self.initial_height,target_height=self.crouch_height,
                  object_attachments=False,autonomous_policy=False)

    def action_at(self,step):
        progress=np.clip((step+1)/self.lower_steps,0,1)
        blend=.5-.5*np.cos(np.pi*progress)
        self.action[46]=(1-blend)*self.initial_height+blend*self.crouch_height
        if self.release_start is None:super().action_at(step)
        if self.release_start is not None:
            if self.release_joint_start is None:
                self.release_joint_start=self.action.copy()
                self.release_goal=self.action.copy()
                left=self.robot.dof_names.index('left_shoulder_roll_joint')
                right=self.robot.dof_names.index('right_shoulder_roll_joint')
                self.release_goal[left]=self.upper[left]-.02
                self.release_goal[right]=self.lower[right]+.02
                self.emit('offline_release_posture_started',step=step,
                          target_shoulder_roll=[float(self.release_goal[left]),float(self.release_goal[right])],
                          floor_height_reached=True,control='offline shoulder separation within original action bounds; other arm joints remain at lowered targets',
                          autonomous_policy=False)
            alpha=np.clip((step-self.release_start+1)/100.,0,1)
            alpha=.5-.5*np.cos(np.pi*alpha)
            for indices in self.ik.indices:
                self.action[indices]=(1-alpha)*self.release_joint_start[indices]+alpha*self.release_goal[indices]
            if step%25==0:self.emit('offline_joint_release_step',step=step,interpolation_fraction=float(alpha))
        action=self.action.copy()
        if np.any(action<self.lower-1e-6) or np.any(action>self.upper+1e-6):
            raise RuntimeError('Constrained IK produced an unrepresentable action')
        return action
