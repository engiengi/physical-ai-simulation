"""Opt-in offline teacher: geometry-aware lowering with measured tilt feedback.

Only Homie's ordinary action targets are written. Object poses and contacts are
privileged expert inputs; neither is passed to the learned student policy.
"""
import numpy as np
from scipy.spatial.transform import Rotation

from experiments.g1_support_release_teacher import SupportReleaseTeacher
from factory.g1_diverse_demo_contract import checked_size


class FeedbackSupportReleaseTeacher(SupportReleaseTeacher):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.options = args[9]
        self.size = checked_size(self.options['carton_size_m'])
        self.goal[2] = self.receiver[2] + self.size[2]/2 + .005
        self.lower_clock = 0
        self.lower_duration = int(self.options.get('release_lower_actions',250))
        if not 250<=self.lower_duration<=300:raise ValueError('Lowering duration must stay within 5–6 seconds')
        self.workspace_forward_shift = 0.
        self.reach_crouch_correction = 0.
        self.max_reach_crouch = min(.04,max(0.,self.goal_height-self.lower[46]))
        self.original_root_goal = self.root_goal.copy()
        self.feedback_gain = float(self.options.get('release_tilt_feedback_gain', .25))
        self.emit('geometry_aware_release', carton_size_m=self.size.tolist(),
                  target_center_z_m=float(self.goal[2]), tilt_feedback_gain=self.feedback_gain,
                  action_interface='unchanged Homie 50D', runtime_object_pose_writes=False)

    def action_at(self, step):
        pos, q = self.product.get_world_pose()
        actual = Rotation.from_quat(q[[1, 2, 3, 0]])
        upright = float((actual*self.source_rotation.inv()).apply([0, 0, 1])[2])
        contact = self.contacts.measure(str(self.product.prim_path))
        supported = '/World/SharedInfeed/Floor' in contact['active_environment_colliders']
        speed = float(np.linalg.norm(self.product.get_linear_velocity()))
        self.support_steps = self.support_steps+1 if supported and upright >= .97 and speed < .08 else 0
        errors = []
        if self.release_start is None:
            blend = .5-.5*np.cos(np.pi*min(1., (step+1)/200.))
            planned = Rotation.from_rotvec(blend*self.rotation_delta)*self.initial
            error = (planned*actual.inv()).as_rotvec()
            length = np.linalg.norm(error)
            correction = error * min(1., np.deg2rad(6.)/max(length, 1e-9)) * self.feedback_gain
            rotation = Rotation.from_rotvec(correction)*planned
            center = self.start.copy()
            center[:2] = (1-blend)*self.start[:2]+blend*self.goal[:2]
            # Pause downward progression while restoring an unstable carried box.
            if step >= 250 and upright >= np.cos(np.deg2rad(18.)):
                self.lower_clock += 1
            lower_blend = .5-.5*np.cos(np.pi*min(1., self.lower_clock/self.lower_duration))
            center[2] = (1-lower_blend)*self.start[2]+lower_blend*self.goal[2]
            # Crouching must continue when hand lowering pauses. Freezing both
            # left an unreachable palm target and a tilted box at a fixed height.
            body_blend = .5-.5*np.cos(np.pi*np.clip((step-250)/self.lower_duration,0.,1.))
            planned_height = (1-body_blend)*self.initial_height+body_blend*self.goal_height
            self.action[46] = max(self.lower[46],planned_height-self.reach_crouch_correction)
            if self.lower_clock >= self.lower_duration and upright >= .95 and not supported:
                self.lowering = min(.06, self.lowering+.00035)
            center[2] -= self.lowering
            vertical_residuals=[]
            for k, indices in enumerate(self.ik.indices):
                target = center+rotation.apply(self.offsets[k])
                angles, residual = self.ik.solve(k, target, rotation*self.rotations[k], orientation_weight=.08)
                self.action[indices] += np.clip(angles-self.action[indices], -.015, .015)
                errors.append(residual)
                vertical_residuals.append(float(self.ik.forward(k,angles)[2,3]-target[2]))
            if step>=250 and max(vertical_residuals)>.01:
                self.reach_crouch_correction=min(self.max_reach_crouch,self.reach_crouch_correction+.0004)
                self.action[46]=max(self.lower[46],planned_height-self.reach_crouch_correction)
            if step>=250 and max(errors)>.02 and not supported:
                self.workspace_forward_shift=min(.04,self.workspace_forward_shift+.0002)
            forward=Rotation.from_euler('z',self.root_yaw).apply([1.,0.,0.])
            self.root_goal=self.original_root_goal+forward*self.workspace_forward_shift
            root, rq = self.robot.get_world_pose()
            yaw = float(Rotation.from_quat(rq[[1,2,3,0]]).as_euler('xyz')[2])
            local = Rotation.from_euler('z', -yaw).apply(self.root_goal-root)
            self.action[43:45] = min(1., (step+1)/100.) * np.clip(.6*local[:2], -.10, .10)
            yaw_error = np.arctan2(np.sin(self.root_yaw-yaw), np.cos(self.root_yaw-yaw))
            self.action[45] = np.clip(.6*yaw_error, -.15, .15)
            self.action[43:46] = np.clip(self.action[43:46], self.lower[43:46], self.upper[43:46])
            if supported:
                self.action[43:46] = 0.
            if self.support_steps >= 15:
                self.release_start = step
                self.release_from = self.action.copy()
                self.release_targets = self.action.copy()
                # Preserve the user's reviewed withdrawal until contact-aware
                # Cartesian withdrawal has its own physical validation.
                left = self.robot.dof_names.index('left_shoulder_roll_joint')
                right = self.robot.dof_names.index('right_shoulder_roll_joint')
                self.release_targets[left] = self.upper[left]-.02
                self.release_targets[right] = self.lower[right]+.02
                self.emit('offline_verified_support_release', step=step, upright=upright, speed=speed, contact=contact)
        else:
            self.action[43:46] = 0.
            blend = .5-.5*np.cos(np.pi*min(1., (step-self.release_start+1)/150.))
            for indices in self.ik.indices:
                self.action[indices] = (1-blend)*self.release_from[indices]+blend*self.release_targets[indices]
        if np.any(self.action < self.lower-1e-6) or np.any(self.action > self.upper+1e-6):
            raise RuntimeError('Feedback release exceeded original action contract')
        if step % 5 == 0:
            self.emit('feedback_support_release_step', step=step, upright=upright, supported=supported,
                      support_steps=self.support_steps, release_start=self.release_start,
                      lower_clock=self.lower_clock, extra_lowering=self.lowering, ik_errors_m=errors,
                      workspace_forward_shift_m=self.workspace_forward_shift,
                      reach_crouch_correction_m=self.reach_crouch_correction)
        return self.action.copy()
