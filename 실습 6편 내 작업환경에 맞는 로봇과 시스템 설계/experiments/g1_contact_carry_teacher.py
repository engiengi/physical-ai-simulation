"""OFFLINE contact-gated transport teacher. No deployment fallback or object writes.

Retains the existing grasp, regulates measured palm tracking, keeps the initial
heading during lateral/forward transport, and waits for real floor support
before release. Only the original 50D command enters the unchanged Homie stack.
"""
import numpy as np
from scipy.spatial.transform import Rotation
from experiments.g1_carry_correction_teacher import CarryTeacher
from experiments.g1_support_release_teacher import SupportReleaseTeacher
from factory.demo_quality import carry_release_ready


class ContactCarryTeacher(CarryTeacher):
    def __init__(self, *args, contacts, **kwargs):
        super().__init__(*args, **kwargs)
        self.options = dict(self.options, carry_contact_release=True)
        if not self.measured_feedback:
            raise ValueError('Contact transport requires measured palm feedback')
        self.contacts = contacts
        self.lost_steps = 0
        self.reached_steps = 0
        self.previous_navigation = np.zeros(3)
        self.posture_hold = self.options.get('carry_control_mode') == 'posture_hold'
        self.grasp_target = self.action.copy()
        self.squeeze_roll = float(self.options.get('carry_squeeze_roll_rad',0.))
        self.navigation_integral = np.zeros(2)
        self.cargo_navigation_pi = bool(self.options.get('carry_cargo_navigation_pi', False))
        self.progress_position = np.asarray(self.product.get_world_pose()[0]).copy()
        self.progress_step = 0
        if not 0 <= self.squeeze_roll <= .05:
            raise ValueError('Offline squeeze must stay within 0.05 rad per shoulder')
        if self.options.get('carry_control_mode', 'measured_ik') not in ('measured_ik','posture_hold'):
            raise ValueError('Unknown offline carry control mode')
        self.emit('offline_contact_transport_contract', fixed_initial_heading=True,
                  release_handoff='verified support-lowering workspace with upright >= .94 for five samples',
                  physical_contact_monitor=True, release_requires_floor_support=True,
                  learner_observation_unchanged=True, object_pose_writes=False,
                  extra_shoulder_preload_rad=self.squeeze_roll,
                  navigation_feedback='actual carton PI' if self.cargo_navigation_pi else 'initial grasp offset P',
                  transport_control='fixed grasp joint targets' if self.posture_hold else 'measured palm IK')

    def action_at(self, step):
        if self.release is not None:
            return self.release.action_at(step-self.release_start)
        pos, q = self.product.get_world_pose()
        upright = float((Rotation.from_quat(q[[1,2,3,0]]) *
                         self.source_rotation.inv()).apply([0,0,1])[2])
        active = self.contacts.measure(str(self.product.prim_path))
        hands = active['active_robot_colliders']
        held = all(any('/'+side+'_hand_' in name for name in hands)
                   for side in ('left', 'right'))
        self.lost_steps = 0 if held else self.lost_steps + 1
        if self.lost_steps >= 15:
            raise RuntimeError('Offline teacher lost bilateral contact for 0.3 sim seconds')
        delta = self.receiver - pos
        reached = carry_release_ready(-delta, upright, active)
        self.reached_steps = self.reached_steps + 1 if reached and held else 0
        if self.reached_steps >= 5:
            self.release = SupportReleaseTeacher(
                self.stage, self.robot, self.product, self.controller, self.action,
                self.receiver, self.source_rotation, self.variant, self.emit,
                self.options, contacts=self.contacts)
            self.release_start = step
            self.emit('offline_contact_transport_reached', step=step,
                      position=pos.tolist(), upright=upright)
            return self.release.action_at(0)
        # The contact-aware release above exclusively owns that transition.
        if self.posture_hold:
            preload = (.5-.5*np.cos(np.pi*min(1.,(step+1)/100.)))*self.squeeze_roll
            for side, sign in [('left',-1),('right',1)]:
                index=self.robot.dof_names.index(side+'_shoulder_roll_joint')
                self.action[index]=np.clip(self.grasp_target[index]+sign*preload,
                                           self.lower[index],self.upper[index])
            action=self.action.copy()
        else:
            action=super().action_at(step)
        root, rq = self.robot.get_world_pose()
        yaw = float(Rotation.from_quat(rq[[1,2,3,0]]).as_euler('xyz')[2])
        # Keep the box/arms facing their initial direction; use Homie's
        # lateral velocity instead of rotating a loaded grasp toward the goal.
        desired_root = self.receiver - Rotation.from_euler('z', self.initial_yaw).apply(self.root_offset)
        local = Rotation.from_euler('z', -yaw).apply(desired_root-root)
        yaw_error = np.arctan2(np.sin(self.initial_yaw-yaw), np.cos(self.initial_yaw-yaw))
        desired = np.array([np.clip(.45*local[0], 0., .15),
                            np.clip(.45*local[1], -.08, .08),
                            np.clip(.5*yaw_error, -.10, .08)])
        if self.cargo_navigation_pi:
            # Actual carton feedback compensates loaded-walking steady-state
            # error and small grasp slip; only bounded velocity targets change.
            from experiments.g1_carry_navigation import cargo_velocity
            error = Rotation.from_euler('z', -yaw).apply(self.receiver-pos)[:2]
            ready = held and upright >= .93 and step >= self.navigation_start
            desired[:2], self.navigation_integral = cargo_velocity(
                error, self.navigation_integral, ready=ready)
        # Parent guard already checks lift/palm tracking before moving.
        if (not self.posture_hold and np.linalg.norm(action[43:46]) < 1e-8) or not held or upright < .93 or step < self.navigation_start:
            desired[:] = 0.
        if self.posture_hold:
            expected = root + Rotation.from_euler('z', yaw).apply(self.root_offset)
            drift = float(np.linalg.norm(pos-expected))
            if drift > .16:
                raise RuntimeError('Offline posture-hold cargo drift exceeds 16 cm')
        self.previous_navigation += np.clip(desired-self.previous_navigation, -.002, .002)
        self.action[43:46] = np.clip(self.previous_navigation, self.lower[43:46], self.upper[43:46])
        if self.options.get('carry_require_clear_workspace',False):
            # Watch actual cargo progress, not the parent's provisional command
            # which can be suppressed by the contact-aware controller below it.
            if np.linalg.norm(pos[:2]-self.progress_position[:2])>=.025:
                self.progress_position=pos.copy();self.progress_step=step
            if step>=self.navigation_start+500 and step-self.progress_step>=500:
                self.emit('offline_carry_stalled',step=step,position=pos.tolist(),
                          navigation=self.action[43:46].tolist(),upright=upright,
                          bilateral=held,no_progress_steps=step-self.progress_step)
                raise RuntimeError('Offline carry stalled: carton moved less than 2.5 cm in 10 sim seconds')
        if step % 25 == 0:
            self.emit('offline_contact_transport_step', step=step, upright=upright,
                      bilateral=held, position=pos.tolist(),
                      navigation=self.action[43:46].tolist())
        return self.action.copy()
