"""Whole-episode, human-reviewed demonstrator candidates (no training/export).

The grasp prefix is a recorded command sequence, physically replayed from rest.
Carry/release use measured state feedback through the original Homie contract.
No carton/robot state is overwritten by this demonstrator.
"""
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from experiments.g1_clean_teacher import CleanCarryTeacher
from factory.contact_geometry import StaticContactVerifier


class TeacherContacts:
    def __init__(self, raw, stage, product, emit):
        self.raw = raw
        self.verifier = StaticContactVerifier(stage, str(product.prim_path), emit)
        self.verifier.bind(product)

    def measure(self, path):
        raw = self.raw.measure(path)
        rejected = self.verifier.check(raw['active_environment_colliders'])
        names = {r['other'] for r in rejected}
        return dict(raw, active_environment_colliders=[
            n for n in raw['active_environment_colliders'] if n not in names])


class ReviewCarryTeacher(CleanCarryTeacher):
    """Same verified carry/release; optional bounded navigation smoothing only."""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.smoothing = float(self.options.get('review_navigation_smoothing_s', 0.))
        if not 0. <= self.smoothing <= .5:
            raise ValueError('Navigation filter must be within [0, .5] seconds')
        self.filtered = np.zeros(3)

    def action_at(self, step):
        action = super().action_at(step)
        if self.smoothing and self.phase == 'transport':
            alpha = .02 / (.02 + self.smoothing)
            self.filtered += alpha * (action[43:46] - self.filtered)
            action[43:46] = self.filtered
            self.action = action.copy()
        else:
            self.filtered = action[43:46].copy()
        return action


class ReviewTeacher:
    def __init__(self, config, folder, stage, robot, product, controller,
                 receiver, source_rotation, variant, contacts, emit):
        self.config, self.folder, self.emit = config, folder, emit
        self.robot, self.product, self.source_rotation = robot, product, source_rotation
        source = Path(config['source_trial'])
        original = np.load(source / 'trajectory.npz')['actions']
        self.prefix_length = int(config['prefix_actions'])
        if not 0 < self.prefix_length < len(original):
            raise ValueError('Invalid recorded grasp prefix')
        self.prefix = original[:self.prefix_length].copy()
        bounds = json.loads(Path('/factory/configs/g1_original_action_bounds.json').read_text())
        self.lower = np.array([-np.inf if x is None else x for x in bounds['minimum']])
        self.upper = np.array([np.inf if x is None else x for x in bounds['maximum']])
        if (not np.isfinite(self.prefix).all() or (self.prefix < self.lower-1e-6).any()
                or (self.prefix > self.upper+1e-6).any()):
            raise ValueError('Recorded prefix is outside unchanged action bounds')
        self.contacts = TeacherContacts(contacts, stage, product, emit)
        self.teacher_args = (stage, robot, product, controller, self.prefix[-1],
                             receiver, source_rotation, variant, emit, config['options'])
        self.teacher = None
        self.phase = None
        self.changes = []
        self.samples = []
        emit('review_control_contract', whole_episode_physical_execution=True,
             grasp='recorded command prefix, physically executed from rest',
             carry_release='measured state feedback + unchanged Homie',
             source_variant=config['source_variant'], target_variant=variant,
             object_state_writes_during_episode=False, attachments=False,
             autonomous_policy_success=False, human_review='pending', training_data_eligible=False)

    def set_phase(self, phase, step):
        if phase != self.phase:
            self.phase = phase
            row = dict(phase=phase, step=int(step), video_time_s=1.+step*.02)
            self.changes.append(row)
            self.emit('teacher_review_phase', **row)

    def action(self, step, state):
        pos, q = self.product.get_world_pose()
        contact = self.contacts.measure(str(self.product.prim_path))
        hands = contact['active_robot_colliders']
        bilateral = all(any('/'+side+'_hand_' in n for n in hands)
                        for side in ('left', 'right'))
        upright = float((Rotation.from_quat(q[[1,2,3,0]]) *
                         self.source_rotation.inv()).apply([0,0,1])[2])
        if step < self.prefix_length:
            phase = ('grasp_and_extract' if hands else 'approach')
            action = self.prefix[step].copy()
        else:
            if self.teacher is None:
                # Do not teleport to the old successful grasp or fabricate one.
                if not bilateral or contact['active_environment_colliders'] or upright < .95:
                    raise RuntimeError('Review grasp prefix did not establish an upright, lifted bilateral grasp')
                teacher_class = ReviewCarryTeacher
                if self.config['options'].get('review_settle_seconds'):
                    from experiments.g1_review_grasp_settle import ReviewGraspSettleTeacher
                    teacher_class = ReviewGraspSettleTeacher
                if self.config['options'].get('review_forward_only'):
                    from experiments.g1_forward_carry_teacher import ForwardCarryTeacher
                    teacher_class = ForwardCarryTeacher
                self.teacher = teacher_class(*self.teacher_args, contacts=self.contacts)
                self.emit('review_prefix_handoff', step=step, position=pos.tolist(),
                          quaternion_wxyz=q.tolist(), joint_state=state.tolist(),
                          bilateral=bilateral, upright=upright, contact=contact)
            action = self.teacher.action_at(step-self.prefix_length)
            phase = self.teacher.phase
            if phase=='transport' and hasattr(self.teacher,'navigator'):
                phase=self.teacher.navigator.phase
            if self.teacher.release is not None:
                release = self.teacher.release
                rs = step-self.prefix_length-self.teacher.release_start
                phase = ('withdraw_hands' if release.release_start is not None else
                         'lower_to_receiver' if rs >= 250 else 'align_over_receiver')
        self.set_phase(phase, step)
        if action.shape != (50,) or not np.isfinite(action).all():
            raise ValueError('Invalid review teacher action')
        if (action < self.lower-1e-6).any() or (action > self.upper+1e-6).any():
            raise ValueError('Review teacher exceeded original action bounds')
        if step % 5 == 0:
            root, root_q = self.robot.get_world_pose()
            row = dict(step=step, phase=phase, simulation_action_time_s=step*.02,
                       robot_position=root.tolist(), robot_quaternion_wxyz=root_q.tolist(),
                       robot_velocity_m_s=np.asarray(self.robot.get_linear_velocity()).tolist(),
                       navigation_command=action[43:46].tolist(),
                       carton_position=pos.tolist(), carton_quaternion_wxyz=q.tolist(),
                       upright_cosine=upright, bilateral=bilateral,
                       linear_speed_m_s=float(np.linalg.norm(self.product.get_linear_velocity())),
                       angular_speed_rad_s=float(np.linalg.norm(self.product.get_angular_velocity())),
                       contact=contact)
            self.samples.append(row)
            self.emit('review_teacher_sample', **row)
        return action

    def result(self):
        (self.folder/'review_phases.json').write_text(json.dumps(self.changes, indent=2))
        (self.folder/'review_samples.json').write_text(json.dumps(self.samples, indent=2))
        return dict(whole_episode_review=True, recorded_grasp_prefix_actions=self.prefix_length,
                    feedback_carry_started=self.teacher is not None,
                    human_review='pending', training_data_eligible=False,
                    autonomous_policy_success=False, teacher_type='recorded grasp + feedback carry/release',
                    video_time_offset_s=1., action_dt_s=.02)
