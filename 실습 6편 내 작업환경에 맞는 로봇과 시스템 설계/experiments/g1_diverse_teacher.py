"""Fresh physical demonstrations, reference-style grasp plus feedback teacher.

No Mimic-generated training rows or precomputed perturbed joint trajectories.
Hands are solved online against the current torso frame and measured initial
carton geometry. Every resulting observation/action pair is recorded in physics.
"""
from pathlib import Path
import hashlib
import numpy as np
from scipy.spatial.transform import Rotation

from experiments.g1_review_teacher import ReviewTeacher
from factory.g1_arm_kinematics import G1ArmKinematics
from factory.g1_diverse_demo_contract import checked_size, reference_hand_target, upright_rotation, contact_size_offset


def pose(position, quaternion):
    value = np.eye(4)
    value[:3, 3] = position
    value[:3, :3] = Rotation.from_quat(quaternion[[1,2,3,0]]).as_matrix()
    return value


class DiverseTeacher(ReviewTeacher):
    def __init__(self, config, folder, stage, robot, product, controller,
                 receiver, source_rotation, variant, contacts, emit):
        super().__init__(config, folder, stage, robot, product, controller,
                         receiver, source_rotation, variant, contacts, emit)
        self.size = checked_size(config['options']['carton_size_m'])
        path = Path(config['reference_pose_file'])
        if hashlib.sha256(path.read_bytes()).hexdigest() != config['reference_pose_sha256']:
            raise ValueError('Reference pose recording changed')
        self.reference = dict(np.load(path, allow_pickle=False))
        self.ik = G1ArmKinematics(stage, robot, emit)
        for indices in self.ik.indices:
            self.ik.bounds[indices, 0] = np.maximum(self.ik.bounds[indices, 0], self.lower[indices])
            self.ik.bounds[indices, 1] = np.minimum(self.ik.bounds[indices, 1], self.upper[indices])
        self.initial_object = None
        self.reference_prefix_length = self.prefix_length
        self.source_loaded_action = self.prefix[-1].copy()
        self.reference_loaded = None
        self.hold_mode=config['options'].get('carton_hold_mode','absolute')
        if self.hold_mode not in ('absolute','reference'):raise ValueError('Unknown carry hold mode')
        self.extraction_extensions = 0
        self.loaded_hold = None
        self.rows = []
        emit('diverse_teacher_contract', reference='approved approach/lift style',
             varied_geometry=self.size.tolist(), target_generation='online reference-pose IK',
             mimic_api_used=False, physically_executed_new_observations=True,
             feedback_inputs='simulator pose/contact, offline teacher only')

    def restore_reference_loaded_posture(self,step,action):
        """Smoothly centre a held carton into the reviewed loaded-arm posture.

        The ordinary grasp still adapts to the actual initial pose. Carrying
        returns to the stable reference arm posture, with palm spacing adjusted
        to carton size through IK. Navigation and physical contact guards remain.
        """
        if self.reference_loaded is None:
            target=self.source_loaded_action.copy()
            _,q=self.product.get_world_pose();rotation=Rotation.from_quat(q[[1,2,3,0]])
            source_object=self.reference['carton_pose'][self.reference_prefix_length-1]
            for k,side in enumerate(('left','right')):
                indices=self.ik.indices[k]
                palm=self.ik.forward(k,target[indices])
                local=np.linalg.inv(source_object)@self.reference['target_eef_pose_'+side][self.reference_prefix_length-1]
                delta=contact_size_offset(local[:3,3],self.size)
                palm[:3,3]+=rotation.apply(delta)
                self.ik.last[k]=target[indices].copy()
                angles,error=self.ik.solve(k,palm[:3,3],Rotation.from_matrix(palm[:3,:3]),orientation_weight=.12)
                if error>.015:raise RuntimeError('Size-adapted reference carry posture unreachable')
                target[indices]=angles
            self.reference_loaded=dict(start=step,from_action=action.copy(),target=target)
            self.emit('reference_loaded_posture_transition',step=step,seconds=1.2,
                source_posture_retained=True,palm_spacing_adjusted_to_size=True,
                object_state_writes=False,navigation_unchanged=True)
        value=self.reference_loaded
        t=np.clip((step-value['start']+1)/60.,0.,1.);blend=t*t*(3.-2.*t)
        target=(1-blend)*value['from_action']+blend*value['target']
        for indices in self.ik.indices:
            action[indices]=np.clip(action[indices]+np.clip(target[indices]-action[indices],-.006,.006),self.lower[indices],self.upper[indices])
            self.teacher.grasp[indices]=action[indices]
            self.teacher.action[indices]=action[indices]
        return action

    def hold_loaded_carton(self, step, action, extraction=False):
        """Absolute body-relative hold, without accumulating correction rotations.

        Store the commanded palm preload relative to the physically held carton.
        Follow body translation/yaw while smoothly levelling the carton. This
        writes ordinary arm targets only, never an object/robot state or joint.
        """
        center, quat = self.product.get_world_pose()
        actual = Rotation.from_quat(quat[[1,2,3,0]])
        root, rq = self.robot.get_world_pose()
        yaw = Rotation.from_euler('z', Rotation.from_quat(rq[[1,2,3,0]]).as_euler('xyz')[2])
        if self.loaded_hold is None:
            level = upright_rotation(actual,self.source_rotation)
            object_pose = pose(center, quat)
            self.loaded_hold = dict(start=step, center=yaw.inv().apply(center-root),
                rotation=yaw.inv()*actual,
                delta=(yaw.inv()*level*(yaw.inv()*actual).inv()).as_rotvec(),
                offsets=[np.linalg.inv(object_pose) @ self.ik.forward(k,action[idx]) for k,idx in enumerate(self.ik.indices)],
                extra_lift=0.)
        hold = self.loaded_hold
        contact = self.contacts.measure(str(self.product.prim_path))
        if extraction and contact['active_environment_colliders']:
            hold['extra_lift'] = min(.03, hold['extra_lift']+.0004)
        blend = .5-.5*np.cos(np.pi*min(1., (step-hold['start']+1)/50.))
        target = np.eye(4)
        target[:3,3] = root+yaw.apply(hold['center'])+np.array([0.,0.,hold['extra_lift']])
        target[:3,:3] = (yaw*Rotation.from_rotvec(blend*hold['delta'])*hold['rotation']).as_matrix()
        errors=[]
        for k,indices in enumerate(self.ik.indices):
            palm = target @ hold['offsets'][k]
            self.ik.last[k] = action[indices].copy()
            angles, residual = self.ik.solve(k,palm[:3,3],Rotation.from_matrix(palm[:3,:3]),orientation_weight=.12)
            if residual>.02:raise RuntimeError('Absolute loaded hold target unreachable')
            action[indices] = np.clip(action[indices]+np.clip(angles-action[indices],-.006,.006),self.lower[indices],self.upper[indices])
            errors.append(residual)
            if self.teacher is not None:
                self.teacher.grasp[indices]=action[indices]
                self.teacher.action[indices]=action[indices]
        if step%5==0:self.emit('absolute_loaded_carton_hold',step=step,
            ik_errors_m=errors,extra_lift_m=hold['extra_lift'],target_carton_position=target[:3,3].tolist(),
            target_quaternion_xyzw=Rotation.from_matrix(target[:3,:3]).as_quat().tolist(),
            object_state_writes=False)
        return action

    def action(self, step, state):
        if self.initial_object is None:
            self.initial_object = pose(*self.product.get_world_pose())
        if step == self.prefix_length and self.teacher is None:
            contact=self.contacts.measure(str(self.product.prim_path))
            hands=contact['active_robot_colliders']
            bilateral=all(any('/'+side+'_hand_' in name for name in hands) for side in ('left','right'))
            quaternion=self.product.get_world_pose()[1]
            upright=float((Rotation.from_quat(quaternion[[1,2,3,0]])*self.source_rotation.inv()).apply([0,0,1])[2])
            needs_settle=bool(contact['active_environment_colliders']) or upright<.97
            if needs_settle and bilateral and upright>=.9 and self.extraction_extensions<60:
                # Finish a physically held extraction before asking the carry
                # controller to turn. Keep the existing loaded command continuous.
                self.prefix=np.concatenate([self.prefix,self.prefix[-1:]],axis=0)
                self.prefix_length+=1;self.extraction_extensions+=1
                if self.extraction_extensions==1:
                    self.emit('feedback_finish_extraction',step=step,contact=contact,max_extension_actions=60)
        if step < self.reference_prefix_length:
            action = self.prefix[step].copy()
            reference_object = self.reference['carton_pose'][0]
            for k, side in enumerate(('left', 'right')):
                target = reference_hand_target(self.reference['target_eef_pose_'+side][step],
                                               reference_object, self.initial_object, self.size,
                                               self.reference['carton_pose'][step])
                self.ik.last[k] = action[self.ik.indices[k]].copy()
                angles, error = self.ik.solve(k, target[:3, 3], Rotation.from_matrix(target[:3, :3]),
                                              orientation_weight=.12)
                if error > .015:
                    raise RuntimeError(f'Fresh teacher {side} target unreachable: {error:.4f} m')
                action[self.ik.indices[k]] = angles
            self.prefix[step] = action
            if step == self.reference_prefix_length-1:
                args = list(self.teacher_args); args[4] = action.copy(); self.teacher_args = tuple(args)
        action = super().action(step, state)
        leveling_carry = self.teacher is not None and self.teacher.release is None
        leveling_extraction = self.teacher is None and step>=self.reference_prefix_length
        if leveling_carry or leveling_extraction:
            if leveling_carry and self.hold_mode=='reference':
                action=self.restore_reference_loaded_posture(step,action)
            else:action=self.hold_loaded_carton(step,action,extraction=leveling_extraction)
            if leveling_extraction:
                self.prefix[step]=action.copy()
                args=list(self.teacher_args);args[4]=action.copy();self.teacher_args=tuple(args)
        record=dict(step=step,carton_pose=pose(*self.product.get_world_pose()),
                    robot_pose=pose(*self.robot.get_world_pose()),action=action.copy())
        links=self.robot._articulation_view._physics_view.get_link_transforms()[0]
        for k,side in enumerate(('left','right')):
            link=links[self.ik.palms[k]]
            record['actual_eef_pose_'+side]=pose(link[:3],link[3:][[3,0,1,2]])
            record['target_eef_pose_'+side]=self.ik.forward(k,action[self.ik.indices[k]])
        self.rows.append(record)
        if step >= 2250:
            raise RuntimeError('Quality limit: whole episode exceeded 45 seconds')
        return action

    def result(self):
        result = super().result()
        values = {key:np.array([row[key] for row in self.rows]) for key in self.rows[0]} if self.rows else {'step':np.array([],dtype=int)}
        np.savez_compressed(self.folder/'expert_geometry.npz', **values)
        result.update(teacher_type='fresh reference-style IK + feedback carry/release',
                      mimic_api_used=False, carton_size_m=self.size.tolist(),
                      reference_prefix_actions=self.reference_prefix_length,
                      carry_hold_mode=self.hold_mode,
                      feedback_extraction_extension_actions=self.extraction_extensions)
        return result
