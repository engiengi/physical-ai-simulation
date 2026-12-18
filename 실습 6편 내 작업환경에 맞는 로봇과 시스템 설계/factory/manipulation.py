"""Explicit traditional recovery controller, never counted as VLA success.

Follows the approach/lower/close/lift/transfer/lower/release sequence in NVIDIA's
installed manipulator PickPlaceController example, using Lula IK and real contacts.
"""
import numpy as np
from scipy.spatial.transform import Rotation
from isaacsim.core.utils.types import ArticulationAction
from isaacsim.robot.manipulators.examples.franka import KinematicsSolver

class FrankaRecovery:
    def __init__(self,arm,advance,emit):
        self.arm=arm;self.advance=advance;self.emit=emit
        self.solver=KinematicsSolver(arm)
        self.solver.get_kinematics_solver().set_robot_base_pose(*arm.get_world_pose())
        self.orientation=np.array([0.,1.,0.,0.])
        self.finger_indices=np.array([arm.get_dof_index(n) for n in ['panda_finger_joint1','panda_finger_joint2']])
        self.finger=.04

    def hold_fingers(self):
        self.arm.apply_action(ArticulationAction(joint_positions=np.full(2,self.finger),joint_indices=self.finger_indices))

    def move(self,target,seconds,phase):
        origin=self.solver.compute_end_effector_pose()[0].copy()
        target=np.array(target,float);failures=0
        self.emit('recovery_phase',phase=phase,target_position=target.tolist(),control_source='traditional_Lula_IK')
        for i in range(round(seconds/.05)):
            t=(i+1)/round(seconds/.05);alpha=.5-.5*np.cos(np.pi*t)
            goal=(1-alpha)*origin+alpha*target
            action,ok=self.solver.compute_inverse_kinematics(goal,self.orientation,
                                                            position_tolerance=.001,orientation_tolerance=.025)
            if ok:self.arm.apply_action(action)
            else:failures+=1
            self.hold_fingers();self.advance(.05,phase)
        # The trajectory endpoint is a target, not proof of actual convergence.
        # Settle before the next phase so a later descent does not clip a carton
        # while the open fingers still have lateral tracking error.
        settled_s=0.
        target_rotation=Rotation.from_quat(self.orientation[[1,2,3,0]])
        for _ in range(30):
            measured_position,measured_rotation=self.solver.compute_end_effector_pose()
            angular_error=float((target_rotation.inv()*Rotation.from_matrix(measured_rotation)).magnitude())
            if np.linalg.norm(measured_position-target)<.003 and angular_error<.025:break
            action,ok=self.solver.compute_inverse_kinematics(target,self.orientation,
                                                            position_tolerance=.001,orientation_tolerance=.025)
            if ok:self.arm.apply_action(action)
            else:failures+=1
            self.hold_fingers();self.advance(.05,phase);settled_s+=.05
        actual,actual_rotation=self.solver.compute_end_effector_pose()
        angular_error=float((target_rotation.inv()*Rotation.from_matrix(actual_rotation)).magnitude())
        error=float(np.linalg.norm(actual-target))
        self.emit('recovery_motion_finished',phase=phase,ik_failures=failures,position_error_m=error,orientation_error_rad=angular_error,settled_s=settled_s,
                  actual_position=actual.tolist(),joint_positions=self.arm.get_joint_positions().tolist())
        tolerance=.004 if phase=='approach' else .035
        if error>tolerance:raise RuntimeError(f'{phase}: Cartesian tracking error {error:.4f}m')
        if phase=='approach' and angular_error>.025:raise RuntimeError(f'Approach orientation not settled: {angular_error:.4f}rad')

    def grasp_and_place(self,product,place_bottom):
        pos,quat=product.get_world_pose();pos=pos.copy()
        yaw=Rotation.from_quat(quat[[1,2,3,0]]).as_euler('xyz')[2]
        yaw=(yaw+np.pi/2)%np.pi-np.pi/2
        self.orientation=np.array([0.,np.cos(yaw/2),np.sin(yaw/2),0.])
        toward_arm=min(0.,-2.-pos[1])
        self.emit('recovery_grasp_alignment',object_orientation_wxyz=quat.tolist(),tool_yaw_rad=float(yaw),
                  approach_y_offset_m=0.,lift_y_offset_m=float(toward_arm),control_source='traditional_pose_based_IK')
        self.finger=.04
        self.move(pos+[0,0,.27],2.,'approach')
        self.move(pos+[0,0,.055],2.,'descend')
        self.finger=0.
        for _ in range(24):self.hold_fingers();self.advance(.05,'close_gripper')
        self.move(pos+[0,toward_arm,.31],2.,'lift')
        lifted=product.get_world_pose()[0]
        rise=float(lifted[2]-pos[2])
        self.emit('physical_grasp_check',object_id=product.name,rise_m=rise,
                  fingers=self.arm.get_joint_positions()[self.finger_indices].tolist(),
                  object_position=lifted.tolist(),attached=False,teleported=False)
        if rise<.12:raise RuntimeError(f'Grasp did not lift carton: rise={rise:.4f}')
        # Swing around the pedestal; avoid descending through the conveyor frame.
        self.move([2.48,-2.58,1.12],2.5,'clear_conveyor')
        self.move([place_bottom[0],place_bottom[1],.72],2.5,'above_cargo')
        self.move(np.array(place_bottom)+[0,0,.14],2.5,'lower_to_cargo')
        self.finger=.04
        for _ in range(20):self.hold_fingers();self.advance(.05,'release')
        self.move(np.array(place_bottom)+[0,0,.30],2.,'retreat')
        self.advance(1.,'settle_cargo')
        end=product.get_world_pose()[0];speed=float(np.linalg.norm(product.get_linear_velocity()))
        accepted=bool(np.linalg.norm(end[:2]-np.array(place_bottom)[:2])<.10 and abs(end[2]-place_bottom[2])<.035 and speed<.03)
        self.emit('cargo_placement_check',accepted=accepted,position=end.tolist(),speed_m_s=speed,
                  control_source='traditional_recovery',vla_success=False)
        return accepted
