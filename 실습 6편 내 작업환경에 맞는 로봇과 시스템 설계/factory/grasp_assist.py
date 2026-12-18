"""Explicit temporary grasp approximation, never a learned/contact-grasp success.

A breakable fixed joint preserves the current relative pose after a measured
hand/carton proximity gate. The gate uses link geometry bounds, not contact force.
This follows the constraint-based attachment principle of Isaac surface grippers,
but is NOT a calibrated vacuum gripper or a validated dexterous-hand model.
"""
import itertools
import numpy as np
from scipy.spatial.transform import Rotation
from pxr import UsdGeom,Usd,UsdPhysics,Gf,Sdf


class GraspAssist:
    def __init__(self,stage,robot,emit):
        self.stage=stage;self.robot=robot;self.emit=emit;self.joint=None;self.used=False
        self.view=robot._articulation_view;self.shapes=[]
        self.broken=False
        from omni.physx import get_physx_interface
        from omni.physx.bindings._physx import SimulationEvent
        from pxr import PhysicsSchemaTools
        def event(row):
            if row.type==int(SimulationEvent.JOINT_BREAK):
                path=str(PhysicsSchemaTools.decodeSdfPath(*row.payload['jointPath']))
                if path=='/World/TemporaryG1GraspAssist':
                    self.broken=True;self.emit('temporary_grasp_assist_broken',joint=path)
        self.subscription=get_physx_interface().get_simulation_event_stream_v2().create_subscription_to_pop(event)
        from factory.grasp_geometry import HandGeometry
        self.geometry=HandGeometry(stage,robot)

    def close(self,product,maximum_gap=.006):
        pos,quat=product.get_world_pose();rot=Rotation.from_quat(quat[[1,2,3,0]])
        states=self.view._physics_view.get_link_transforms()[0]
        measured=self.geometry.measure(product)
        distance=measured['left']['gap_m'];path='/World/FactoryG1/'+measured['left']['link']
        accepted=distance<=maximum_gap and measured['right']['gap_m']<=maximum_gap
        self.emit('temporary_grasp_proximity_gate',accepted=accepted,gap_m=distance,threshold_m=maximum_gap,
                  hand_link=path,object_position=pos.tolist(),tool_side='left',both_hands=measured,
                  metric='visible mesh vertices to carton oriented bounds; conservative geometric proximity, NOT contact force')
        if not accepted:return False
        # Temporary tool attaches at the palm; proximity is measured against the
        # whole hand. Avoid a small actuated thumb joint carrying the constraint.
        side='left' if '/left_' in path else 'right'
        path='/World/FactoryG1/'+side+'_hand_palm_link'
        index=self.view.get_body_index(side+'_hand_palm_link')
        self.pairs=UsdPhysics.FilteredPairsAPI.Apply(self.stage.GetPrimAtPath(product.prim_path))
        self.original_pairs=self.pairs.GetFilteredPairsRel().GetTargets()
        self.pairs.CreateFilteredPairsRel().SetTargets(self.original_pairs+[
            Sdf.Path('/World/FactoryG1/'+name) for name in self.view.body_names])
        hand=states[index];R=Rotation.from_quat(hand[3:]);local=R.inv().apply(pos-hand[:3]);q=(R.inv()*rot).as_quat()
        joint=UsdPhysics.FixedJoint.Define(self.stage,'/World/TemporaryG1GraspAssist')
        joint.CreateBody0Rel().SetTargets([Sdf.Path(path)])
        joint.CreateBody1Rel().SetTargets([Sdf.Path(product.prim_path)])
        joint.CreateLocalPos0Attr(Gf.Vec3f(*map(float,local)));joint.CreateLocalRot0Attr(Gf.Quatf(float(q[3]),Gf.Vec3f(*map(float,q[:3]))))
        joint.CreateLocalPos1Attr(Gf.Vec3f(0));joint.CreateLocalRot1Attr(Gf.Quatf(1.))
        joint.CreateExcludeFromArticulationAttr(True);joint.CreateBreakForceAttr(100.);joint.CreateBreakTorqueAttr(10.)
        joint.CreateJointEnabledAttr(True);self.joint=joint;self.used=True;self.index=index;self.local=local
        self.emit('temporary_grasp_assist_attached',hand_link=path,object_id=product.name,
                  preserved_relative_pose=True,object_pose_commanded=False,break_force_N=100.,break_torque_Nm=10.,
                  force_limits_calibrated=False,
                  robot_object_collisions_filtered=True,environment_collisions_enabled=True,
                  groot_success=False,pure_contact_grasp_success=False)
        return True

    def check(self,product):
        state=self.view._physics_view.get_link_transforms()[0,self.index]
        expected=state[:3]+Rotation.from_quat(state[3:]).apply(self.local)
        error=float(np.linalg.norm(product.get_world_pose()[0]-expected))
        self.emit('temporary_grasp_constraint_check',relative_position_error_m=error,broken=self.broken)
        return not self.broken and error<.02

    def open(self):
        if self.joint:
            self.joint.GetJointEnabledAttr().Set(False)
            self.emit('temporary_grasp_assist_released',joint_enabled=False,
                      robot_object_collisions_filtered=True,restore_after_measured_hand_clearance=True)
            self.joint=None

    def restore_collisions(self,product,minimum_gap=.03):
        measured=self.geometry.measure(product)
        clear=all(row['gap_m']>=minimum_gap for row in measured.values())
        self.emit('temporary_grasp_release_clearance',clear=clear,minimum_gap_m=minimum_gap,both_hands=measured)
        if clear:
            self.pairs.GetFilteredPairsRel().SetTargets(self.original_pairs)
            self.emit('temporary_grasp_collision_restored',robot_object_collisions_filtered=False)
        return clear
