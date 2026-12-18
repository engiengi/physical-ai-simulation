"""Explicit simulated suction EOAT, actuated only by the learned VLA gripper output.

Uses NVIDIA's Surface Gripper D6/contact model, not a pose-follow callback.
This is a different hardware condition, NOT parallel-jaw grasp success.
https://docs.isaacsim.omniverse.nvidia.com/6.0.0/robot_simulation/ext_isaacsim_robot_surface_gripper.html
"""
import numpy as np
from scipy.spatial.transform import Rotation
from pxr import Gf,Sdf,UsdGeom,UsdPhysics

HAND='/World/Robots/LoadingFranka/panda_hand'
GRIPPER=HAND+'/VacuumActuator'
TIP=np.array([0.,0.,.097])


def build_vacuum_tool(stage):
    from usd.schema.isaac import robot_schema
    from factory.layout_assets import Assets
    root='/World/Robots/LoadingFranka'
    for prim in list(stage.Traverse()):
        if str(prim.GetPath()).startswith(root) and prim.IsInstanceable():prim.SetInstanceable(False)
    for name in ['panda_leftfinger','panda_rightfinger']:
        path=root+'/'+name
        UsdGeom.Imageable(stage.GetPrimAtPath(path)).MakeInvisible()
        for prim in list(stage.Traverse()):
            if str(prim.GetPath()).startswith(path) and prim.HasAPI(UsdPhysics.CollisionAPI):
                UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Set(False)
    art=Assets(stage);metal=art.material('VacuumToolMetal',(.4,.44,.48),.8,.4)
    rubber=art.material('VacuumCupRubber',(.035,.045,.05),0.,.9)
    for name,z,radius,height,mat in [('Shaft',.064,.012,.04,metal),('Cup',.090,.030,.014,rubber)]:
        shape=UsdGeom.Cylinder.Define(stage,HAND+'/VacuumTool/'+name)
        shape.CreateAxisAttr('Z');shape.CreateRadiusAttr(radius);shape.CreateHeightAttr(height)
        shape.AddTranslateOp().Set(Gf.Vec3d(0,0,z));art.bind(shape.GetPrim(),mat)
        UsdPhysics.CollisionAPI.Apply(shape.GetPrim())
    joint=UsdPhysics.Joint.Define(stage,HAND+'/SuctionContact')
    joint.CreateBody0Rel().SetTargets([Sdf.Path(HAND)])
    joint.CreateLocalPos0Attr(Gf.Vec3f(*TIP));joint.CreateLocalRot0Attr(Gf.Quatf(1.))
    joint.CreateJointEnabledAttr(True);joint.CreateExcludeFromArticulationAttr(True)
    prim=joint.GetPrim();prim.AddAppliedSchema('IsaacAttachmentPointAPI')
    prim.CreateAttribute('isaac:forwardAxis',Sdf.ValueTypeNames.Token).Set('Z')
    prim.CreateAttribute('isaac:clearanceOffset',Sdf.ValueTypeNames.Float).Set(.001)
    for axis in ['transX','transY','transZ','rotX','rotY','rotZ']:
        limit=UsdPhysics.LimitAPI.Apply(prim,axis)
        low,high=(1.,-1.) if axis in ['transX','transY'] else ((0.,.008) if axis=='transZ' else (-3.,3.))
        limit.CreateLowAttr(low);limit.CreateHighAttr(high)
        if axis not in ['transX','transY']:
            drive=UsdPhysics.DriveAPI.Apply(prim,axis)
            drive.CreateTypeAttr('force');drive.CreateStiffnessAttr(1000. if axis=='transZ' else 100.)
            drive.CreateDampingAttr(100. if axis=='transZ' else 10.)
    robot_schema.CreateSurfaceGripper(stage,GRIPPER)
    gripper=stage.GetPrimAtPath(GRIPPER)
    gripper.GetRelationship(robot_schema.Relations.ATTACHMENT_POINTS.name).SetTargets([joint.GetPath()])
    for key,value in [('MAX_GRIP_DISTANCE',.006),('COAXIAL_FORCE_LIMIT',20.),('SHEAR_FORCE_LIMIT',10.),('RETRY_INTERVAL',.1)]:
        gripper.GetAttribute(getattr(robot_schema.Attributes,key).name).Set(value)
    return {'type':'simulated suction EOAT / official NVIDIA Surface Gripper',
            'physical_constraint_model':'contact-triggered compliant D6, force limited',
            'max_grip_distance_m':.006,'coaxial_force_limit_N':20.,'shear_force_limit_N':10.,
            'tip_in_panda_hand_m':TIP.tolist(),'vendor_certified':False,
            'actuation':'unchanged PI05 gripper output sign','task_trajectory':'unchanged PI05 pose deltas',
            'state_adapter':'measured suction Closed -> [0,0], otherwise [0.04,-0.04]',
            'parallel_jaw_grasp_claim':False,'manual_attachment_command':False}


class VacuumTool:
    def __init__(self,emit,size,origin):
        from isaacsim.robot.surface_gripper import GripperView
        from isaacsim.robot.surface_gripper._surface_gripper import GripperStatus
        self.view=GripperView(paths=GRIPPER);self.emit=emit;self.enum=GripperStatus
        self.size=np.asarray(size);self.origin=origin;self.ever_held=False
        self.open()

    def status(self):return self.enum(self.view.get_surface_gripper_status()[0])
    def objects(self):return list(self.view.get_gripped_objects()[0])
    def open(self):self.view.apply_gripper_action([-1.])
    def observation(self):
        return [0.,0.] if self.status()==self.enum.Closed else [.04,-.04]

    def command(self,action,attempt,step):
        self.view.apply_gripper_action([float(action)])
        self.emit('vacuum_policy_command',attempt=attempt,step=step,policy_gripper_output=float(action),
                  source='actual PI05 action dimension 6',status=str(self.status()),gripped_objects=self.objects())

    def released(self,product,position,rotation,attempt,step):
        objects=self.objects();status=self.status();self.ever_held=self.ever_held or bool(objects)
        p,q=product.get_world_pose()
        tip=np.asarray(position)+np.asarray(rotation)@TIP
        local=Rotation.from_quat(np.asarray(q)[[1,2,3,0]]).inv().apply(tip-p)
        if self.origin=='bottom':local[2]-=self.size[2]/2
        distance=float(np.linalg.norm(np.maximum(np.abs(local)-self.size/2,0)))
        self.emit('vacuum_contact_state',attempt=attempt,step=step,status=str(status),
                  gripped_objects=objects,tip_carton_surface_distance_m=distance)
        if objects and not all('industrial_carton_000' in path for path in objects):
            self.open();raise RuntimeError('Suction contacted a different body; VLA attempt failed')
        return status==self.enum.Open and not objects and distance>.02
