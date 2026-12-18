"""Warehouse infeed equipment and measured GR00T handoff.

The raised supply cell preserves Arena's relative rack/robot/receiver heights.
Only the conveyor PLC drives material flow after the learned, released handoff.
No box pose command is used after initializing an explicitly logged trial.
"""
from pathlib import Path
import json
import numpy as np
from scipy.spatial.transform import Rotation
from pxr import UsdGeom,UsdPhysics,UsdShade,PhysxSchema,Gf
from isaacsim.core.utils.stage import add_reference_to_stage
from factory.layout_assets import Assets

INSTRUCTION='Pick up the brown box from the shelf, and place it into the blue bin on the table located at the right of the shelf.'


def align_loading_to_line(stage,config):
    """Keep the verified learned cell's internal geometry, place its nest at line end."""
    desired=np.array([3.25,-2.]);offset=desired-np.asarray(config['source_position'][:2])
    for path in ['/World/IndustrialCell','/World/Robots/LoadingFranka','/World/Robots/ShippingAMR/Model']:
        # Assets.box creates typeless ancestor prims; transforms on those prims
        # are ignored until the grouping prim has an actual Xform schema.
        if path=='/World/IndustrialCell':UsdGeom.Xform.Define(stage,path)
        xf=UsdGeom.Xformable(stage.GetPrimAtPath(path))
        ops=[op for op in xf.GetOrderedXformOps() if op.GetOpType()==UsdGeom.XformOp.TypeTranslate]
        if ops:
            original=ops[0].Get();value=np.array(original);value[:2]+=offset;ops[0].Set(type(original)(*value))
        else:xf.AddTranslateOp().Set(Gf.Vec3d(*offset,0.))
    for key in ['arm_base','source_position','target_position','amr_chassis_initial_position']:
        value=np.asarray(config[key]);value[:2]+=offset;config[key]=value.tolist()
    config['loading_cell_offset_m']=[*offset,0.]
    config['inline_pick_nest']=True
    # The earlier side-takeoff rollers are no longer part of this inline cell.
    for i in range(7):stage.RemovePrim(f'/World/IndustrialCell/TransferRoller_{i}')
    for i in range(2):stage.RemovePrim(f'/World/IndustrialCell/SideRail_{i}')
    pr=stage.GetPrimAtPath('/World/IndustrialCell/PickNest')
    UsdPhysics.RigidBodyAPI.Apply(pr).CreateKinematicEnabledAttr(True)
    api=PhysxSchema.PhysxSurfaceVelocityAPI.Apply(pr)
    api.CreateSurfaceVelocityLocalSpaceAttr(False);api.CreateSurfaceVelocityAttr(Gf.Vec3f(0,0,0))

    art=Assets(stage);steel=art.material('InlineBridgeSteel',(.30,.34,.37),.6,.4)
    height=config['source_position'][2]-.004
    bridge=art.box('/World/InlineBridge',[3.015,-2.,height-.008],[.15,.30,.016],steel,True)
    UsdPhysics.RigidBodyAPI.Apply(bridge).CreateKinematicEnabledAttr(True)
    api=PhysxSchema.PhysxSurfaceVelocityAPI.Apply(bridge)
    api.CreateSurfaceVelocityLocalSpaceAttr(False);api.CreateSurfaceVelocityAttr(Gf.Vec3f(0,0,0))


def clear_loading_dock(stage,config):
    """Move the chassis clear of the line, retaining tray reach with a visible bracket.

    Contact reports showed the shifted chassis intersecting the last conveyor.
    This is authored equipment placement, never a runtime robot pose command.
    """
    shift=.40
    path='/World/Robots/ShippingAMR/Model'
    op=next(op for op in UsdGeom.Xformable(stage.GetPrimAtPath(path)).GetOrderedXformOps()
            if op.GetOpType()==UsdGeom.XformOp.TypeTranslate)
    value=op.Get();op.Set(type(value)(value[0]+shift,value[1],value[2]))
    tray=UsdGeom.Xformable(stage.GetPrimAtPath(config['tray_path']))
    op=next(op for op in tray.GetOrderedXformOps() if op.GetOpType()==UsdGeom.XformOp.TypeTranslate)
    value=op.Get();op.Set(type(value)(value[0]-shift,value[1],value[2]))
    art=Assets(stage);steel=art.material('DockCantileverSteel',(.30,.34,.37),.6,.4)
    root=path+'/lift/IndustrialTopModule'
    art.box(root+'/TrayCantilever',[-.59,.17,0],[.40,.32,.024],steel,True)
    config['amr_chassis_initial_position'][0]+=shift
    config['dock_clearance_change']={'chassis_shift_x_m':shift,'tray_world_position_preserved':True,
        'visible_cantilever':root+'/TrayCantilever','reason':'measured chassis/conveyor startup contacts',
        'runtime_teleport':False,'vendor_certified':False}


def build_supply(stage,config,size):
    art=Assets(stage);height=config['source_position'][2]-.004
    # In world axes the long box edge lies along X, its graspable thickness along Y.
    receiver=np.array([-3.50,-2.,height+.003])
    heading=Rotation.from_euler('z',90,degrees=True)
    robot=receiver-heading.apply([-.245,-1.8072,-.2641])
    source=robot+heading.apply([.5785,0,.0707])
    platform_height=float(robot[2]-.78)
    stage.RemovePrim('/World/Robots/G1')
    path='/World/FactoryG1'
    add_reference_to_stage('https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.0/Isaac/Samples/Groot/Robots/g1_29dof_with_hand_rev_1_0.usd',path)
    for prim in list(stage.Traverse()):
        if str(prim.GetPath()).startswith(path):
            if prim.IsInstanceable():prim.SetInstanceable(False)
            if prim.IsA(UsdPhysics.Joint):PhysxSchema.PhysxJointAPI.Apply(prim).CreateArmatureAttr(.03)
            if prim.HasAPI(UsdPhysics.ArticulationRootAPI):PhysxSchema.PhysxArticulationAPI.Apply(prim).CreateEnabledSelfCollisionsAttr(False)
    fixture='/World/SupplyReplica'
    add_reference_to_stage('/factory/assets/arena_supply/galileo/supply_fixture_stock.usda',fixture)
    xf=UsdGeom.Xformable(stage.GetPrimAtPath(fixture));xf.ClearXformOpOrder()
    xf.AddTranslateOp().Set(Gf.Vec3d(*(robot+heading.apply([4.420,1.408-.18,-.795]))))
    xf.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Quatd(2**-.5,0,0,2**-.5))
    # Receiver is supported by the line, so remove the table and loose drill.
    stage.GetPrimAtPath(fixture+'/TaskAssets/table').SetActive(False)
    stage.GetPrimAtPath(fixture+'/TaskAssets/power_drill_physics').SetActive(False)
    steel=art.material('SupplySteel',(.16,.20,.23),.6,.6)
    blue=art.material('SupplyBlue',(.025,.19,.48),0.,.65)
    yellow=art.material('SupplyCaution',(.9,.56,.015),.1,.7)
    rise=.1-size[2]/2
    if rise>0:art.box('/World/CartonPresentationRiser',source-[0,0,size[2]/2+rise/2],[.13,.04,rise],steel,True)
    art.box('/World/SupplyPlatform/Deck',[-4.9,-1.7,platform_height/2],[3.2,3.0,platform_height],steel,True)
    for i in range(2):
        h=platform_height*(i+1)/3
        art.box(f'/World/SupplyPlatform/Step_{i}',[-6.7+i*.25,-1.7,h/2],[.25,1.,h],steel,True)
    art.label('/World/Signs/SharedInfeed','P00  LEARNED MATERIAL SUPPLY',[-5.25,-3.18,platform_height+.003],2.1,.28,floor=True)
    # Thin blue powered infeed matches the official receiver footprint. Its gate
    # is a separate, visibly retracting machine part, not an object constraint.
    root='/World/SharedInfeed'
    prim=UsdGeom.Xform.Define(stage,root).GetPrim()
    UsdPhysics.RigidBodyAPI.Apply(prim).CreateKinematicEnabledAttr(True)
    art.box(root+'/Floor',receiver-[0,0,.004],[.50,.80,.008],blue,True)
    for sign in [-1,1]:art.box(root+f'/Side_{sign:+d}'.replace('+','p').replace('-','m'),receiver+[0,sign*.395,.025],[.50,.01,.05],blue,True)
    art.box(root+'/Back',receiver+[-.245,0,.025],[.01,.80,.05],blue,True)
    surface=PhysxSchema.PhysxSurfaceVelocityAPI.Apply(prim)
    surface.CreateSurfaceVelocityLocalSpaceAttr(False);surface.CreateSurfaceVelocityAttr(Gf.Vec3f(0,0,0))
    gate=art.box('/World/SharedInfeedGate',receiver+[.245,0,.025],[.01,.80,.05],blue,True)
    UsdPhysics.RigidBodyAPI.Apply(gate).CreateKinematicEnabledAttr(True)
    # Robot stands in front of the receiving bin, outside the original line's
    # footprint. A visible transfer bridge spans the gap to the first roller.
    bridge=art.box('/World/FeedBridge',[-3.10,-2.,height-.006],[.40,.76,.012],steel,True)
    UsdPhysics.RigidBodyAPI.Apply(bridge).CreateKinematicEnabledAttr(True)
    api=PhysxSchema.PhysxSurfaceVelocityAPI.Apply(bridge)
    api.CreateSurfaceVelocityLocalSpaceAttr(False);api.CreateSurfaceVelocityAttr(Gf.Vec3f(0,0,0))
    for sign in [-1,1]:art.box('/World/FeedBridgeSupport_'+('p' if sign>0 else 'm'),[-3.1,-2+sign*.32,(height-.012)/2],[.04,.04,height-.012],steel,True)
    # A passive centering funnel removes lateral drop variation by real contact.
    # It ends before the learned arm's grasp zone, leaving finger clearance.
    half=size[1]/2+.015
    guide_material=UsdShade.Material.Define(stage,'/World/Looks/LowFrictionLineGuides')
    guide_physics=UsdPhysics.MaterialAPI.Apply(guide_material.GetPrim())
    guide_physics.CreateStaticFrictionAttr(.05);guide_physics.CreateDynamicFrictionAttr(.04)
    PhysxSchema.PhysxMaterialAPI.Apply(guide_material.GetPrim()).CreateFrictionCombineModeAttr('min')
    for sign in [-1,1]:
        start=np.array([-1.08,-2+sign*.35]);end=np.array([1.2,-2+sign*half])
        center=(start+end)/2;vector=end-start;angle=np.degrees(np.arctan2(vector[1],vector[0]))
        suffix='p' if sign>0 else 'm'
        art.box('/World/LineFunnel/Taper_'+suffix,[*center,height+.06],[np.linalg.norm(vector),.012,.12],blue,True,rotation=(0,0,angle))
        art.box('/World/LineFunnel/Straight_'+suffix,[2.05,-2+sign*half,height+.06],[1.7,.012,.12],blue,True)
        for segment in ['Taper_','Straight_']:
            UsdShade.MaterialBindingAPI.Apply(stage.GetPrimAtPath('/World/LineFunnel/'+segment+suffix)).Bind(
                guide_material,UsdShade.Tokens.strongerThanDescendants,'physics')
    # Picking nest is inline with the official six-metre roller line. No corner
    # transfer through a side rail and no unobserved reset at the loading station.
    # One rigid body for the whole run. Texture and collider share the same scale.
    product='/World/Products/'+config['carton_id'];stage.RemovePrim(product)
    add_reference_to_stage('/factory/assets/arena_supply/brown_box/brown_box.usd',product)
    for pr in list(stage.Traverse()):
        if str(pr.GetPath()).startswith(product+'/') and pr.HasAPI(UsdPhysics.RigidBodyAPI):pr.RemoveAPI(UsdPhysics.RigidBodyAPI)
    pr=stage.GetPrimAtPath(product);UsdPhysics.RigidBodyAPI.Apply(pr);UsdPhysics.MassAPI.Apply(pr).CreateMassAttr(.12)
    xf=UsdGeom.Xformable(pr);xf.ClearXformOpOrder()
    xf.AddTranslateOp().Set(Gf.Vec3d(*source))
    box_q=(heading*Rotation.from_euler('xyz',[np.pi,0,np.pi])).as_quat()[[3,0,1,2]]
    xf.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Quatd(*map(float,box_q)))
    xf.AddScaleOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Vec3d(size[1]/.2,size[0]/.2,size[2]/.2))
    return dict(robot_position=robot.tolist(),robot_quaternion=[2**-.5,0,0,2**-.5],
                source_center=source.tolist(),source_quaternion=box_q.tolist(),receiver=receiver.tolist(),
                platform_height_m=platform_height,product_origin='center',object_size_world=size,
                instruction=INSTRUCTION,g1_control='actual GR00T N1.6 + Homie ONNX + joint PD',
                infeed_control='traditional machine PLC; PhysX contact surface velocity',
                guide_friction={'static':.05,'dynamic':.04,'combine':'min','type':'simulated low-friction guide liner'},
                product_pose_commands_after_initialization=False)


class SupplyConveyor:
    def __init__(self,stage,emit,receiver):
        self.observation_provider=None
        self.emit=emit;self.receiver=np.asarray(receiver);self.stage=stage
        layout=json.loads(Path('/factory/configs/factory_v2.json').read_text())
        self.line=[PhysxSchema.PhysxSurfaceVelocityAPI(stage.GetPrimAtPath(path)) for path in layout['conveyor']['contact_paths']]
        self.line.append(PhysxSchema.PhysxSurfaceVelocityAPI(stage.GetPrimAtPath('/World/IndustrialCell/PickNest')))
        self.line.append(PhysxSchema.PhysxSurfaceVelocityAPI(stage.GetPrimAtPath('/World/InlineBridge')))
        self.line.append(PhysxSchema.PhysxSurfaceVelocityAPI(stage.GetPrimAtPath('/World/FeedBridge')))
        self.infeed=PhysxSchema.PhysxSurfaceVelocityAPI(stage.GetPrimAtPath('/World/SharedInfeed'))
        self.gate_op=UsdGeom.Xformable(stage.GetPrimAtPath('/World/SharedInfeedGate')).GetOrderedXformOps()[0]
        self.stop()

    def set(self,direction,speed):
        for surface in [*self.line,self.infeed]:surface.GetSurfaceVelocityAttr().Set(Gf.Vec3f(speed if direction=='x' else 0.,0,0))
        self.emit('conveyor_command',direction=direction,speed_m_s=speed,control='machine PLC surface velocity',object_pose_command=False)

    def stop(self):self.set('x',0.)

    def open_gate(self,advance):
        for i in range(12):
            self.gate_op.Set(Gf.Vec3d(*(self.receiver+[.245,0,.025-.07*(i+1)/12])))
            advance(.05,'infeed_gate_open')
        self.emit('infeed_gate_opened',stroke_m=.07,actuator='kinematic machine gate',object_attached=False)

    def transfer(self,product,advance,axis,target,phase,tolerance=.035,timeout=65.):
        def measurement():
            if self.observation_provider:
                observation=self.observation_provider()
                if observation is None:raise RuntimeError('Conveyor RGB-D unavailable; belt stopped and handoff blocked')
                return np.asarray(observation['position']),float(np.linalg.norm(observation['velocity']))
            return product.get_world_pose()[0],float(np.linalg.norm(product.get_linear_velocity()))
        index=0 if axis=='x' else 1;direction=1 if target>=measurement()[0][index] else -1
        self.set(axis,direction*.12)
        approaching=False
        try:
            for _ in range(round(timeout/.05)):
                advance(.05,phase)
                p,speed=measurement()
                if p[2]<.4:raise RuntimeError('Carton fell from conveyor; transfer blocked')
                # A pipelined RGB-D observation arrives after the carton has
                # moved. Use a normal two-speed conveyor approach so this delay
                # cannot carry it past the unchanged handoff tolerance.
                remaining=direction*(target-float(p[index]))
                if not approaching and remaining<.10:
                    approaching=True;self.set(axis,direction*.035)
                    self.emit('conveyor_approach_slowdown',object_id=product.name,
                              measured_remaining_m=remaining,approach_speed_m_s=.035,
                              observation_source='RGB-D' if self.observation_provider else 'simulator geometry',
                              object_pose_command=False)
                # A real mechanical stop can seat the carton slightly before
                # the optical threshold because RGB-D has millimetre error.
                seated=abs(float(p[index])-target)<.015 and speed<.015
                if direction*(p[index]-target)>=-.004 or seated:break
            else:raise TimeoutError('Conveyor photoeye target not reached')
        finally:self.stop()
        advance(.7,phase+'_settle')
        p,speed=measurement()
        passed=abs(float(p[index])-target)<tolerance and speed<.05
        self.emit('conveyor_handoff',object_id=product.name,axis=axis,target=target,position=p.tolist(),speed_m_s=speed,accepted=passed,observation_source='RGB-D' if self.observation_provider else 'simulator geometry')
        if not passed:raise RuntimeError('Measured conveyor handoff tolerance failed')
