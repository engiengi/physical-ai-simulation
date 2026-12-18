"""Industrial carton transfer cell. Geometry only; no robot task trajectories.

The low iw.hub chassis carries a fixed-height workstation top module. This is
authored simulation equipment, not a claim about a vendor-certified accessory.
"""
import json
from pathlib import Path
import numpy as np
from pxr import Gf, UsdGeom, UsdPhysics
from factory.layout_assets import Assets


def build_cell(stage, carton_size=(.16,.06,.08)):
    art=Assets(stage)
    height=json.loads(Path('/factory/configs/factory_v2.json').read_text())['conveyor']['surface_height_m']
    base=np.array([3.18,-2.96,height])
    source=base+np.array([-.646072,.102649,.004])
    target=base+np.array([-.591219,-.267273,.003])
    steel=art.material('CellSteel',(.30,.34,.37),.6,.4)
    blue=art.material('IndustrialBluePolymer',(.04,.16,.43),0.,.65)
    yellow=art.material('CellYellow',(.85,.52,.025),.1,.7)
    dark=art.material('CellDark',(.035,.045,.05),.1,.6)
    # Remove only superseded station items, leaving the official warehouse/rack/line.
    stage.RemovePrim('/World/Products')
    stage.RemovePrim('/World/EasyBasket')
    stage.RemovePrim('/World/Robots/ShippingAMR/Model/lift/CargoDeck')
    stage.RemovePrim('/World/Stations/LoadingFranka')
    robot=stage.GetPrimAtPath('/World/Robots/LoadingFranka')
    xf=UsdGeom.Xformable(robot);xf.ClearXformOpOrder()
    xf.AddTranslateOp().Set(Gf.Vec3d(*base))
    xf.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Quatd(0.,0.,0.,1.))
    # Offset column preserves the learned mount/camera while clearing the long
    # rear AMR footprint. The upper cantilever plate supports the actual mount.
    art.box('/World/IndustrialCell/ArmPedestal',[base[0],base[1]+.18,(height-.04)/2],[.16,.16,height-.04],steel,True)
    art.box('/World/IndustrialCell/ArmMountPlate',[base[0],base[1]+.08,height-.02],[.24,.34,.04],steel,True)
    # Conveyor side take-off: passive rollers followed by an isolated picking nest.
    x=float(source[0]);y=float(source[1])
    art.box('/World/IndustrialCell/PickNest',[x,y,height-.015],[.43,.30,.03],steel,True)
    for i,dx in enumerate([-.18,.18]):
        for j,dy in enumerate([-.11,.11]):
            art.box(f'/World/IndustrialCell/Leg_{i}_{j}',[x+dx,y+dy,(height-.03)/2],[.025,.025,height-.03],steel,True)
    for i in range(7):
        yy=-2.43-i*.039
        roll=UsdGeom.Cylinder.Define(stage,f'/World/IndustrialCell/TransferRoller_{i}')
        roll.CreateAxisAttr('X');roll.CreateRadiusAttr(.018);roll.CreateHeightAttr(.43)
        roll.AddTranslateOp().Set(Gf.Vec3d(x,yy,height-.018));art.bind(roll.GetPrim(),steel)
        UsdPhysics.CollisionAPI.Apply(roll.GetPrim())
    for i,dx in enumerate([-.23,.23]):
        art.box(f'/World/IndustrialCell/SideRail_{i}',[x+dx,-2.60,height-.025],[.025,.43,.035],yellow,True)
    # Compound collision under the moving lift rigid body; neither object nor
    # top module is moved by a transform callback during transport.
    lift=stage.GetPrimAtPath('/World/Robots/ShippingAMR/Model/lift')
    parent=UsdGeom.XformCache().GetLocalToWorldTransform(lift)
    module=UsdGeom.Xform.Define(stage,str(lift.GetPath())+'/IndustrialTopModule')
    desired=Gf.Matrix4d(1.);desired.SetTranslate(Gf.Vec3d(2.735,-3.4,height-.012))
    module.AddTransformOp().Set(desired*parent.GetInverse())
    root=str(module.GetPath())
    art.box(root+'/Deck',[0,0,0],[1.02,.62,.024],steel,True)
    post_height=height-.024-.27
    for i,(dx,dy) in enumerate([(-.43,-.25),(-.43,.25),(.43,-.25),(.43,.25)]):
        art.box(root+f'/Post_{i}',[dx,dy,-(.012+post_height/2)],[.035,.035,post_height],steel,True)
    art.box(root+'/LowerFrame',[0,0,-(height-.012-.28)],[1.,.6,.02],dark,True)
    # Shallow reusable industrial tote: open front/top affordance, no woven basket.
    tray=UsdGeom.Xform.Define(stage,root+'/PartsTray')
    tray.AddTranslateOp().Set(Gf.Vec3d(float(target[0]-2.735),float(target[1]+3.4),.012))
    traypath=str(tray.GetPath());outer=np.array([.36,.26]);wall=.008
    art.box(traypath+'/Bottom',[0,0,.003],[*outer,.006],blue,True)
    for axis in [0,1]:
        for sign in [-1,1]:
            pos=[0.,0.,.032];pos[axis]=sign*(outer[axis]-wall)/2
            size=[.36,.26,.052];size[axis]=wall
            art.box(traypath+f'/Wall_{axis}_{"p" if sign>0 else "m"}',pos,size,blue,True)
    # Realistic rack contents retain the normal / worn / open visual vocabulary.
    for level,z in enumerate([.5632,1.1132,1.6632]):
        for i,variant in enumerate(['normal','worn','open','normal']):
            art.carton(f'stock_{level}_{i}',[-4.45+i*.47,.65,z],variant,size=(.20,.12,.14),dynamic=False)
    art.carton('industrial_carton_000',source,'normal',size=carton_size)
    art.label('/World/Signs/IndustrialLoading','P02  PARTS CARTONS / AMR LOAD',[2.60,-3.98,.015],2.2,.34,floor=True)
    return {'arm_base':base.tolist(),'arm_yaw_degrees':180,'source_position':source.tolist(),
            'target_position':target.tolist(),'carton_size_m':list(carton_size),'carton_mass_kg':.12,
            'carton_id':'industrial_carton_000','carton_use':'sealed spare-parts shipping carton',
            'tray_path':traypath,'tray_inner_size_m':(outer-2*wall).tolist(),
            'tray_bottom_z_local_m':.006,'tray_wall_top_z_local_m':.058,
            'amr_chassis_initial_position':[3.05,-3.4,.082],
            'amr_top_module_surface_m':height,'dispatch_goal':[5.5,-3.4],
            'arm_pedestal_column_offset_m':[0.,.18,0.],
            'source_is_independent_picking_nest':True,'conveyor_to_nest_transfer_validated':False,
            'mobile_required':True,'fixture_control':'fixed top module on actual lift rigid body',
            'industrial_top_module_vendor_certified':False}


class RigidMountedFrame:
    """A fixed tray mount measured from its actual PhysX lift rigid body.

    Calibrate once before movement. Thereafter both carton and lift transforms
    come from PhysX; a renderer/Fabric update cannot create a false relative yaw.
    """
    def __init__(self,lift,authored_frame,emit):
        from scipy.spatial.transform import Rotation
        self.lift=lift
        p,q=lift.get_world_pose();tp,tq=authored_frame.get_world_poses(usd=False)
        rotation=Rotation.from_quat(q[[1,2,3,0]])
        self.offset=rotation.inv().apply(tp[0]-p)
        self.rotation=rotation.inv()*Rotation.from_quat(tq[0][[1,2,3,0]])
        emit('tray_rigid_mount_calibration',lift_position=p.tolist(),tray_position=tp[0].tolist(),
             local_offset=self.offset.tolist(),local_quaternion_xyzw=self.rotation.as_quat().tolist(),
             runtime_source='actual PhysX lift pose and fixed mount; same physics epoch as carton')

    def get_world_poses(self,usd=False):
        from scipy.spatial.transform import Rotation
        p,q=self.lift.get_world_pose();r=Rotation.from_quat(q[[1,2,3,0]])
        return np.asarray([p+r.apply(self.offset)]),np.asarray([(r*self.rotation).as_quat()[[3,0,1,2]]])


def cargo_geometry(product,tray,size,inner,origin='bottom'):
    """Eight measured carton corners inside the measured moving tote, not its centre alone."""
    from scipy.spatial.transform import Rotation
    position,q=product.get_world_pose()
    # Fabric is enabled. USD authoring transforms are stale while the AMR moves.
    origins,orientations=tray.get_world_poses(usd=False);tray_origin,tq=origins[0],orientations[0]
    heights=[-size[2]/2,size[2]/2] if origin=='center' else [0,size[2]]
    corners=np.array([[sx*size[0]/2,sy*size[1]/2,z] for sx in [-1,1] for sy in [-1,1] for z in heights])
    world=Rotation.from_quat(np.asarray(q)[[1,2,3,0]]).apply(corners)+position
    local=Rotation.from_quat(np.asarray(tq)[[1,2,3,0]]).inv().apply(world-tray_origin)
    lo=local.min(axis=0);hi=local.max(axis=0)
    # 3 mm contact tolerance, bottom seated within 15 mm of tote floor.
    inside=bool(np.all(lo[:2]>-np.asarray(inner)/2-.003) and np.all(hi[:2]<np.asarray(inner)/2+.003)
                and .002<lo[2]<.021 and hi[2]<size[2]+.028)
    return {'inside':inside,'carton_corner_min_in_tray':lo.tolist(),'carton_corner_max_in_tray':hi.tolist(),
            'tray_world_position':tray_origin.tolist(),'carton_world_position':position.tolist()}


def enlarge_loading_tote(stage,config,outer=(.40,.36)):
    """Physically widen the tote; measured acceptance uses the same new walls."""
    wall=.008;root=config['tray_path'];outer=np.asarray(outer,dtype=float)
    def set_geometry(path,position,size):
        for op in UsdGeom.Xformable(stage.GetPrimAtPath(path)).GetOrderedXformOps():
            value=op.Get()
            if op.GetOpType()==UsdGeom.XformOp.TypeTranslate:op.Set(type(value)(*position))
            elif op.GetOpType()==UsdGeom.XformOp.TypeScale:op.Set(type(value)(*size))
    set_geometry(root+'/Bottom',[0,0,.003],[*outer,.006])
    for axis in [0,1]:
        for sign in [-1,1]:
            position=[0.,0.,.032];position[axis]=sign*(outer[axis]-wall)/2
            size=[*outer,.052];size[axis]=wall
            set_geometry(root+f'/Wall_{axis}_{"p" if sign>0 else "m"}',position,size)
    config['previous_tray_inner_size_m']=config['tray_inner_size_m']
    config['tray_inner_size_m']=(outer-2*wall).tolist()
    config['enlarged_tote']={'outer_size_m':outer.tolist(),'wall_m':wall,
        'geometry_and_collision_resized':True,'placement_tolerance_m':.003,'policy_actions_modified':False}


def extend_loading_jaws(stage,offset=.075):
    """Explicit simulated wide-jaw tooling; PI05 outputs and joint strokes unchanged."""
    root='/World/Robots/LoadingFranka'
    rows=[]
    for number,sign in [(1,1),(2,-1)]:
        path=root+f'/panda_hand/panda_finger_joint{number}'
        joint=UsdPhysics.Joint(stage.GetPrimAtPath(path));before=joint.GetLocalPos0Attr().Get()
        after=Gf.Vec3f(before[0],before[1]+sign*offset,before[2])
        joint.GetLocalPos0Attr().Set(after)
        rows.append({'joint':path,'original_mount':list(before),'tool_mount':list(after)})
    art=Assets(stage);metal=art.material('WideJawTooling',(.22,.25,.28),.7,.4)
    # Visible stationary extension housing above the moving contact fingers.
    art.box(root+'/panda_hand/WideToolMount',[0,0,.049],[.035,.22,.014],metal,True)
    return {'type':'authored simulated wide-jaw tooling','extra_offset_per_jaw_m':offset,
            'nominal_open_width_m':2*offset+.08,'nominal_closed_width_m':2*offset,
            'vendor_certified':False,'policy_action_modified':False,'joints':rows}


def raise_loading_mount(stage,config,height):
    """Physical pedestal height adjustment; no policy action/observation rewriting."""
    if not 0<=height<=.20:raise ValueError('Mount extension must be within 0..20 cm')
    for path in ['/World/Robots/LoadingFranka','/World/IndustrialCell/ArmMountPlate']:
        op=next(op for op in UsdGeom.Xformable(stage.GetPrimAtPath(path)).GetOrderedXformOps()
                if op.GetOpType()==UsdGeom.XformOp.TypeTranslate)
        value=op.Get();op.Set(type(value)(value[0],value[1],value[2]+height))
    art=Assets(stage);metal=art.material('MountExtension',(.3,.34,.37),.6,.4)
    base=np.asarray(config['arm_base'])
    art.box('/World/IndustrialCell/MountExtension',[base[0],base[1]+.18,base[2]-.04+height/2],
            [.16,.16,height],metal,True)
    config['arm_base'][2]+=height
    config['physical_mount_extension_m']=height
