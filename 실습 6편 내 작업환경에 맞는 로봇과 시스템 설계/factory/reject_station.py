"""Physical carton damage and a quality-gated pneumatic side pusher.

Machine kinematics are traditional PLC actuation. No product pose is set by
the reject controller; Cosmos RGB judgment is the sole routing authority.
"""
import numpy as np
from scipy.spatial.transform import Rotation
from itertools import product as cartesian_product
from pxr import Usd,UsdGeom,UsdPhysics,UsdShade,PhysxSchema,Gf
from factory.layout_assets import Assets


def torn_carton(stage,object_id,size,source_quaternion,style='open_top'):
    art=Assets(stage);path='/World/Products/'+object_id
    root=UsdGeom.Xform.Define(stage,path)
    root.AddTranslateOp().Set(Gf.Vec3d(-6.,10.,.5))
    UsdPhysics.RigidBodyAPI.Apply(root.GetPrim());UsdPhysics.MassAPI.Apply(root.GetPrim()).CreateMassAttr(.12)
    PhysxSchema.PhysxRigidBodyAPI.Apply(root.GetPrim()).CreateEnableCCDAttr(True)
    # Keep exactly the same external grip span as the normal 20 cm carton.
    # The cavity and tear are actual meshes, with no invisible filled cube.
    geom=UsdGeom.Xform.Define(stage,path+'/Shell')
    q=np.asarray(source_quaternion);geom.AddOrientOp().Set(Gf.Quatf(float(q[0]),Gf.Vec3f(*map(float,-q[1:]))))
    path=str(geom.GetPath());x,y,z=np.asarray(size)/2;t=.003
    paper=art.material('TornKraft',(.36,.25,.13),roughness=.95)
    inside=art.material('TornInner',(.19,.11,.045),roughness=1.)
    fibre=art.material('TornFibre',(.64,.47,.26),roughness=1.)
    art.box(path+'/Bottom',[0,0,-z+t/2],[2*x,2*y,t],inside,True)
    for sign in [-1,1]:
        art.box(path+f'/Side_{"p" if sign>0 else "m"}',[sign*(x-t/2),0,0],[t,2*y,2*z],paper,True)
    art.box(path+'/Back',[0,y-t/2,0],[2*x,t,2*z],paper,True)
    # Torn front rim with a large, visible notch; side grip faces stay intact.
    xs=np.linspace(-x,x,9);tops=np.array([1,.93,.60,.83,.43,.76,.59,.92,1])*z
    for i in range(8):
        art.panel(path+f'/Front_{i}',[(xs[i],-y,-z),(xs[i+1],-y,-z),(xs[i+1],-y,tops[i+1]),(xs[i],-y,tops[i])],paper,True)
        art.box(path+f'/Fray_{i}',[(xs[i]+xs[i+1])/2,-y-.001,(tops[i]+tops[i+1])/2],[x/4,.002,.003],fibre)
    # Four uneven strips leave a genuine large opening in the lid.
    art.panel(path+'/LidBack',[(-x,.025,z),(x,.04,z),(x,y,z),(-x,y,z)],paper,True)
    art.panel(path+'/LidLeft',[(-x,-y,z),(-.055,-y,z),(-.035,.025,z),(-x,.025,z)],paper,True)
    art.panel(path+'/LidRight',[(.055,-y,z),(x,-y,z),(x,.04,z),(.04,.04,z)],paper,True)
    art.panel(path+'/PeelingFlap',[(-.035,.025,z),(.04,.04,z),(.035,.07,z+.025),(-.03,.06,z+.02)],fibre,True)
    for i in range(5):
        art.box(path+f'/Scuff_{i}',[-.07+i*.03,-y-.001,-.03+i%2*.012],[.02,.001,.004],fibre)
    if style=='side_tear':
        # Preserve a closed, familiar top silhouette for the supply policy.
        # The front has a real large tear through the wall, not a label or a
        # synthetic model input. Side grip faces and external size are unchanged.
        for i in range(8):
            stage.RemovePrim(path+f'/Front_{i}');stage.RemovePrim(path+f'/Fray_{i}')
        for name in ['LidBack','LidLeft','LidRight','PeelingFlap']:
            stage.RemovePrim(path+'/'+name)
        for i in range(5):
            stage.RemovePrim(path+f'/Scuff_{i}')
            art.box(path+f'/Scuff_{i}',[-.07+i*.03,-y-.001,-.077+i%2*.008],[.02,.001,.004],fibre)
        art.box(path+'/ClosedLid',[0,0,z-t/2],[2*x,2*y,t],paper,True)
        hx=.065;bottom=-.045;top=.055
        art.panel(path+'/TornFrontBottom',[(-x,-y,-z),(x,-y,-z),(x,-y,bottom),
            (.055,-y,bottom),(.025,-y,bottom-.015),(-.015,-y,bottom+.012),(-hx,-y,bottom),(-x,-y,bottom)],paper,True)
        art.panel(path+'/TornFrontTop',[(-x,-y,top),(-hx,-y,top),(-.025,-y,top-.012),(.02,-y,top+.012),
            (hx,-y,top),(x,-y,top),(x,-y,z),(-x,-y,z)],paper,True)
        art.box(path+'/TornFrontLeft',[-(x+hx)/2,-y+t/2,(top+bottom)/2],[x-hx,t,top-bottom],paper,True)
        art.box(path+'/TornFrontRight',[(x+hx)/2,-y+t/2,(top+bottom)/2],[x-hx,t,top-bottom],paper,True)
        art.panel(path+'/PeelingSideFibre',[(-hx,-y,bottom),(-.015,-y,bottom+.012),
            (-.005,-y-.025,bottom-.020),(-.06,-y-.020,bottom-.025)],fibre,True)
    elif style=='open_cut_top':
        # Keep the industrial gripping walls intact. Only a small upper-front
        # corner is missing; the actual open lid remains clearly visible.
        for i in range(8):
            stage.RemovePrim(path+f'/Front_{i}');stage.RemovePrim(path+f'/Fray_{i}')
        art.panel(path+'/FrontUpperCornerCut',[(-x,-y,-z),(x,-y,-z),(x,-y,z),
            (-.055,-y,z),(-.067,-y,z-.014),(-.083,-y,z-.026),(-x,-y,z-.019)],paper,True)
        art.panel(path+'/CutEdgeFibre',[(-x,-y-.001,z-.019),(-.083,-y-.001,z-.026),
            (-.067,-y-.001,z-.014),(-.055,-y-.001,z),(-.059,-y-.001,z),
            (-.070,-y-.001,z-.011),(-.084,-y-.001,z-.022),(-x,-y-.001,z-.015)],fibre)
    elif style!='open_top':raise ValueError('Unknown physical carton damage style')
    return root.GetPrim()


def build_reject_station(stage,height,layout='upstream_legacy'):
    if layout=='at_inspection':
        return _build_inline_reject_station(stage,height)
    if layout!='upstream_legacy':
        raise ValueError('Unknown reject layout')
    art=Assets(stage);steel=art.material('RejectSteel',(.25,.29,.32),.65,.4)
    orange=art.material('RejectOrange',(.82,.19,.025),.1,.6)
    # Located before the passive narrowing funnel, next to the inspection stop.
    x=-2.20
    # A pop-up transfer table lifts above the official side rail. The normal
    # pass sees the table lowered below the rollers, so the main line is clear.
    lift=art.box('/World/RejectStation/Lift',[x,-2.,height-.02],[.55,.63,.02],steel,True)
    UsdPhysics.RigidBodyAPI.Apply(lift).CreateKinematicEnabledAttr(True)
    art.box('/World/RejectStation/Bridge',[x,-2.67,height+.108],[.55,.70,.024],steel,True)
    for sx in [-1,1]:
        art.box(f'/World/RejectStation/Side_{sx}'.replace('-','m'),[x+sx*.285,-2.72,height+.165],[.02,.85,.09],orange,True)
    # Low-sided receiving cage makes the rejected item and fall visible.
    # A full-size rework cage tolerates the real yaw/roll variation delivered
    # by GR00T. The first integrated run lodged a carton against the small rim;
    # enlarge real floor/wall geometry rather than relaxing the containment gate.
    outer=np.array([.94,.84]);wall=.02
    art.box('/World/RejectStation/BinFloor',[x,-3.30,.32],[*outer,.03],orange,True)
    for axis in [0,1]:
        for sign in [-1,1]:
            pos=[x,-3.30,.44];pos[axis]+=sign*(outer[axis]-wall)/2
            dims=[*outer,.22];dims[axis]=wall
            art.box(f'/World/RejectStation/BinWall_{axis}_{sign}'.replace('-','m'),pos,dims,steel,True)
    art.label('/World/Signs/Reject','REJECT / REWORK',[x,-3.73,.50],.85,.16)
    art.box('/World/RejectStation/Cylinder',[x,-1.25,height+.20],[.18,.45,.10],steel)
    plate=art.box('/World/RejectStation/Pusher',[x,-1.53,height+.205],[.43,.025,.17],orange,True)
    UsdPhysics.RigidBodyAPI.Apply(plate).CreateKinematicEnabledAttr(True)
    return {'pusher_path':str(plate.GetPath()),'pusher_home':[x,-1.53,height+.205],
            'photoeye_x':x,'lift_home':[x,-2.,height-.02],'lift_stroke_m':.13,
            'stroke_m':1.62,'speed_m_s':.18,
            # Match the actual inner wall faces; no extra invisible inset.
            'bin_min':[x-outer[0]/2+wall,-3.30-outer[1]/2+wall,.335],
            'bin_max':[x+outer[0]/2-wall,-3.30+outer[1]/2-wall,.70],
            'physical_bin_outer_size_m':outer.tolist(),'physical_bin_wall_thickness_m':wall,
            'machine_control':'traditional PLC side pusher; physical contact only'}


def _build_inline_reject_station(stage,height):
    """Lift-and-push reject at the inspection stop, away from the arm pedestal.

    A short pneumatic stroke feeds a sloping, low-friction chute. The carton
    slides into the physical cage under gravity; its pose is never commanded.
    """
    art=Assets(stage);root='/World/RejectStation';x=-1.25
    # Retire the layout's unused decorative hold bin; the new cage is the
    # actual observed destination. Original USD assets remain unchanged.
    stage.RemovePrim('/World/RejectBin')
    stage.RemovePrim('/World/Signs/Reject')
    stage.RemovePrim('/World/InspectionPortal')
    steel=art.material('InlineRejectSteel',(.30,.34,.38),.65,.35)
    orange=art.material('InlineRejectOrange',(.82,.25,.025),.1,.6)
    dark=art.material('InlineRejectLiner',(.16,.19,.21),.2,.55)
    # Interleaved lift fingers fit the actual gaps between official rollers.
    # A solid lifting plate would visually pass through those rollers.
    lift_home=[x,-2.,height-.02]
    lift=UsdGeom.Xform.Define(stage,root+'/Lift').GetPrim()
    UsdGeom.Xformable(lift).AddTranslateOp().Set(Gf.Vec3d(*lift_home))
    UsdPhysics.RigidBodyAPI.Apply(lift).CreateKinematicEnabledAttr(True)
    bbox=UsdGeom.BBoxCache(Usd.TimeCode.Default(),['default','render'])
    rollers=[]
    for prim in Usd.PrimRange(stage.GetPrimAtPath('/World/Conveyors/Section_0/Model/Rollers')):
        if prim.GetTypeName()=='Mesh':
            bounds=bbox.ComputeWorldBound(prim).ComputeAlignedRange()
            rollers.append((bounds.GetMin()[0],bounds.GetMax()[0]))
    rollers.sort();fingers=[]
    for left,right in zip(rollers,rollers[1:]):
        middle=(left[1]+right[0])/2;gap=right[0]-left[1]
        if abs(middle-x)<.12 and gap>.008:
            width=min(.006,gap-.004)
            art.box(root+f'/Lift/Finger_{len(fingers)}',[middle-x,0.,-.11],[width,.60,.24],steel,True)
            fingers.append({'world_x':middle,'width_m':width,'roller_gap_m':gap})
    if len(fingers)<3:
        raise RuntimeError('Reject lift needs at least three verified gaps between official rollers')
    art.box(root+'/Lift/Crossbeam',[0.,0.,-.24],[.28,.06,.025],steel,True)
    art.box(root+'/LiftCylinder',[x,-2.,height-.31],[.08,.08,.18],steel,True)
    home=[x,-2.38,height+.205]
    plate=art.box(root+'/Pusher',home,[.26,.025,.17],orange,True)
    UsdPhysics.RigidBodyAPI.Apply(plate).CreateKinematicEnabledAttr(True)
    # The cylinder is offset beside the pedestal column, under its overhang.
    art.box(root+'/Cylinder',[x-.22,-2.56,height+.20],[.10,.30,.09],steel,True)
    art.box(root+'/SlideSupport',[x-.22,-2.56,.39],[.07,.12,.70],steel,True)
    rod=art.box(root+'/Rod',[x-.22,-2.35,height+.205],[.035,.14,.035],steel)
    art.box(root+'/Crosshead',[x-.11,-2.38,height+.205],[.22,.04,.04],steel)
    # Level bridge clears the original side rail; the chute begins beyond it.
    art.box(root+'/Bridge',[x,-1.65,height+.108],[.28,.13,.024],steel,True)
    start=np.array([x,-1.60,height+.12]);end=np.array([x,-.88,.46])
    mid=(start+end)/2;length=float(np.linalg.norm(end-start))
    slope=float(np.degrees(np.arctan2(end[2]-start[2],end[1]-start[1])))
    ramp=art.box(root+'/Chute',mid,[.36,length,.024],dark,True,rotation=(slope,0,0))
    physics=UsdShade.Material.Define(stage,'/World/Looks/InlineRejectChutePhysics')
    mat=UsdPhysics.MaterialAPI.Apply(physics.GetPrim())
    mat.CreateStaticFrictionAttr(.12);mat.CreateDynamicFrictionAttr(.10)
    PhysxSchema.PhysxMaterialAPI.Apply(physics.GetPrim()).CreateFrictionCombineModeAttr('min')
    UsdShade.MaterialBindingAPI.Apply(ramp).Bind(physics,UsdShade.Tokens.strongerThanDescendants,'physics')
    for sign in [-1,1]:
        art.box(root+('/GuardLeft' if sign<0 else '/GuardRight'),
                mid+[sign*.19,0,.055],[.02,length,.12],orange,True,rotation=(slope,0,0))
    outer=np.array([.94,.84]);wall=.02;bin_y=-.68
    art.box(root+'/BinFloor',[x,bin_y,.32],[*outer,.03],orange,True)
    for axis in [0,1]:
        for sign in [-1,1]:
            pos=[x,bin_y,.44];pos[axis]+=sign*(outer[axis]-wall)/2
            dims=[*outer,.22];dims[axis]=wall
            art.box(f'{root}/BinWall_{axis}_{sign}'.replace('-','m'),pos,dims,steel,True)
    for dx in [-.37,.37]:
        art.box(root+('/BinLegLeft' if dx<0 else '/BinLegRight'),[x+dx,bin_y,.15],[.06,.62,.30],steel,True)
    art.label('/World/Signs/InlineReject','REJECT / REWORK',[x,bin_y-.43,.50],.85,.16)
    return {'layout':'at_inspection','photoeye_x':x,'station_y':-2.,
            'pusher_path':str(plate.GetPath()),'pusher_home':home,'push_direction':[0.,1.,0.],
            'lift_home':lift_home,'lift_stroke_m':.13,'lift_seconds':.65,
            'lift_fingers':fingers,'lift_geometry':'interleaved fingers in measured official roller gaps',
            'stroke_m':.95,'speed_m_s':.30,'settle_seconds':2.,
            'rod_path':str(rod.GetPath()),'rod_anchor_y':-2.42,'rod_x':x-.22,
            'crosshead_path':root+'/Crosshead',
            'bin_min':[x-outer[0]/2+wall,bin_y-outer[1]/2+wall,.335],
            'bin_max':[x+outer[0]/2-wall,bin_y+outer[1]/2-wall,.70],
            'physical_bin_outer_size_m':outer.tolist(),'physical_bin_wall_thickness_m':wall,
            'chute_slope_degrees':slope,'chute_static_friction':.12,'chute_dynamic_friction':.10,
            'reverse_conveyor_required':False,'entry_pose_interlock':True,
            'record_eye':[.55,-.15,2.50],'record_look':[x,-1.75,.85],
            'machine_control':'traditional PLC pop-up lift, pneumatic side pusher and gravity chute; physical contact only'}


class RejectStation:
    def __init__(self,stage,config,emit):
        self.config=config;self.emit=emit
        self.op=UsdGeom.Xformable(stage.GetPrimAtPath(config['pusher_path'])).GetOrderedXformOps()[0]
        self.lift=UsdGeom.Xformable(stage.GetPrimAtPath('/World/RejectStation/Lift')).GetOrderedXformOps()[0]

        self.stage=stage

    def divert(self,product,advance,quality,placement_validator=None,
               clearance_validator=None,station_observation=None):
        if quality!='defect':raise RuntimeError('Reject actuator requires an actual Cosmos defect decision')
        c=self.config;home=np.array(c['pusher_home']);steps=round(c['stroke_m']/c['speed_m_s']/.05)
        direction=np.asarray(c.get('push_direction',[0.,-1.,0.]))
        def check_clearance():
            if c.get('requires_arm_clearance') and clearance_validator is None:
                raise RuntimeError('Reject requires measured inspection-arm clearance')
            check=clearance_validator() if clearance_validator else None
            if check is not None and not check['clear']:
                self.emit('reject_interlock_blocked',object_id=product.name,arm=check)
                raise RuntimeError('Inspection arm is not clear of reject motion')
            return check
        clearance=check_clearance()
        if c.get('entry_pose_interlock'):
            obs=station_observation() if station_observation else {
                'position':product.get_world_pose()[0],'velocity':product.get_linear_velocity()}
            if obs is None:raise RuntimeError('No carton observation at inspection reject stop')
            pos=np.asarray(obs['position']);speed=float(np.linalg.norm(obs['velocity']))
            if abs(pos[0]-c['photoeye_x'])>.035 or abs(pos[1]-c['station_y'])>.05 or speed>.04:
                raise RuntimeError('Carton is not stopped inside the inspection reject station')
            self.emit('reject_station_confirmed',object_id=product.name,position=pos.tolist(),
                      speed_m_s=speed,source='RGB-D' if station_observation else 'simulator geometry',
                      reverse_transfer=False)
        def step(phase):
            advance(.05,phase);check_clearance()
        def push(fraction):
            pose=home+direction*c['stroke_m']*fraction
            self.op.Set(Gf.Vec3d(*pose))
            if c.get('rod_path'):
                # Visible telescoping rod and crosshead follow the same actuator.
                ops=UsdGeom.Xformable(self.stage.GetPrimAtPath(c['rod_path'])).GetOrderedXformOps()
                ops[0].Set(Gf.Vec3d(c['rod_x'],(pose[1]+c['rod_anchor_y'])/2,pose[2]))
                ops[-1].Set(Gf.Vec3f(.035,float(pose[1]-c['rod_anchor_y']),.035))
                op=UsdGeom.Xformable(self.stage.GetPrimAtPath(c['crosshead_path'])).GetOrderedXformOps()[0]
                op.Set(Gf.Vec3d(home[0]-.11,float(pose[1]),float(pose[2])))
        self.emit('reject_actuator_start',object_id=product.name,quality=quality,control=c['machine_control'],
                  object_pose_command=False,layout=c.get('layout','upstream_legacy'),arm_clearance=clearance,
                  stroke_m=c['stroke_m'],push_direction=direction.tolist())
        lift_steps=round(c.get('lift_seconds',1.5)/.05)
        for i in range(lift_steps):
            self.lift.Set(Gf.Vec3d(*(np.array(c['lift_home'])+[0,0,c['lift_stroke_m']*(i+1)/lift_steps])))
            step('reject_lift')
        for i in range(steps):
            push((i+1)/steps);step('reject_push')
        for _ in range(round(c.get('settle_seconds',2.)/.05)):step('reject_settle')
        p,q=product.get_world_pose();velocity=float(np.linalg.norm(product.get_linear_velocity()))
        # Full nominal 20 cm carton envelope must fit in the cage; a centre
        # alone can appear inside while a corner remains on the transfer bridge.
        corners=Rotation.from_quat(q[[1,2,3,0]]).apply(np.array(list(cartesian_product([-.1,.1],repeat=3))))+p
        lo=np.asarray(c['bin_min']);hi=np.asarray(c['bin_max'])
        inside=bool(np.all(corners[:,:2]>=lo[:2]) and np.all(corners[:,:2]<=hi[:2]) and
                    corners[:,2].min()>=lo[2]-.012 and corners[:,2].min()<lo[2]+.035 and corners[:,2].max()<hi[2])
        sensor=placement_validator() if placement_validator else None
        accepted=bool(sensor['inside'] and np.linalg.norm(sensor.get('velocity',[1.,1.,1.]))<.04) if sensor is not None else bool(inside and velocity<.04)
        result={'object_id':product.name,'success':accepted,'position':p.tolist(),'quaternion':q.tolist(),
                'speed_m_s':velocity,'bin_min':c['bin_min'],'bin_max':c['bin_max'],
                'all_nominal_corners_in_bin':inside,'corners_world':corners.tolist(),
                'object_pose_command':False,'quality_authority':'Cosmos',
                'acceptance_source':'RGB-D' if placement_validator else 'simulator geometry',
                'sensor_observation':sensor,'truth_is_evaluation_only':bool(placement_validator)}
        self.emit('reject_handoff',**result)
        for i in range(steps):
            push(1-(i+1)/steps);step('reject_retract')
        for i in range(lift_steps):
            self.lift.Set(Gf.Vec3d(*(np.array(c['lift_home'])+[0,0,c['lift_stroke_m']*(1-(i+1)/lift_steps)])))
            step('reject_lower')
        self.emit('reject_cycle_complete',object_id=product.name,success=accepted,
                  actuator_cycle_s=2*(lift_steps+steps)*.05+c.get('settle_seconds',2.),
                  pusher_home=True,lift_home=True,reverse_transfer=c.get('layout')!='at_inspection')
        return result
