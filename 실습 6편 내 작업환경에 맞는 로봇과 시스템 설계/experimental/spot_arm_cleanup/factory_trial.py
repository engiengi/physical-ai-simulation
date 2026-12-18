"""Factory cleanup with asynchronous ER2 tools and camera-depth grounding."""
import argparse
import hashlib
import json
import math
import os
import shutil
import signal
from pathlib import Path
import time
import traceback
import numpy as np
from kinematics import ARM,LOW,HIGH,TCP,fk,solve,rot
from layout import cleanup_layout
from output_permissions import prepare_exchange_directories

ROOT=Path(__file__).resolve().parent
p=argparse.ArgumentParser();p.add_argument('--id',required=True)
p.add_argument('--mode',choices=['stand','cycle'],default='cycle')
p.add_argument('--seconds',type=float,default=160)
p.add_argument('--control',choices=['legacy','stable'],default='stable')
p.add_argument('--reasoner',choices=['er2','scripted'],default='er2')
p.add_argument('--condition',choices=['normal','grasp_miss'],default='normal')
p.add_argument('--material',choices=['spool','foam'],default='spool')
p.add_argument('--items',type=int,choices=[1,2],default=1)
p.add_argument('--layout',choices=['scattered','straight'],default='scattered')
p.add_argument('--placement',choices=['fixed','varied'],default='varied')
p.add_argument('--placement-seed',type=int,default=0)
p.add_argument('--background',choices=['industrial','legacy'],default='industrial')
p.add_argument('--scene-style',choices=['baseline','industrial','industrial_detail'],default='baseline')
p.add_argument('--motion-profile',choices=['baseline','responsive','adaptive'],default='baseline',help='adaptive times free-space motion from measured joints; contact dwell is unchanged')
p.add_argument('--carrier-style',choices=['basic','industrial'],default='industrial')
p.add_argument('--preview-only',action='store_true',help='Render carrier views without API calls or task execution')
p.add_argument('--factory-scene',default='/factory/scenes/factory_v2.usda')
p.add_argument('--max-wall',type=float,default=1200)
p.add_argument('--cargo-probe',action='store_true',help='Internal mechanics diagnostic: one preloaded item; no perception/pickup result')
p.add_argument('--workshop',action='store_true',help='Part 4 bounded Korean commands; no language-model API')
p.add_argument('--spot-asset',help='Existing local Spot+Arm USD (including its dependencies)')
p.add_argument('--spot-policy',help='Existing local Spot TorchScript policy')
p.add_argument('--offline-assets',action='store_true',help='Require local assets and refuse network asset resolution')
p.add_argument('--interactive',action='store_true',help='Keep physics running and accept student text commands')
p.add_argument('--livestream',action='store_true');p.add_argument('--record-video',action='store_true')
a=p.parse_args()
if a.workshop:
    a.interactive=True;a.reasoner='scripted';a.items=2;a.layout='straight';a.background='legacy';a.placement='fixed'
if a.offline_assets and not (a.spot_asset and a.spot_policy):
    raise ValueError('Offline execution requires --spot-asset and --spot-policy from existing files')
if a.offline_assets and any(not Path(p).is_file() for p in (a.spot_asset,a.spot_policy)):
    raise FileNotFoundError('Existing local Spot asset or policy is missing; no download attempted')
if a.interactive and a.reasoner!='er2' and not a.workshop:raise ValueError('Interactive commands require er2')
if a.cargo_probe and (a.reasoner!='scripted' or a.items!=1):
    raise ValueError('Cargo probe is a single-item scripted mechanics diagnostic')
if not a.id.replace('_','').isalnum():raise ValueError('Invalid id')
out=ROOT/'outputs'/a.id;out.mkdir(parents=True,exist_ok=False)
prepare_exchange_directories(out)
(out/'source_snapshot').mkdir()
for source in ROOT.glob('*.py'):
    dest=out/'source_snapshot'/source.name;shutil.copy2(source,dest);dest.chmod(0o644)
capture_source=ROOT.parents[1]/'factory/camera_capture.py'
capture_dest=out/'source_snapshot/factory_camera_capture.py'
shutil.copy2(capture_source,capture_dest);capture_dest.chmod(0o644)
(out/'pid').write_text(str(os.getpid()))
began=time.monotonic()
def status(stage,**fields):
    r=dict(stage=stage,wall_seconds=round(time.monotonic()-began,2),updated_at=time.time());r.update(fields)
    temp=out/'status.tmp';temp.write_text(json.dumps(r,indent=2));temp.replace(out/'status.json')
    print(json.dumps(r),flush=True)
status('starting')
from isaacsim import SimulationApp
import sys
sys.path.insert(0,str(ROOT.parents[1]))
from factory.live_practice import LivePractice,stream_arguments
app=SimulationApp({'headless':True,'hide_ui':False,'width':1280,'height':720,'renderer':'RaytracedLighting','extra_args':stream_arguments(a.livestream)})
live=LivePractice(app,'Exercise 3-11 | Spot+Arm workshop' if a.workshop else 'Exercise 3-6 | Spot and Arm') if a.livestream else None
def interrupted(signum,frame):raise InterruptedError(f'Signal {signum}')
signal.signal(signal.SIGINT,interrupted)
signal.signal(signal.SIGTERM,interrupted)

def main():
    import io
    import torch
    from scipy.spatial.transform import Rotation
    from pxr import Usd,UsdGeom,UsdPhysics,UsdLux,UsdShade,Gf,PhysxSchema
    import omni.usd,omni.client
    import imageio.v2 as imageio
    from PIL import Image,ImageDraw
    from isaacsim.core.api import World
    from isaacsim.core.prims import SingleArticulation,SingleRigidPrim
    from isaacsim.core.utils.stage import add_reference_to_stage,open_stage
    from isaacsim.core.utils.types import ArticulationAction
    from isaacsim.sensors.camera import Camera
    from isaacsim.core.utils.viewports import set_camera_view
    torch.set_num_threads(2)
    info=json.loads((ROOT/'asset.json').read_text())
    if a.spot_asset:info['asset']=a.spot_asset
    if a.offline_assets:
        # Offline means all USD dependencies, not just the root file.
        from offline_assets import check_usd_dependencies
        check_usd_dependencies(info['asset'])
    # Keep app/render dt equal to physics dt; a rendered step must not advance
    # multiple uncontrolled physics steps. Capture every 17 steps separately.
    if not Path(a.factory_scene).exists():raise FileNotFoundError(a.factory_scene)
    shutil.copy2(a.factory_scene,out/'source_factory.usda')
    (out/'source_factory.sha256').write_text(hashlib.sha256(Path(a.factory_scene).read_bytes()).hexdigest()+'\n')
    if a.workshop:
        # Keep the exercise independent of the production cell and its network assets.
        omni.usd.get_context().new_stage();stage=omni.usd.get_context().get_stage()
        floor=UsdGeom.Plane.Define(stage,'/World/Ground')
        floor.CreateAxisAttr('Z');floor.CreateWidthAttr(16.);floor.CreateLengthAttr(16.)
        floor.CreateDisplayColorAttr([Gf.Vec3f(.18,.20,.23)]);UsdPhysics.CollisionAPI.Apply(floor.GetPrim())
        physics=UsdPhysics.Scene.Define(stage,'/physicsScene')
        physics.CreateGravityDirectionAttr(Gf.Vec3f(0,0,-1));physics.CreateGravityMagnitudeAttr(9.81)
        scene_api=PhysxSchema.PhysxSceneAPI.Apply(physics.GetPrim())
        scene_api.CreateEnableCCDAttr(True);scene_api.CreateEnableStabilizationAttr(False)
        scene_api.CreateSolverTypeAttr('TGS')
    else:
        open_stage(a.factory_scene);stage=omni.usd.get_context().get_stage()
    import sys
    sys.path.insert(0,str(ROOT.parents[1]))
    background_config={}
    if a.background=='industrial':
        # Reuse the production cell builder: same iw.hub, raised deck, blue tote,
        # inline loading mount and dock clearance. No production model is started.
        from factory.industrial_cell import build_cell,enlarge_loading_tote,raise_loading_mount,extend_loading_jaws
        from factory.full_supply import align_loading_to_line,clear_loading_dock
        background_config=build_cell(stage,(.2,.2,.2))
        enlarge_loading_tote(stage,background_config)
        raise_loading_mount(stage,background_config,.12)
        background_config['gripper_tooling']=extend_loading_jaws(stage)
        align_loading_to_line(stage,background_config);clear_loading_dock(stage,background_config)
        stage.RemovePrim('/World/Products/industrial_carton_000')
    (out/'background_config.json').write_text(json.dumps(background_config,indent=2))
    from factory.scene_dressing import install,physics_signature
    signature=physics_signature(stage)
    decor=install(stage,a.scene_style)
    if signature!=physics_signature(stage):raise RuntimeError('Scene dressing changed task physics')
    (out/'scene_dressing.json').write_text(json.dumps(decor,indent=2))
    # Park production during the independent cleanup test; original stage is never saved over.
    for name in ['G1','Go2']:stage.RemovePrim('/World/Robots/'+name)
    world=World(physics_dt=.002,rendering_dt=.002,stage_units_in_meters=1.)
    layout=cleanup_layout(a.layout,a.items,a.placement,a.placement_seed)
    origin=np.r_[layout['docks_xy_yaw']['A'][:2],0.]
    initial_yaw=layout['docks_xy_yaw']['A'][2]
    if a.workshop:origin=origin+np.array([0.,-1.6,0.])
    if a.cargo_probe:
        origin=np.r_[layout['docks_xy_yaw']['bin'][:2],0.]
        initial_yaw=layout['docks_xy_yaw']['bin'][2]
    (out/'layout.json').write_text(json.dumps(layout,indent=2))
    UsdLux.DomeLight.Define(stage,'/World/Light').CreateIntensityAttr(1000.)
    add_reference_to_stage(info['asset'],'/World/Spot')
    drive_audit=[]
    for prim in stage.Traverse():
        if str(prim.GetPath()).startswith('/World/Spot') and prim.IsA(UsdPhysics.RevoluteJoint):
            existing=prim.HasAPI(UsdPhysics.DriveAPI,'angular')
            drive=UsdPhysics.DriveAPI.Apply(prim,'angular');drive.CreateTypeAttr('force')
            isarm=prim.GetName().startswith('arm0_')
            drive.CreateStiffnessAttr(300. if isarm else 60.);drive.CreateDampingAttr(15. if isarm else 1.5)
            drive.CreateMaxForceAttr(35. if isarm else 115.)
            drive_audit.append(dict(joint=str(prim.GetPath()),had_drive=existing,
                properties={attr.GetName():str(attr.Get()) for attr in prim.GetAttributes() if 'velocity' in attr.GetName().lower() or 'friction' in attr.GetName().lower()}))
            if isarm:PhysxSchema.PhysxJointAPI.Apply(prim).CreateJointFrictionAttr(.05)
    (out/'drive_audit.json').write_text(json.dumps(drive_audit,indent=2))
    # Select the physical trunk as the floating root. Do not pin it to the world.
    for prim in stage.Traverse():
        if str(prim.GetPath()).startswith('/World/Spot') and prim.HasAPI(UsdPhysics.ArticulationRootAPI):
            prim.RemoveAPI(UsdPhysics.ArticulationRootAPI)
    baseprim=stage.GetPrimAtPath('/World/Spot/base')
    UsdPhysics.ArticulationRootAPI.Apply(baseprim)
    art=PhysxSchema.PhysxArticulationAPI.Apply(baseprim)
    art.CreateEnabledSelfCollisionsAttr(False);art.CreateSolverPositionIterationCountAttr(12);art.CreateSolverVelocityIterationCountAttr(4)
    art.CreateSleepThresholdAttr(0.)
    robot=world.scene.add(SingleArticulation('/World/Spot',name='spot',position=np.array([0,0,.485])))
    body=world.scene.add(SingleRigidPrim('/World/Spot/base',name='body'))
    wrist=world.scene.add(SingleRigidPrim('/World/Spot/arm0_link_wr1',name='wrist'))
    mat=UsdShade.Material.Define(stage,'/World/Friction')
    pm=UsdPhysics.MaterialAPI.Apply(mat.GetPrim());pm.CreateStaticFrictionAttr(1.0);pm.CreateDynamicFrictionAttr(.8);pm.CreateRestitutionAttr(0.)
    if a.workshop:UsdShade.MaterialBindingAPI.Apply(stage.GetPrimAtPath('/World/Ground')).Bind(mat,UsdShade.Tokens.strongerThanDescendants,'physics')
    # This shipped asset includes arm visuals and joints but no arm collisions.
    # Audit instance proxies too, and author collisions only on this stage.
    original_arm_colliders=[str(p.GetPath()) for p in Usd.PrimRange(stage.GetPseudoRoot(),Usd.TraverseInstanceProxies())
        if '/Spot/arm0_' in str(p.GetPath()) and p.HasAPI(UsdPhysics.CollisionAPI)]
    repaired=[]
    if not original_arm_colliders:
        for prim in list(stage.Traverse()):
            if '/Spot/arm0_' in str(prim.GetPath()) and prim.IsInstance():prim.SetInstanceable(False)
        for prim in list(stage.Traverse()):
            if '/Spot/arm0_' not in str(prim.GetPath()) or not prim.IsA(UsdGeom.Mesh):continue
            UsdPhysics.CollisionAPI.Apply(prim)
            UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr('convexDecomposition')
            api=PhysxSchema.PhysxCollisionAPI.Apply(prim);api.CreateContactOffsetAttr(.001);api.CreateRestOffsetAttr(0.)
            UsdShade.MaterialBindingAPI.Apply(prim).Bind(mat,UsdShade.Tokens.strongerThanDescendants,'physics')
            repaired.append(str(prim.GetPath()))
    (out/'arm_collision_audit.json').write_text(json.dumps(dict(original=original_arm_colliders,added_convex_decomposition=repaired),indent=2))
    if not original_arm_colliders and not repaired:raise RuntimeError('No usable arm collision meshes')
    def box(path,pos,size,color,dynamic=False,mass=.1):
        c=UsdGeom.Cube.Define(stage,path);c.CreateSizeAttr(1.);c.AddTranslateOp().Set(Gf.Vec3d(*pos));c.AddScaleOp().Set(Gf.Vec3d(*size))
        c.CreateDisplayColorAttr([Gf.Vec3f(*color)]);prim=c.GetPrim();UsdPhysics.CollisionAPI.Apply(prim)
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(mat,UsdShade.Tokens.weakerThanDescendants,'physics')
        phys=PhysxSchema.PhysxCollisionAPI.Apply(prim);phys.CreateContactOffsetAttr(.001);phys.CreateRestOffsetAttr(0.)
        if dynamic:
            UsdPhysics.RigidBodyAPI.Apply(prim);UsdPhysics.MassAPI.Apply(prim).CreateMassAttr(mass)
        return prim
    tray_center=np.array([-.10,.08,.15]);tray_size=np.array([.32,.28])
    for name,offset,size in [('Floor',[0,0,0],[.34,.30,.012]),('Front',[.17,0,.0275],[.012,.30,.055]),('Rear',[-.17,0,.0275],[.012,.30,.055]),('Left',[0,.15,.0275],[.34,.012,.055]),('Right',[0,-.15,.0275],[.34,.012,.055])]:
        box('/World/Spot/base/Tray'+name,tray_center+offset,size,[.12,.5,.25])
    for side in [-1,1]:box('/World/Spot/base/TrayMount'+str(side).replace('-','m'),tray_center+[0,side*.09,-.025],[.22,.025,.05],[.15,.17,.18])
    # A rigidly bolted 0.45 kg carrier; include mass, COM and parallel-axis inertia.
    massapi=UsdPhysics.MassAPI(baseprim);oldmass=float(massapi.GetMassAttr().Get())
    oldcom=np.array(massapi.GetCenterOfMassAttr().Get());oldinertia=np.array(massapi.GetDiagonalInertiaAttr().Get())
    added=.45;com=(oldmass*oldcom+added*tray_center)/(oldmass+added)
    massapi.GetMassAttr().Set(oldmass+added);massapi.GetCenterOfMassAttr().Set(Gf.Vec3f(*com))
    delta=tray_center-oldcom;parallel=added*(np.dot(delta,delta)-delta**2)
    massapi.GetDiagonalInertiaAttr().Set(Gf.Vec3f(*(oldinertia+parallel+added*np.array([.26**2+.09**2,.30**2+.09**2,.30**2+.26**2])/12)))
    from carrier import install as install_carrier
    carrier_config=install_carrier(stage,tray_center,a.carrier_style)
    (out/'carrier.json').write_text(json.dumps(carrier_config,indent=2))
    def scrap(path,pos,kind):
        prim=UsdGeom.Xform.Define(stage,path).GetPrim()
        UsdGeom.Xformable(prim).AddTranslateOp().Set(Gf.Vec3d(*pos))
        UsdPhysics.RigidBodyAPI.Apply(prim);UsdPhysics.MassAPI.Apply(prim).CreateMassAttr(.06)
        if kind=='spool':
            for name,radius,height,z in [('Core',.019,.10,0),('LowerRim',.027,.009,-.045),('UpperRim',.027,.009,.045)]:
                cyl=UsdGeom.Cylinder.Define(stage,path+'/'+name)
                cyl.CreateRadiusAttr(radius);cyl.CreateHeightAttr(height);cyl.CreateAxisAttr('Z')
                cyl.AddTranslateOp().Set(Gf.Vec3d(0,0,z));cyl.CreateDisplayColorAttr([Gf.Vec3f(.95,.42,.045)])
                UsdPhysics.CollisionAPI.Apply(cyl.GetPrim())
                UsdShade.MaterialBindingAPI.Apply(cyl.GetPrim()).Bind(mat,UsdShade.Tokens.strongerThanDescendants,'physics')
        else:
            for name,pos,size in [('Web',[0,0,0],[.038,.04,.10]),('Lower',[0,0,-.043],[.05,.07,.014]),('Upper',[0,0,.043],[.05,.07,.014])]:
                box(path+'/'+name,pos,size,[.83,.77,.58])
        return world.scene.add(SingleRigidPrim(path,name=path.rsplit('/',1)[-1]))
    initial=np.asarray(layout['materials'][0])
    obj=scrap('/World/Material',initial,a.material);objects=[obj]
    if a.items==2:objects.append(scrap('/World/MaterialB',layout['materials'][1],'foam' if a.material=='spool' else 'spool'))
    # A functional part on a marked workstation is not cleanup waste.
    box('/World/KeepPartStand',origin+[.9,.52,.15],[.30,.25,.30],[.16,.22,.26])
    box('/World/KeepPart',origin+[.9,.52,.34],[.07,.09,.08],[.1,.4,.8])
    bin_center=np.asarray(layout['bin_center']);bin_size=np.array([.34,.34]);bh=.13
    for name,offset,size in [('Base',[0,0,0],[.36,.36,.02]),('Front',[.18,0,bh/2],[.02,.36,bh]),('Rear',[-.18,0,bh/2],[.02,.36,bh]),('Left',[0,.18,bh/2],[.36,.02,bh]),('Right',[0,-.18,bh/2],[.36,.02,bh])]:
        box('/World/Bin'+name,bin_center+offset,size,[.15,.35,.65])
    box('/World/BinStand',bin_center+[0,0,-.14],[.32,.32,.26],[.25,.27,.3])
    import sys
    sys.path.insert(0,str(ROOT.parents[1]))
    from factory.layout_assets import Assets
    signs=Assets(stage)
    signs.label('/World/Signs/CleanupBin','SCRAP COLLECTION',bin_center+[0,-.192,.04],.34,.10)
    signs.label('/World/Signs/CleanupKeep','KEEP / PART',origin+[.9,.388,.23],.29,.09)
    workshop_shelves={}
    if a.workshop:
        for old in objects:world.scene.remove_object(old.name,registry_only=True)
        from workshop_scene import install as install_workshop
        objects,workshop_shelves=install_workshop(stage,world,layout,box,signs)
        obj=objects[0]
    camera=Camera('/World/Overview',resolution=(960,720),frequency=30)
    task_camera=Camera('/World/CleanupTaskCamera',resolution=(640,480))
    cargo_camera=Camera('/World/CleanupCargoCamera',resolution=(640,480))
    from isaacsim.core.api.sensors import RigidContactView
    grasp_contacts=RigidContactView(['/World/Spot/arm0_link_wr1','/World/Spot/arm0_link_fngr'],
        filter_paths_expr=[['/World/Material','/World/MaterialB']]*2 if a.workshop else [['/World/Material.*'],['/World/Material.*']],
        max_contact_count=128,disable_stablization=False)
    world.reset();grasp_contacts.initialize(world.physics_sim_view)
    robot.set_world_pose(origin+np.array([0.,0.,.485]),np.array([math.cos(initial_yaw/2),0,0,math.sin(initial_yaw/2)]))
    if a.cargo_probe:
        obj.set_world_pose(origin+[0,0,.485]+rot('z',initial_yaw)@(tray_center+[-.09,0,.06]))
        obj.set_linear_velocity(np.zeros(3));obj.set_angular_velocity(np.zeros(3))
    names=robot.dof_names;idx={n:i for i,n in enumerate(names)}
    legs=np.array([idx[n] for n in info['bare_names']]);arms=np.array([idx[n] for n in ARM]);grip=idx['arm0_f1x']
    q=robot.get_joint_positions();q[legs]=np.asarray(info['defaults']);stow=np.array([0.,-2.60,2.63,0.,-.14,0.]);q[arms]=stow;q[grip]=-1.50
    kp=np.full(len(q),300.);kd=np.full(len(q),15.);kp[legs]=60.;kd[legs]=1.5;kp[grip]=35.;kd[grip]=1.0
    robot.get_articulation_controller().set_gains(kp,kd)
    effort=np.full(len(q),35.);effort[legs]=info['robot_props'][0];effort[grip]=12.
    robot._articulation_view.set_max_efforts(effort[None,:])
    (out/'actuator_limits.json').write_text(json.dumps(dict(names=names,
        original_max_velocities=robot._articulation_view.get_joint_max_velocities().tolist(),
        kp=kp.tolist(),kd=kd.tolist(),effort=effort.tolist()),indent=2))
    velocities=np.full(len(q),1.5);velocities[legs]=100.;velocities[grip]=2.
    robot._articulation_view.set_max_joint_velocities(velocities[None,:])
    robot.set_joint_positions(q);robot.set_joint_velocities(np.zeros(len(q)));robot.apply_action(ArticulationAction(joint_positions=q))
    camera.initialize();camera.set_clipping_range(.05,20.);camera.set_focal_length(2.);camera.set_horizontal_aperture(2.5)
    for cam in (task_camera,cargo_camera):
        cam.initialize();cam.set_clipping_range(.05,10.);cam.set_focal_length(2.);cam.set_horizontal_aperture(3.2)
        cam.add_distance_to_image_plane_to_frame()
    # 90-degree horizontal field of view covers near-floor scraps at the edge
    # of the service area after normal docking error. Cargo camera is unchanged.
    task_camera.set_focal_length(1.6)
    if a.preview_only:
        # Flush articulation poses from physics to the renderer after reset.
        for _ in range(20):world.step(render=True)
        views={'carrier_closeup':([-.75,-.70,1.35],[-.10,.08,.64]),
               'carrier_robot':([1.35,-1.50,1.35],[0.,.02,.45])}
        for name,(eye,look) in views.items():
            set_camera_view(eye=origin+np.asarray(eye),target=origin+np.asarray(look),camera_prim_path='/World/Overview')
            for _ in range(32):world.render()
            rgba=camera.get_rgba()
            if rgba is None or not rgba.size:raise RuntimeError('No carrier preview image')
            Image.fromarray(rgba[:,:,:3]).save(out/(name+'.png'))
        stage.GetRootLayer().Export(str(out/'scene.usda'))
        status('preview_completed',carrier=carrier_config,task_executed=False)
        return
    bbox=UsdGeom.BBoxCache(Usd.TimeCode.Default(),[UsdGeom.Tokens.default_,UsdGeom.Tokens.render,UsdGeom.Tokens.proxy])
    bounds={};colliders=[]
    for prim in stage.Traverse():
        if str(prim.GetPath()).startswith('/World/Spot') and prim.HasAPI(UsdPhysics.CollisionAPI):colliders.append(str(prim.GetPath()))
    (out/'colliders.json').write_text(json.dumps(colliders,indent=2))
    for name in ['arm0_link_wr1','arm0_link_fngr']:
        b=bbox.ComputeUntransformedBound(stage.GetPrimAtPath('/World/Spot/'+name)).ComputeAlignedRange()
        bounds[name]={'min':list(b.GetMin()),'max':list(b.GetMax())}
        if a.cargo_probe:
            link=stage.GetPrimAtPath('/World/Spot/'+name)
            vertices=[]
            for prim in Usd.PrimRange(link):
                if prim.IsA(UsdGeom.Mesh):
                    m=UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
                    inv=UsdGeom.Xformable(link).ComputeLocalToWorldTransform(Usd.TimeCode.Default()).GetInverse()
                    vertices.extend([list(inv.Transform(m.Transform(Gf.Vec3d(*p)))) for p in UsdGeom.Mesh(prim).GetPointsAttr().Get()])
            (out/(name+'_vertices.json')).write_text(json.dumps(vertices))
    (out/'gripper_bounds.json').write_text(json.dumps(bounds,indent=2))
    set_camera_view(eye=origin+[3.3,-3.2,2.8],target=origin+[.65,.7,.45],camera_prim_path='/World/Overview')
    if a.workshop and live:
        from omni.kit.viewport.utility import get_active_viewport
        get_active_viewport().set_active_camera('/World/Overview')
    url=json.loads((ROOT/'asset.json').read_text())['asset'].split('/Isaac/Robots/')[0]+'/Isaac/Samples/Policies/Spot_Policies/spot_policy.pt'
    policy_source=a.spot_policy or io.BytesIO(bytes(omni.client.read_file(url)[2]))
    policy=torch.jit.load(policy_source,map_location='cpu').eval()
    defaults=np.asarray(info['defaults']);last=np.zeros(12);legtargets=defaults.copy()
    def rotation(quat):return Rotation.from_quat(np.asarray(quat)[[1,2,3,0]]).as_matrix()
    def base():
        pos,quat=body.get_world_pose();return np.asarray(pos),rotation(quat)
    def tcp():
        pos,quat=wrist.get_world_pose();return np.asarray(pos)+rotation(quat)@TCP
    def localobj():
        pos,r=base();return r.T@(obj.get_world_pose()[0]-pos)
    down=rot('y',math.pi/2)
    from mission import run_mission
    context=locals();context['live']=live
    run_mission(context,a,out,status,began)
    if live:live.hold(world.render)
try:main()
except BaseException as exc:
    error=traceback.format_exc();print(error,flush=True);(out/'error.txt').write_text(error);status('failed',error=repr(exc))
finally:app.close()
