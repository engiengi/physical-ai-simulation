"""Actual PI05 industrial carton -> iw.hub tote -> RTX/AMCL/Nav2 shipping.

An explicitly selected preloaded transport experiment can verify AMR separately.
It never substitutes for a failed learned loading episode or counts as VLA success.
"""
import argparse,json,sys,time,urllib.request,hashlib,base64,os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--output',required=True)
p.add_argument('--prepare-only',action='store_true',help='Build and export the training scene without model servers or a rollout')
p.add_argument('--mode',choices=['learned-load-dispatch','transport-preloaded'],default='learned-load-dispatch')
p.add_argument('--episodes',type=int,default=6);p.add_argument('--steps',type=int,default=400)
p.add_argument('--seed',type=int,default=42);p.add_argument('--carton-size',type=float,nargs=3,default=[.16,.06,.08])
p.add_argument('--policy-url',default='http://127.0.0.1:18765')
p.add_argument('--groot-policy-url',default='http://127.0.0.1:18769')
p.add_argument('--groot-execution-horizon',type=int,default=50,choices=range(1,51),
               help='Execute this many learned actions before observing again; no action interpolation or task controller')
p.add_argument('--groot-wait-command',choices=['stop','continue-bounded'],default='stop',
               help='Diagnostic: keep the preceding learned base command for at most 0.2 sim s during inference; physics always advances')
p.add_argument('--retry-fixture',help='Explicit documented operator re-fixturing after a failed loading trial')
p.add_argument('--gui',action='store_true');p.add_argument('--hold-gui',action='store_true')
p.add_argument('--record-video',action=argparse.BooleanOptionalAction,default=None,help='Optionally record a replay; live GUI defaults to no recording')
p.add_argument('--livestream',action='store_true',help='Stream this running experiment and Isaac Sim UI over WebRTC')
p.add_argument('--wait-for-start',action='store_true',help='Wait for the Start button in the live Isaac Sim window')
p.add_argument('--inspection',action='store_true',help='Actual Cosmos at the industrial picking nest before VLA')
p.add_argument('--inspection-two-views',action='store_true',help='Both opposite views must be good; any defect blocks loading')
p.add_argument('--student-fault',choices=['none','inspection-unavailable'],default='none',help='Exercise fault: withhold inspection input; never forge a model decision')
p.add_argument('--inspection-active',action='store_true',help='Move the inspection Franka with a fixed wrist RGB camera; five physical views and Cosmos facts')
p.add_argument('--patrol',action='store_true',help='Independent learned Go2 patrol and camera zone alerts')
p.add_argument('--g1',action='store_true',help='Require actual GR00T shelf supply and physical conveyor handoffs')
p.add_argument('--groot-episodes',type=int,default=8);p.add_argument('--groot-actions',type=int,default=2000)
p.add_argument('--wide-jaws',action='store_true',help='Explicit 23 cm simulated tooling for the standard 20 cm G1 carton')
p.add_argument('--large-tote',action='store_true',help='Physical 40 x 36 cm tote for 20 cm cartons')
p.add_argument('--arm-height-offset',type=float,default=0.,help='Physical pedestal extension in metres; policy and action contract unchanged')
p.add_argument('--vacuum-tool',action='store_true',help='PI05-actuated official Surface Gripper; explicit alternative to parallel jaws')
p.add_argument('--route',choices=['short','shipping','survey'],default='short')
p.add_argument('--map-provenance')
p.add_argument('--map-calibration')
p.add_argument('--odometry',choices=['wheel','simulator'],default='wheel')
p.add_argument('--sensor-localization',action='store_true')
p.add_argument('--sensor-handoffs',action='store_true')
p.add_argument('--production-fixtures',action='store_true')
p.add_argument('--wide-supply-apron',action='store_true',help='Physical receiving apron; acceptance derived from its support rectangle and carton dimensions')
p.add_argument('--carton-clearance-guides',action='store_true',help='Physical inspection guide gap exceeds carton XY diagonal by 3 cm; receiver and learned targets unchanged')
p.add_argument('--runtime-profile',choices=['baseline','optimized'],default='baseline')
p.add_argument('--scene-style',choices=['baseline','industrial','industrial_detail'],default='baseline')
p.add_argument('--camera-latency',choices=['pipelined','zero'],default='pipelined')
p.add_argument('--localization-map',default='/factory/maps/factory_v2.yaml')
p.add_argument('--two-jobs',action='store_true',help='Normal GR00T supply through shipping, then torn GR00T supply through physical reject')
p.add_argument('--torn-style',choices=['open_top','side_tear','open_cut_top'],default='open_top')
p.add_argument('--patrol-profile',help='Calm outer-perimeter navigation/actor profile; unchanged RL policy')
p.add_argument('--supply-retry-layouts',help='Explicit small initial approach variations between GR00T trials')
p.add_argument('--supply-contact-evidence',action='store_true',help='Contact evidence; also used as the release gate with --sensor-handoffs')
p.add_argument('--supply-inspection-only',action='store_true',help='Independent GR00T supply / Cosmos / reject experiment; no loading or dispatch claim')
p.add_argument('--supply-carton-variant',choices=['normal','torn'],default='normal')
p.add_argument('--capture-upright-supply',action='store_true',
               help='For independent capture only, retry a physically delivered but sideways carton; no change to policy actions')
p.add_argument('--capture-max-supply-seconds',type=float,default=0.,
               help='Optional capture selection bound including warmup; physical success is still recorded independently')
p.add_argument('--nav2',action='store_true');a=p.parse_args()
if a.gui and a.livestream:p.error('Choose local --gui or remote --livestream')
if a.wait_for_start and not (a.gui or a.livestream):p.error('--wait-for-start requires --gui or --livestream')
view_enabled=a.gui or a.livestream
record_video=(not view_enabled) if a.record_video is None else a.record_video
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from factory.evidence import Evidence,FrameRecorder,save_rgb
out=Path(a.output)
if (out/'events.jsonl').exists():raise RuntimeError('Choose a new evidence directory')
if a.mode=='transport-preloaded' and not a.nav2:raise ValueError('Transport experiment requires Nav2')
if a.g1 and (a.mode!='learned-load-dispatch' or not a.inspection):raise ValueError('Full supply requires learned loading and Cosmos inspection')
if a.production_fixtures and not (a.g1 and a.sensor_handoffs):raise ValueError('Production fixtures require the full G1 line with RGB-D handoffs')
if a.wide_supply_apron and not a.production_fixtures:raise ValueError('Receiving apron requires production fixtures')
if a.carton_clearance_guides and not a.production_fixtures:raise ValueError('Clearance guides require production fixtures')
if a.two_jobs and not a.g1:raise ValueError('Two jobs require actual GR00T supply')
if a.inspection_active and not (a.g1 and a.inspection):
    raise ValueError('Active inspection uses the conveyor inspection station; enable --g1 --inspection')
if a.supply_inspection_only and (not a.g1 or a.two_jobs or a.patrol or a.nav2):
    raise ValueError('Independent supply experiment requires G1, with no two-job/patrol/Nav2 scope')
if a.supply_carton_variant!='normal' and not a.supply_inspection_only:
    raise ValueError('A torn first carton is only supported in the independent supply experiment')
if a.capture_upright_supply and not a.supply_inspection_only:
    raise ValueError('Upright capture selection is separate from the production acceptance gate')
if a.capture_max_supply_seconds and (not a.supply_inspection_only or a.capture_max_supply_seconds<=0):
    raise ValueError('Duration selection is for independent video capture only')
if a.sensor_handoffs and (not all(abs(v-.2)<1e-6 for v in a.carton_size) or (a.g1 and not a.supply_contact_evidence)):
    raise ValueError('RGB-D profile requires 20 cm cartons and G1 contact evidence')
if a.vacuum_tool and a.wide_jaws:raise ValueError('Choose one gripper hardware condition')
health=None;groot_health=None
if a.g1 and not a.prepare_only:
    # A service startup error is not a learned-policy failure. Check readiness
    # before allocating the simulator and keep the exact checkpoint identity.
    with urllib.request.urlopen(a.groot_policy_url,timeout=10) as response:groot_health=json.load(response)
    if not groot_health.get('ready') or groot_health.get('seed_control')!='torch_numpy_python_per_trial':
        raise RuntimeError('Start the audited GR00T service before the supply run')
if a.mode=='learned-load-dispatch' and not a.supply_inspection_only and not a.prepare_only:
    with urllib.request.urlopen(a.policy_url+'/health',timeout=5) as response:health=json.load(response)
    if health.get('seed_control')!='per_episode_torch_numpy_v1' or health.get('image_convention')!='isaac_top_left_to_libero_opengl_v1':
        raise RuntimeError('Start the audited PI05 server')
e=Evidence(out,'independent GR00T supply and Cosmos inspection; no loading/dispatch claim' if a.supply_inspection_only else 'independent preloaded carton transport and sensor patrol; no VLA loading claim' if a.mode=='transport-preloaded' else 'industrial carton learned loading and mandatory mobile dispatch')
if groot_health:(out/'groot_model_identity.json').write_text(json.dumps(groot_health,indent=2))
from isaacsim import SimulationApp
kit_args=(['--/app/hydraEngine/waitIdle=1','--/app/updateOrder/checkForHydraRenderComplete=1000',
           '--/exts/isaacsim.ros2.bridge/publish_multithreading_disabled=1'] if a.camera_latency=='zero' else [])
if a.livestream:
    for key,value in [('publicIp',os.environ.get('ISAACSIM_HOST','')),
                      ('signalPort',os.environ.get('ISAACSIM_SIGNAL_PORT','49100')),
                      ('streamPort',os.environ.get('ISAACSIM_STREAM_PORT','47998'))]:
        if value:kit_args.append(f'--/exts/omni.kit.livestream.app/primaryStream/{key}={value}')
    kit_args.append('--/exts/omni.services.livestream.session/quitOnSessionEnded=false')
app=SimulationApp({'headless':not a.gui,'hide_ui':not view_enabled,
    'renderer':'RaytracedLighting','anti_aliasing':0,'window_width':1600,'window_height':900,
    'extra_args':kit_args})
try:
    import numpy as np,omni.usd,carb
    if a.livestream:
        from isaacsim.core.utils.extensions import enable_extension
        enable_extension('omni.kit.livestream.app')
        app.update()
    e.event('render_pipeline_contract',mode=a.camera_latency,
            wait_idle=carb.settings.get_settings().get('/app/hydraEngine/waitIdle'),
            render_complete_order=carb.settings.get_settings().get('/app/updateOrder/checkForHydraRenderComplete'),
            physics_dt_s=.005,render_dt_s=.05,video_fps=20)
    from pxr import UsdPhysics,UsdShade,PhysxSchema,Gf
    if a.nav2:
        from isaacsim.core.utils.extensions import enable_extension
        enable_extension('isaacsim.ros2.bridge');app.update()
    from isaacsim.core.api import World
    from isaacsim.core.prims import SingleRigidPrim,SingleArticulation,XFormPrim
    from isaacsim.core.utils.stage import open_stage
    from isaacsim.core.utils.types import ArticulationAction
    from isaacsim.core.utils.viewports import set_camera_view
    from isaacsim.robot.manipulators.examples.franka import Franka,KinematicsSolver
    from isaacsim.sensors.camera import Camera
    from factory.industrial_cell import build_cell,cargo_geometry
    from factory.pi05_frames import LiberoFrames
    from factory.vla_loading import try_pi05
    from factory.cargo_metrics import relative_position
    from factory.inspection_layout import INSPECTION_X
    inspection_stop_x=INSPECTION_X if a.inspection_active else -1.25
    open_stage('/factory/scenes/factory_v2.usda');stage=omni.usd.get_context().get_stage()
    config=build_cell(stage,tuple(a.carton_size))
    retry_fixture=json.loads(Path(a.retry_fixture).read_text()) if a.retry_fixture else None
    if retry_fixture:
        if not a.g1 or not np.allclose(a.carton_size,retry_fixture['carton_size_m']):
            raise ValueError('Retry fixture is only for its specified full-scenario carton')
        if np.linalg.norm(retry_fixture['xy_offset_from_nominal_m'])>.03:
            raise ValueError('Retry fixture offset must stay within the actual picking nest')
        config['retry_fixture']=retry_fixture
    if a.large_tote:
        from factory.industrial_cell import enlarge_loading_tote
        enlarge_loading_tote(stage,config)
    vacuum=None
    if a.vacuum_tool:
        from isaacsim.core.utils.extensions import enable_extension
        enable_extension('isaacsim.robot.surface_gripper');app.update()
        from factory.vacuum_tool import build_vacuum_tool,VacuumTool
        config['gripper_tooling']=build_vacuum_tool(stage)
    if a.arm_height_offset:
        from factory.industrial_cell import raise_loading_mount
        raise_loading_mount(stage,config,a.arm_height_offset)
    if a.wide_jaws:
        from factory.industrial_cell import extend_loading_jaws
        config['gripper_tooling']=extend_loading_jaws(stage)
    supply_config=None;alignment_config=None;loading_aligner=None
    if a.g1:
        from factory.full_supply import build_supply,align_loading_to_line,clear_loading_dock,SupplyConveyor,INSTRUCTION
        align_loading_to_line(stage,config)
        clear_loading_dock(stage,config)
        supply_config=build_supply(stage,config,a.carton_size)
        config.update(supply=supply_config,product_origin='center',source_is_independent_picking_nest=False)
        if a.production_fixtures:
            from factory.production_fixtures import install,LoadingAligner
            alignment_config=install(stage,config,inspection_stop_x=inspection_stop_x,wide_receiver=a.wide_supply_apron,carton_clearance=a.carton_clearance_guides)
            loading_aligner=LoadingAligner(stage,alignment_config,e.event)
    reject_config=None;reject_result=None;production_jobs=[]
    if a.supply_inspection_only:
        from factory.reject_station import torn_carton,build_reject_station,RejectStation
        if a.supply_carton_variant=='torn':
            stage.RemovePrim('/World/Products/industrial_carton_000')
            torn_carton(stage,'industrial_carton_000',a.carton_size,supply_config['source_quaternion'],style=a.torn_style)
        # The normal capture uses the same installed reject hardware as the
        # damaged capture and full production line. Variant changes the carton,
        # not the visual environment observed by the learned supply policy.
        if a.inspection_active:
            from factory.arm_reject import build_arm_reject_station,ArmReject
            reject_config=build_arm_reject_station(stage,config['source_position'][2]-.004)
        else:
            reject_config=build_reject_station(stage,config['source_position'][2]-.004,layout='at_inspection')
        reject_config['requires_arm_clearance']=a.inspection_active
        config['reject_station']=reject_config
    if a.two_jobs:
        from factory.reject_station import torn_carton,build_reject_station,RejectStation
        torn_carton(stage,'industrial_carton_001',a.carton_size,supply_config['source_quaternion'],style=a.torn_style)
        if a.inspection_active:
            from factory.arm_reject import build_arm_reject_station,ArmReject
            reject_config=build_arm_reject_station(stage,config['source_position'][2]-.004)
        else:
            reject_config=build_reject_station(stage,config['source_position'][2]-.004,layout='at_inspection')
        reject_config['requires_arm_clearance']=a.inspection_active
        config['reject_station']=reject_config
    patrol_profile=json.loads(Path(a.patrol_profile).read_text()) if a.patrol_profile else None
    supply_layouts=json.loads(Path(a.supply_retry_layouts).read_text()) if a.supply_retry_layouts else None
    if supply_layouts:
        layout_groups=[supply_layouts['layouts'],*supply_layouts.get('by_variant',{}).values()]
        if any(not group for group in layout_groups):raise ValueError('Retry layout groups must not be empty')
        for layout in [item for group in layout_groups for item in group]:
            if np.linalg.norm(layout['robot_xy_offset_m'])>.06 or abs(layout['robot_yaw_offset_rad'])>.08:
                raise ValueError('Supply approach variation exceeds declared initialization range')
    config['supply_retry_layouts']=supply_layouts
    config['groot_execution_horizon']=a.groot_execution_horizon
    config['groot_wait_command']=a.groot_wait_command
    if a.sensor_localization and patrol_profile:patrol_profile['localization']='actual RTX LiDAR / RF2O / AMCL; saved-map localization, not frontier exploration'
    config.update(two_jobs_requested=a.two_jobs,patrol_profile=patrol_profile)
    config['torn_style']=a.torn_style
    config.update(supply_inspection_only=a.supply_inspection_only,supply_carton_variant=a.supply_carton_variant)
    config['capture_upright_supply']=a.capture_upright_supply
    config['inspection_two_views']=a.inspection_two_views and not a.inspection_active
    config['inspection_active']=a.inspection_active
    if a.inspection_active:
        from factory.active_inspection import install_station,mount_camera,ActiveInspection,CAMERA
        config['active_inspection_station']=install_station(stage)
    supply_contacts=None
    if a.supply_contact_evidence:
        from factory.supply_contacts import SupplyContacts
        supply_contacts=SupplyContacts(stage,['/World/Products/industrial_carton_000']+
            (['/World/Products/industrial_carton_001'] if a.two_jobs else []),e.event)
    config['supply_contact_evidence']=a.supply_contact_evidence
    routes=json.loads(Path('/factory/configs/warehouse_routes.json').read_text())
    route=routes[a.route] if a.route!='short' else [[*config['dispatch_goal'],0.]]
    if a.g1:
        # Leave the inline loading dock straight before turning: rotating here
        # sweeps the rear tote toward the conveyor support. Nav2 computes and
        # executes this waypoint with its normal collision monitor enabled.
        route=[[6.2,config['amr_chassis_initial_position'][1],0.],*route]
        config['dock_exit']='Nav2 straight departure waypoint before warehouse route; no direct wheel override'
    config.update(route_profile=a.route,dispatch_route=route,dispatch_goal=route[-1][:2])
    if a.route!='short':
        from factory.layout_assets import Assets
        art=Assets(stage)
        art.label('/World/Signs/RemoteShipping','P03  NORTH SHIPPING / PARTS CONSOLIDATION',[-3.,14.,.015],5.,.5,floor=True)
    from factory.scene_dressing import install,physics_signature
    signature=physics_signature(stage)
    config['scene_dressing']=install(stage,a.scene_style)
    if signature!=physics_signature(stage):raise RuntimeError('Scene dressing changed task physics')
    # Keep a full five-robot authored layout; active trial uses two robots only.
    stage.GetRootLayer().Export(str(out/'full_factory_layout.usda'))
    for name in ['G1']+([] if a.patrol else ['Go2'])+([] if a.inspection else ['InspectionFranka']):
        stage.RemovePrim('/World/Robots/'+name)
    for prim in list(stage.Traverse()):
        if '/LoadingFranka/' in str(prim.GetPath()) and prim.IsInstanceable():prim.SetInstanceable(False)
    carb.settings.get_settings().set_int('/persistent/physics/numThreads',4)
    world=World(stage_units_in_meters=1,physics_dt=.005,rendering_dt=.05)
    world.get_physics_context().enable_fabric(True)
    material=UsdShade.Material.Define(stage,'/World/Looks/IndustrialGraspFriction')
    mat=UsdPhysics.MaterialAPI.Apply(material.GetPrim());mat.CreateStaticFrictionAttr(1.2);mat.CreateDynamicFrictionAttr(1.)
    for prim in stage.Traverse():
        if any(s in str(prim.GetPath()) for s in ['/industrial_carton_','/panda_leftfinger/','/panda_rightfinger/','/IndustrialTopModule/']) and prim.HasAPI(UsdPhysics.CollisionAPI):
            UsdShade.MaterialBindingAPI.Apply(prim).Bind(material,UsdShade.Tokens.weakerThanDescendants,'physics')
            shape=PhysxSchema.PhysxCollisionAPI.Apply(prim);shape.CreateContactOffsetAttr(.001);shape.CreateRestOffsetAttr(0.)
    arm=world.scene.add(Franka('/World/Robots/LoadingFranka',name='loading_franka'))
    amr=world.scene.add(SingleArticulation('/World/Robots/ShippingAMR/Model',name='shipping_amr'))
    # Author the first product pose before reset/Fabric initialization. A newly
    # built damaged carton otherwise starts at its parking pose on first step,
    # overwriting a pre-step tensor pose write and creating a false drop trial.
    initial_product_pose={'position':np.asarray(supply_config['source_center']),
                          'orientation':np.asarray(supply_config['source_quaternion'])} if a.g1 else {}
    product=world.scene.add(SingleRigidPrim('/World/Products/industrial_carton_000',name='industrial_carton_000',**initial_product_pose))
    normal_product=product
    torn_product=world.scene.add(SingleRigidPrim('/World/Products/industrial_carton_001',name='industrial_carton_001')) if a.two_jobs else None
    g1_robot=None;g1=None;g1_head=None;g1_results=[];g1_succeeded=False;conveyor=None
    if a.g1:
        from factory.g1_homie import Homie
        from factory.g1_supply_policy import try_groot
        g1_robot=world.scene.add(SingleArticulation('/World/FactoryG1',name='g1',position=np.asarray(supply_config['robot_position']),orientation=np.asarray(supply_config['robot_quaternion'])))
        g1_head=Camera('/World/FactoryG1/head_link/PolicyCamera',resolution=(640,480))
    tray=XFormPrim(config['tray_path'])
    lift_measurement=world.scene.add(SingleRigidPrim('/World/Robots/ShippingAMR/Model/lift',name='measured_cargo_lift'))
    config['cargo_geometry_source']='actual PhysX lift rigid body + fixed tray mount, synchronized with carton; same unchanged corner tolerances'
    record=Camera('/World/IndustrialRecord',resolution=(1280,720))
    external=Camera('/World/IndustrialPolicyExternal',resolution=(256,256))
    wrist=Camera('/World/Robots/LoadingFranka/panda_hand/IndustrialWrist',resolution=(256,256))
    from factory.tasks import FactoryTasks,ObjectState
    tasks=FactoryTasks(e.event,inspection_authority='reasoner');inspection=None;inspection_arm=None;watch=None;patrol=None;active_inspector=None
    if a.inspection:
        inspection=Camera(CAMERA if a.inspection_active else '/World/IndustrialInspectionCamera',resolution=(640,480) if a.inspection_active else (1024,768))
        inspection_arm=world.scene.add(SingleArticulation('/World/Robots/InspectionFranka',name='inspection_arm'))
    if a.patrol:
        from factory.patrol_vision import PatrolVision
        from factory.go2_controller import Go2Patrol
        pose={'position':np.asarray(patrol_profile['initial_position']),'orientation':np.asarray(patrol_profile['initial_quaternion_wxyz'])} if patrol_profile else {}
        go2=world.scene.add(SingleArticulation('/World/Robots/Go2/Model',name='go2',**pose))
        watch=PatrolVision(go2,tasks,e.event,out,profile=patrol_profile)
    world.reset()
    # Complete the first PhysX/Fabric synchronization before applying any
    # per-trial reset. Otherwise first-step scene initialization can overwrite
    # both the carton pose and the declared millimetre-scale G1 offset.
    world.step(render=False)
    e.event('physics_initialization_step',recorded_as_policy_execution=False)
    if a.vacuum_tool:
        dimensions=[a.carton_size[1],a.carton_size[0],a.carton_size[2]] if a.g1 else a.carton_size
        vacuum=VacuumTool(e.event,dimensions,'center' if a.g1 else 'bottom')
    if a.g1:
        g1=Homie(g1_robot,e.event)
        g1_head.initialize();g1_head.set_focal_length(1.5);g1_head.set_horizontal_aperture(2.0955);g1_head.set_clipping_range(.1,5.)
        g1_head.set_local_pose(np.array([.04485,0,.35325]),np.array([.32651,-.62721,.62721,-.32651]),camera_axes='ros')
        conveyor=SupplyConveyor(stage,e.event,supply_config['receiver'])
    for camera in [record,external,wrist]:camera.initialize();camera.set_focal_length(2.4);camera.set_clipping_range(.01,100.)
    record.set_horizontal_aperture(2.8)
    cell_offset=np.asarray(config.get('loading_cell_offset_m',[0,0,0]))
    eye=np.array([5.1,-5.4,2.65])+cell_offset;look=np.array([2.65,-2.95,.61])+cell_offset
    set_camera_view(eye,look,camera_prim_path=record.prim_path)
    if view_enabled:set_camera_view(np.array([-6.8,-4.8,3.]) if a.g1 else eye,np.array([-4.6,-1.6,1.]) if a.g1 else look)
    mapping=LiberoFrames(*arm.get_world_pose(),profile='object')
    external.set_world_pose(*mapping.external_camera_pose(),camera_axes='usd')
    external.set_horizontal_aperture(2*2.4*np.tan(np.deg2rad(45/2)))
    wrist.set_horizontal_aperture(2*2.4*np.tan(np.deg2rad(75/2)))
    wrist.set_local_pose(np.array([.05,0,0]),np.array([0,2**-.5,2**-.5,0]),camera_axes='usd')
    initial=json.loads(Path('/factory/configs/pi05_libero_object_initial.json').read_text())
    initial_q=np.array(initial['arm_q']+np.abs(initial['gripper_qpos']).tolist())
    if a.inspection:
        if a.inspection_active:
            inspection_arm.set_joint_positions(np.array([0.,-.785,0.,-2.356,0.,1.571,.785,.015,.015]))
        inspection_q=inspection_arm.get_joint_positions().copy()
        # Hold the initial pose; active inspection later replaces these drive targets.
        inspection_arm.apply_action(ArticulationAction(joint_positions=inspection_q))
        if a.inspection_active:
            mount_camera(inspection)
            active_inspector=ActiveInspection(stage,inspection_arm,inspection,e.event)
        else:
            inspection.initialize();inspection.set_focal_length(4.8);inspection.set_horizontal_aperture(2.8)
            inspection.set_clipping_range(.01,100.)
        source=np.asarray(config['source_position']) if not a.g1 else np.array([inspection_stop_x,-2.,config['source_position'][2]])
        config['inspection_position']=source.tolist()
        if not a.inspection_active:
            set_camera_view(source+[0,-.34,.45],source+[0,0,.055],camera_prim_path=inspection.prim_path)
    if watch:
        watch.initialize();patrol=Go2Patrol(go2,e.event,cruise_speed=patrol_profile['cruise_speed_m_s'] if patrol_profile else 1.6,
            waypoints=patrol_profile['waypoints'] if patrol_profile else routes['patrol'] if a.route!='short' else None,motion_profile=patrol_profile,backend='onnx' if a.runtime_profile=='optimized' else 'torchscript',localization_pending=a.sensor_localization)
    instruction='Pick up the cardboard box and place it in the blue tray.'
    config.update(mode=a.mode,server=health,instruction=instruction,initial_joints=initial_q.tolist(),
                  reference_profile='object',seed=a.seed,maximum_episodes=a.episodes,
                  traditional_task_fallback=False,object_attachment=a.vacuum_tool,
                  attachment_model='official contact-triggered force-limited suction' if a.vacuum_tool else None,
                  initial_posture_source='measured official LIBERO object task initial state',
                  dispatch_requires_measured_load=True,nav2_requested=a.nav2,
                  independent_cell_not_full_factory=not a.g1)
    config.update(inspection_requested=a.inspection,patrol_requested=a.patrol,
                  inspection_location='conveyor station; physically driven Franka with fixed wrist camera' if a.inspection_active else 'conveyor inspection photoeye; stationary camera; arm held' if a.g1 else 'shared picking nest; stationary remote camera; inspection arm held',
                  g1_supply_requested=a.g1)
    (out/'condition.json').write_text(json.dumps(config,indent=2));e.event('industrial_condition',**config)
    stage.GetRootLayer().Export(str(out/'initial_scene.usda'))
    if a.prepare_only:
        e.finish('scene_prepared',scene='initial_scene.usda',condition='condition.json',policy_executed=False)
        raise SystemExit(0)
    nav=None
    if a.nav2:
        from factory.amr_ros import AMRROS
        provenance=json.loads(Path(a.map_provenance).read_text()) if a.map_provenance else None
        calibration=json.loads(Path(a.map_calibration).read_text()) if a.map_calibration else None
        nav=AMRROS(amr,e.event,map_provenance=provenance,survey=a.route=='survey',calibration=calibration,odometry=a.odometry,
                   initial_xy_yaw=(*config['amr_chassis_initial_position'][:2],0.),spin_budget=16 if a.runtime_profile=='optimized' else 64)
        import omni.replicator.core as rep
        rep.orchestrator.set_capture_on_play(True)
    go2_localization=None
    if a.sensor_localization and patrol:
        from factory.go2_localization import Go2Localization
        if not nav or not patrol_profile:raise ValueError('Sensor patrol needs Nav2 bridge and explicit initial pose profile')
        q=patrol_profile['initial_quaternion_wxyz'];w,x,y,z=q
        import math
        initial=[*patrol_profile['initial_position'][:2],math.atan2(2*(w*z+x*y),1-2*(y*y+z*z))]
        go2_localization=Go2Localization(go2,nav.node,e.event,out,a.localization_map,initial,calibration)
        patrol.localization=go2_localization
        if patrol_profile.get('obstacle_avoidance'):
            from factory.patrol_planner import PatrolPlanner
            patrol.route_planner=PatrolPlanner(a.localization_map,calibration or {},go2_localization,e.event,out)
        e.event('go2_navigation_source_attached',source='actual RTX / RF2O / AMCL',ground_truth_navigation=False)
        watch.localization=go2_localization
    # Allocate render products before recording the first physics frame.
    for _ in range(16):world.render()
    # Prepare Fabric's nested transform view before the rigid parent moves.
    # Late preparation after departure produced an inconsistent tray transform
    # in the independent dock diagnostic; pre-motion preparation was checked
    # against the actual lift rigid-body pose through a 90 degree turn.
    tray.get_world_poses(usd=False)
    from factory.industrial_cell import RigidMountedFrame
    tray=RigidMountedFrame(lift_measurement,tray,e.event)
    carton_sensor=None;cargo_sensor=None;reject_sensor=None
    if a.sensor_handoffs:
        from factory.carton_rgbd import ConveyorTracker,CargoRGBD,RejectRGBD
        carton_sensor=ConveyorTracker(e.event,out,belt_height=config['source_position'][2],optimized=a.runtime_profile=='optimized',inspection_x=inspection_stop_x,
                                     loading_source=config['source_position'] if not a.g1 else None)
        cargo_sensor=CargoRGBD(tray,config['tray_inner_size_m'],e.event,out)
        if reject_config:reject_sensor=RejectRGBD(reject_config,e.event,out/'reject_tracking')
        for view in carton_sensor.views:view.save_images=record_video
        cargo_sensor.save_images=record_video
        if reject_sensor:reject_sensor.save_images=record_video
        if conveyor:conveyor.observation_provider=lambda:carton_sensor.latest(world.current_time,product.name)
        for _ in range(12):world.render()
        e.event('object_handoff_authority',source='RGB-D conveyor/cargo and supply contacts',
                quality_authority='unchanged Cosmos',policy_actions='unchanged GR00T and PI05',
                reject_bin_gate='RGB-D' if reject_sensor else 'not requested')
    wheels=np.array([amr.get_dof_index(n) for n in ['left_wheel_joint','right_wheel_joint']])
    if a.runtime_profile=='optimized' and not view_enabled:
        from omni.kit.viewport.utility import get_active_viewport
        viewport=get_active_viewport()
        if viewport:viewport.updates_enabled=False
        e.event('headless_viewport_disabled',policy_cameras_preserved=True,recording_camera_preserved=True)
    from factory.timing import ComponentTiming
    timing=ComponentTiming()
    recorder=FrameRecorder();tick=0;frame=0;episode=0;results=[];patrol_hold=False;dispatch_started=False
    def geometry():
        if cargo_sensor:return cargo_sensor.latest(world.current_time)
        size=[a.carton_size[1],a.carton_size[0],a.carton_size[2]] if a.g1 else a.carton_size
        return cargo_geometry(product,tray,size,config['tray_inner_size_m'],origin='center' if a.g1 else 'bottom')
    def observed_carton():
        if not carton_sensor:return None
        if reject_sensor:
            rejected=reject_sensor.latest(world.current_time,product.name)
            if rejected:return rejected
        cargo=cargo_sensor.latest(world.current_time)
        if cargo.get('inside') and cargo.get('object_id')==product.name:
            # Station calibration used only while the AMR is docked for loading.
            return {'position':(np.asarray(config['target_position'])+np.asarray(cargo['carton_position_in_tray'])).tolist(),
                    'velocity':[cargo['relative_speed_m_s'],0.,0.]}
        return carton_sensor.latest(world.current_time,product.name)
    def load_speed():
        if cargo_sensor:
            speed=geometry().get('relative_speed_m_s')
            return float('inf') if speed is None else speed
        return float(np.linalg.norm(product.get_linear_velocity()))
    active_phase=None
    camera_modes={}
    def set_camera_mode(camera,enabled):
        if camera is None:return
        if camera_modes.get(camera.prim_path)==enabled:return
        camera._render_product.hydra_texture.set_updates_enabled(enabled)
        camera_modes[camera.prim_path]=enabled
        e.event('camera_render_schedule',camera=camera.prim_path,enabled=enabled,simulation_time_s=world.current_time)
    review_paused=a.wait_for_start
    finish_requested=False
    review_window=None
    if view_enabled:
        import omni.ui as ui
        def start_or_resume():
            global review_paused
            review_paused=False
        def finish_review():
            global finish_requested
            finish_requested=True
            (out/'gui_close.json').write_text(json.dumps({'event':'student_finish_close','elapsed_s':time.monotonic()-e.started}))
        review_window=ui.Window('Exercise 3-2 | GR00T supply' if a.supply_inspection_only else 'Factory experiment',width=380,height=180)
        with review_window.frame:
            with ui.VStack(spacing=6):
                review_label=ui.Label('Ready: inspect the scene, then click Start.' if review_paused else 'Running',word_wrap=True)
                with ui.HStack(spacing=6):
                    start_button=ui.Button('Start',clicked_fn=start_or_resume)
                ui.Label('Observe: grasp, transfer, release, stable support.',word_wrap=True)
                finish_button=ui.Button('Finish / Close',clicked_fn=finish_review,enabled=False)
    def wait_for_review():
        if not view_enabled:return
        if not app.is_running():raise RuntimeError('Live Isaac Sim window closed before completion')
        if review_paused:
            world.pause()
            waiting_started=time.monotonic()
            e.event('waiting_for_start')
            review_label.text='Ready. Inspect the scene, then click Start.'
            while review_paused and app.is_running():
                app.update();time.sleep(1/60)
            if not app.is_running():raise RuntimeError('Live Isaac Sim window closed before completion')
            world.play()
            e.event('trial_started',waiting_wall_s=time.monotonic()-waiting_started)
            start_button.enabled=False
            review_label.text='Running: GR00T supply and Cosmos inspection.' if a.supply_inspection_only else 'Running factory experiment.'
    def hold_review():
        if not (view_enabled and a.hold_gui):return
        world.pause()
        review_label.text='Completed. Inspect the results; click Finish / Close to exit.'
        start_button.enabled=False
        finish_button.enabled=True
        print('LIVE_REVIEW_COMPLETE: results saved; scene remains open',flush=True)
        while app.is_running() and not finish_requested:app.update();time.sleep(1/60)
    def policy_infer_wait(infer):
        with ThreadPoolExecutor(max_workers=1) as pool:
            future=pool.submit(infer)
            while not future.done():advance(.05,'loading_inference_hold')
            return future.result()
    def advance(seconds,phase):
        global tick,frame,patrol_hold,active_phase
        wait_for_review()
        if view_enabled and phase=='episode_settle' and active_phase!=phase:
            set_camera_view(eye,look)
        if view_enabled and phase.startswith('inspection') and not str(active_phase).startswith('inspection'):
            set_camera_view(np.array([inspection_stop_x+.15,-4.6,2.6]),np.array([inspection_stop_x,-2.,1.0]))
        if a.runtime_profile=='optimized' and phase!=active_phase:
            active_phase=phase
            set_camera_mode(g1_head,phase.startswith('g1'))
            set_camera_mode(inspection,phase.startswith('inspection'))
            # Keep the policy cameras live while inference advances physics.
            # Toggling Hydra updates every action can leave every observation on the first frame.
            for camera in [external,wrist]:set_camera_mode(camera,phase in ['learned_PI05','episode_settle','loading_inference_hold'])
            if carton_sensor:
                for view in carton_sensor.views:set_camera_mode(view.camera,not phase.startswith(('dispatch','await_nav2','patrol_finish','cargo_recheck')))
                set_camera_mode(cargo_sensor.camera,not phase.startswith(('g1','conveyor','infeed','inspection','reject')))
                if reject_sensor:set_camera_mode(reject_sensor.camera,phase.startswith('reject'))
        if (out/'STOP').exists():raise RuntimeError('Run stopped by experiment supervisor; see STOP file')
        if a.g1 and not dispatch_started:
            displacement=float(np.linalg.norm((nav.encoder.pose[:2] if a.sensor_localization and nav else amr.get_world_pose()[0][:2])-np.asarray(config['amr_chassis_initial_position'])[:2]))
            if displacement>.05:
                e.event('dock_interlock_failed',phase=phase,displacement_m=displacement,
                        reason='AMR left loading dock before authorized dispatch')
                raise RuntimeError('AMR dock displacement exceeds 5 cm before dispatch; stop production')
        for _ in range(round(seconds/.005)):
            if view_enabled and tick%10==0:wait_for_review()
            with timing.section('g1_wbc'):
                if g1 and not g1.update():raise RuntimeError('G1 fell; learned supply or completed-pose hold failed')
            if patrol:
                if go2_localization:
                    amr_estimate=nav.estimated_world_xy()
                    distance_to_amr=float(np.linalg.norm(go2_localization.pose()[:2]-amr_estimate)) if amr_estimate is not None and go2_localization.valid() else 0.
                else:distance_to_amr=float(np.linalg.norm(go2.get_world_pose()[0][:2]-amr.get_world_pose()[0][:2]))
                hold=patrol_hold
                if phase=='dispatch' and distance_to_amr<2.:hold=True
                if phase!='dispatch' or distance_to_amr>2.8:hold=False
                if hold!=patrol_hold:
                    e.event('patrol_traffic_yield',active=hold,amr_distance_m=distance_to_amr,
                            method='fleet velocity-command hold; learned RL remains active',simulation_time_s=world.current_time)
                patrol_hold=hold
                with timing.section('go2_rl_pd'):patrol.update(hold=hold)
            if tick%10==0:
                if nav:
                    with timing.section('ros_navigation'):nav.update(world.current_time,.05)
                else:amr.apply_action(ArticulationAction(joint_velocities=np.zeros(2),joint_indices=wheels))
                if go2_localization:go2_localization.acquire(world.current_time)
            with timing.section('physics'):world.step(render=False)
            tick+=1
            if tick%10==0:
                if watch:watch.pose(world.current_time)
                if phase=='dispatch':
                    pos=amr.get_world_pose()[0]
                    offset=np.array([-3.4*np.tanh(pos[0]/3.),-3. if pos[1]>-7 else 3.,3.1])
                    set_camera_view(pos+offset,pos+np.array([0.,0.,.55]),camera_prim_path=record.prim_path)
                elif a.g1 and phase.startswith('g1'):
                    set_camera_view(np.array([-6.8,-4.8,3.]),np.array([-4.6,-1.6,1.]),camera_prim_path=record.prim_path)
                elif a.g1 and phase.startswith(('conveyor','infeed')):
                    pos=product.get_world_pose()[0]
                    set_camera_view(pos+np.array([.5,-2.6,1.7]),pos,camera_prim_path=record.prim_path)
                elif phase.startswith('reject'):
                    set_camera_view(np.array(reject_config['record_eye']),np.array(reject_config['record_look']),camera_prim_path=record.prim_path)
                elif phase.startswith('inspection') and a.g1:
                    set_camera_view(np.array([inspection_stop_x+.15,-4.6,2.6]),np.array([inspection_stop_x,-2.,1.0]),camera_prim_path=record.prim_path)
                elif phase in ['learned_PI05','episode_settle']:
                    set_camera_view(eye,look,camera_prim_path=record.prim_path)
                if cargo_sensor:cargo_sensor.mount()
                with timing.section('render'):world.render()
                if carton_sensor:
                    with timing.section('object_rgbd'):
                        if camera_modes.get(carton_sensor.views[0].camera.prim_path,True):carton_sensor.update(world.current_time,product.name)
                        if camera_modes.get(cargo_sensor.camera.prim_path,True):cargo_sensor.update(world.current_time,normal_product.name)
                        if reject_sensor and camera_modes.get(reject_sensor.camera.prim_path,True):reject_sensor.update(world.current_time,product.name)
                if watch and tick%100==0:
                    with timing.section('person_model'):watch.inspect(tick)
                with timing.section('recording_copy_queue'):
                    if record_video:
                        if watch:recorder.save(watch.record,out/'patrol_frames'/f'{frame:06d}.png')
                        recorder.save(record,out/'frames'/f'{frame:06d}.png')
                frame+=1
                if tick%1000==0:
                    checkpoint=timing.summary();checkpoint['simulation_time_s']=world.current_time
                    (out/'component_timing.json').write_text(json.dumps(checkpoint,indent=2))
                    with (out/'component_timing_history.jsonl').open('a') as stream:stream.write(json.dumps(checkpoint)+'\n')
                e.event('industrial_observation',episode=episode,phase=phase,video_frame=frame-1,
                        simulation_time_s=world.current_time,object_id=product.name,
                        object_position=product.get_world_pose()[0].tolist(),object_quaternion=product.get_world_pose()[1].tolist(),
                        g1_position=g1_robot.get_world_pose()[0].tolist() if a.g1 else None,
                        g1_quaternion=g1_robot.get_world_pose()[1].tolist() if a.g1 else None,
                        object_velocity=product.get_linear_velocity().tolist(),amr_position=amr.get_world_pose()[0].tolist(),
                        amr_quaternion=amr.get_world_pose()[1].tolist())
    arm.set_joint_positions(initial_q);arm.set_joint_velocities(np.zeros(9));arm.apply_action(ArticulationAction(joint_positions=initial_q))
    learned_success=False;load_verified=False;dispatch_success=False;dispatch_details=None
    inspection_decision=None;inspection_passed=not a.inspection
    def observe():
        measured=observed_carton() if carton_sensor else None
        if carton_sensor and measured is None:raise RuntimeError('Object not observed by RGB-D; handoff blocked')
        tasks.observe(ObjectState(product.name,tuple(map(float,measured['position'] if measured else product.get_world_pose()[0])),
                                  tuple(map(float,measured['velocity'] if measured else product.get_linear_velocity())),time.monotonic()))
    def supply_and_inspect(job_id,variant):
        global g1,g1_succeeded,stable_steps,floor_steps,inspection_decision,inspection_passed
        inspection_decision=None;inspection_passed=not a.inspection;g1_succeeded=False
        e.event('production_job_started',job_id=job_id,object_id=product.name,video_frame=frame,variant_for_evaluation_only=variant)
        if conveyor:
            conveyor.stop()
            conveyor.gate_op.Set(Gf.Vec3d(*(np.asarray(supply_config['receiver'])+[.245,0,.025])))
        if a.g1:
            hand_ids=[i for i,n in enumerate(g1_robot._articulation_view.body_names) if 'wrist_yaw_link' in n]
            if len(hand_ids)!=2:raise RuntimeError('Two measured wrist links required')
            for supply_attempt in range(a.groot_episodes):
                if (out/'STOP').exists():raise RuntimeError('Operator stopped before next supply trial')
                if supply_attempt:tasks.transition('supply_'+job_id,'groot','retrying')
                tasks.transition('supply_'+job_id,'groot','started');tasks.transition('supply_'+job_id,'groot','running')
                robot_position=np.array(supply_config['robot_position']);robot_quaternion=np.array(supply_config['robot_quaternion'])
                layouts=supply_layouts.get('by_variant',{}).get(variant,supply_layouts['layouts']) if supply_layouts else None
                layout=layouts[supply_attempt%len(layouts)] if layouts else None
                if layout:
                    from scipy.spatial.transform import Rotation
                    robot_position[:2]+=np.asarray(layout['robot_xy_offset_m'])
                    robot_quaternion=(Rotation.from_euler('z',layout['robot_yaw_offset_rad'])*Rotation.from_quat(robot_quaternion[[1,2,3,0]])).as_quat()[[3,0,1,2]]
                g1_robot.set_world_pose(robot_position,robot_quaternion)
                g1_robot.set_linear_velocity(np.zeros(3));g1_robot.set_angular_velocity(np.zeros(3))
                product.set_world_pose(np.array(supply_config['source_center']),np.array(supply_config['source_quaternion']))
                product.set_linear_velocity(np.zeros(3));product.set_angular_velocity(np.zeros(3))
                if supply_contacts:supply_contacts.reset_trial(str(product.prim_path))
                g1=Homie(g1_robot,e.event);stable_steps=0;floor_steps=0;first=frame
                set_camera_view(np.array([-6.8,-4.8,3.]),np.array([-4.6,-1.6,1.]),camera_prim_path=record.prim_path)
                for _ in range(4):world.render()
                e.event('supply_trial_initialized',attempt=supply_attempt,object_id=product.name,robot_reset=True,object_reset=True,
                        reset_before_trial_only=True,completed_handoffs_reset=False,initial_layout=layout,
                        robot_initial_position=robot_position.tolist(),robot_initial_quaternion=robot_quaternion.tolist())
                def supplied():
                    global stable_steps
                    sensed=carton_sensor.latest(world.current_time,product.name) if carton_sensor else None
                    if carton_sensor and sensed is None:
                        stable_steps=0;return False
                    pos=np.asarray(sensed['position']) if sensed else product.get_world_pose()[0]
                    speed=float(np.linalg.norm(sensed['velocity'] if sensed else product.get_linear_velocity()))
                    hands=np.asarray(g1_robot._articulation_view._physics_view.get_link_transforms()[0])[hand_ids,:3]
                    wrist=float(np.linalg.norm(hands-pos,axis=1).min())
                    delta=pos-np.asarray(supply_config['receiver'])
                    bounds=config.get('production_fixtures',{}).get('receiver_center_x_bounds_m',[-.22,.22])
                    y_bound=config.get('production_fixtures',{}).get('receiver_center_y_half_extent_m',.35)
                    near=bounds[0]<delta[0]<bounds[1] and abs(delta[1])<y_bound and abs(delta[2]-a.carton_size[2]/2)<.035
                    contact=supply_contacts.measure(str(product.prim_path)) if supply_contacts else None
                    released=(contact['released_after_observed_contact'] if carton_sensor else wrist>.30)
                    floor_supported=bool(not a.production_fixtures or contact and '/World/SharedInfeed/Floor' in contact['active_environment_colliders'])
                    near=near and floor_supported
                    stable_steps=stable_steps+1 if near and speed<.05 and released else 0
                    e.event('g1_supply_gate',attempt=supply_attempt,object_id=product.name,object_position=pos.tolist(),
                            near=bool(near),nearest_wrist_m=wrist,wrist_is_evaluation_only=bool(carton_sensor),
                            gate_source='RGB-D and contact release' if carton_sensor else 'simulator geometry',object_speed_m_s=speed,stable_steps=stable_steps,
                            receiver_center_x_bounds_m=bounds,receiver_center_y_half_extent_m=y_bound,floor_supported=floor_supported,
                            contact_evidence=contact)
                    return stable_steps>=25
                def supply_failure():
                    global floor_steps
                    floor_steps=floor_steps+1 if product.get_world_pose()[0][2]<supply_config['platform_height_m']+.15 else 0
                    return 'carton dropped below supply work height for 0.5 sim s' if floor_steps>=25 else None
                try:
                    # Retain the warmup of the measured warehouse success profile.
                    # Reset-posture timing is evaluated separately, not assumed better.
                    advance(1.,'g1_stabilize')
                    for _ in range(4):world.render()
                    g1_succeeded,reason=try_groot(g1,product,g1_head,advance,e.event,a.groot_actions,supply_attempt,out/'groot_inputs'/job_id,
                        instruction=INSTRUCTION,success_gate=supplied,workspace=(-6.6,-2.5,-3.1,-.25),failure_gate=supply_failure,
                        server_url=a.groot_policy_url,seed=layout.get('policy_seed') if layout else None,
                        execution_horizon=a.groot_execution_horizon,wait_command=a.groot_wait_command)
                except Exception as exc:g1_succeeded=False;reason=repr(exc)
                physical_supply_pass=g1_succeeded
                from scipy.spatial.transform import Rotation
                carton_q=product.get_world_pose()[1];reference_q=np.asarray(supply_config['source_quaternion'])
                upright=float((Rotation.from_quat(carton_q[[1,2,3,0]])*Rotation.from_quat(reference_q[[1,2,3,0]]).inv()).apply([0,0,1])[2])
                if a.capture_upright_supply and physical_supply_pass and upright<.9:
                    g1_succeeded=False;reason='physical supply passed, but upright capture criterion failed; reset between attempts only'
                trial_seconds=(frame-first)/20.
                if g1_succeeded and a.capture_max_supply_seconds and trial_seconds>a.capture_max_supply_seconds:
                    g1_succeeded=False;reason='physical supply passed, but whole-attempt duration exceeds capture selection bound; raw attempt retained'
                row=dict(job_id=job_id,object_id=product.name,attempt=supply_attempt,success=g1_succeeded,reason=reason,first_frame=first,end_frame_exclusive=frame,
                         physical_supply_pass=physical_supply_pass,final_upright_cosine=upright,capture_upright_required=a.capture_upright_supply,
                         capture_max_seconds=a.capture_max_supply_seconds,whole_attempt_seconds=trial_seconds)
                g1_results.append(row);e.event('supply_trial_end',**row)
                (out/'supply_trials.json').write_text(json.dumps(g1_results,indent=2))
                tasks.transition('supply_'+job_id,'groot','succeeded' if g1_succeeded else 'failed',attempt=supply_attempt,reason=reason)
                if g1_succeeded:break
            if not g1_succeeded:raise RuntimeError('GR00T supply exhausted; downstream production remains blocked')
            observe();e.event('supply_handoff_accepted',object_id=product.name,
                              position=observed_carton()['position'] if carton_sensor else product.get_world_pose()[0].tolist(),
                              learned_policy='GR00T',release_proxy='contact released and RGB-D stable for 0.5 s' if carton_sensor else 'both wrist distances > 0.30 m and stable object for 0.5 s')
            conveyor.open_gate(advance)
            conveyor.transfer(product,advance,'x',inspection_stop_x,'conveyor_to_inspection')
        if a.inspection:
            advance(1.,'inspection_settle');observe();tasks.transition('inspection_'+job_id,'cosmos','started');tasks.transition('inspection_'+job_id,'cosmos','running')
            if a.student_fault=='inspection-unavailable':
                e.event('student_fault_injected',fault=a.student_fault,object_id=product.name,
                        mechanism='inspection input intentionally withheld; no Cosmos request made')
                inspection_decision='uncertain';inspection_passed=False
                tasks.transition('inspection_'+job_id,'cosmos','failed',reason='injected missing inspection input')
                e.event('inspection_unavailable_detected',object_id=product.name,next_action='block loading and dispatch')
                advance(2.,'inspection_unavailable_hold');return
            if active_inspector:
                observation=observed_carton() if carton_sensor else None
                if carton_sensor and observation is None:
                    raise RuntimeError('Inspection carton not observed; no camera motion or quality inference')
                center=np.asarray(observation['position'] if observation else product.get_world_pose()[0])
                truth_path=out/'ground_truth.json'
                truth=json.loads(truth_path.read_text()) if truth_path.exists() else []
                truth=[r for r in truth if r['object_id']!=product.name]+[{
                    'object_id':product.name,'truth':'good' if variant=='normal' else 'defect',
                    'variant':variant,'damage_style':a.torn_style if variant!='normal' else None,
                    'scope':'whole-carton evaluation only; an individual intact face may look normal'}]
                truth_path.write_text(json.dumps(truth,indent=2))
                def active_infer_wait(infer):
                    with ThreadPoolExecutor(max_workers=1) as pool:
                        future=pool.submit(infer)
                        while not future.done():advance(.05,'inspection_wait')
                        return future.result()
                try:
                    result=active_inspector.inspect(product,center,advance,out/'inspection_inputs',job_id,
                                                    infer_wait=active_infer_wait,
                                                    object_observer=observed_carton if carton_sensor else None,
                                                    direct_arm_reject=bool(reject_config and reject_config.get('layout')=='arm_push'))
                    observe();inspection_decision=tasks.inspect(product.name,result['decision'],'uncertain')
                    inspection_passed=inspection_decision=='good'
                    (out/f'inspection_active_{job_id}.json').write_text(json.dumps(result,indent=2))
                    tasks.transition('inspection_'+job_id,'cosmos','succeeded' if inspection_decision in ['good','defect'] else 'failed',quality=inspection_decision)
                    if inspection_decision != 'defect':
                        advance(1.,'inspection_decision')
                    observe()
                except Exception as exc:
                    tasks.transition('inspection_'+job_id,'cosmos','failed',reason=repr(exc))
                    raise
                return
            view_decisions={}
            for inspection_attempt in range(3):
                # Repeat only uncertainty/transport failures, never erase a defect judgment.
                view_index=(inspection_attempt if inspection_attempt<2 else next((i for i in [0,1] if view_decisions.get(i) in [None,'uncertain']),1)) if a.inspection_two_views else 0
                if a.g1 or a.inspection_two_views:
                    # A varying lateral G1 drop can be outside the old small-carton
                    # camera crop. Aim the station camera using tracked position;
                    # the quality model still receives RGB only, never truth labels.
                    observation=observed_carton() if carton_sensor else None
                    if carton_sensor and observation is None:raise RuntimeError('Inspection carton not observed; no quality inference')
                    centre=np.asarray(observation['position'] if observation else product.get_world_pose()[0])
                    # Optical framing verified in inspection_framing_01: the side
                    # view clears both the overhead frame and the inspection column.
                    inspection.set_focal_length(2.8)
                    camera_eye=centre+np.array([.4,-.5,.35] if view_index==0 else [-.4,.5,.35])
                    set_camera_view(camera_eye,centre,camera_prim_path=inspection.prim_path)
                    e.event('inspection_camera_aim',object_id=product.name,tracked_position=centre.tolist(),
                            camera_position=camera_eye.tolist(),view_index=view_index,source='actual RGB-D tracker' if carton_sensor else 'simulated object tracker for station camera aiming only',
                            quality_model_input='RGB only')
                    advance(.1,'inspection_camera_settle')
                    for _ in range(4):world.render()
                image=out/'inspection_inputs'/f'{job_id}_{inspection_attempt:02d}.png';save_rgb(inspection,image)
                raw=image.read_bytes();sha=hashlib.sha256(raw).hexdigest()
                e.event('inspection_capture',object_id=product.name,image=str(image),sha256=sha,model_input='RGB only')
                truth_path=out/'ground_truth.json'
                truth=json.loads(truth_path.read_text()) if truth_path.exists() else []
                expected_facts={'lid_state':'closed_flat' if variant=='normal' or a.torn_style=='side_tear' else 'open_flaps',
                                'edge_state':'intact' if variant=='normal' else 'torn'}
                if variant=='normal' or a.torn_style=='side_tear':expected_facts['wall_state']='intact' if variant=='normal' else 'opening'
                truth=[r for r in truth if r['object_id']!=product.name]+[{'object_id':product.name,'truth':'good' if variant=='normal' else 'defect',
                    'variant':variant,'damage_style':a.torn_style if variant!='normal' else None,'occluded':False,
                    'expected_facts_for_evaluation_only':expected_facts}]
                truth_path.write_text(json.dumps(truth,indent=2))
                req=urllib.request.Request('http://127.0.0.1:18768/inspect',json.dumps({'png_base64':base64.b64encode(raw).decode()}).encode(),{'Content-Type':'application/json'})
                def infer():
                    with urllib.request.urlopen(req,timeout=120) as response:return json.load(response)
                try:
                    with ThreadPoolExecutor(max_workers=1) as pool:
                        future=pool.submit(infer)
                        while not future.done():advance(.05,'inspection_wait')
                        response=future.result()
                    if response['image_sha256']!=sha:raise ValueError('Inspection image hash mismatch')
                    e.event('inspection_model_result',object_id=product.name,image=str(image),view_index=view_index,**response)
                    (out/f'inspection_result_{job_id}_{inspection_attempt}.json').write_text(json.dumps(response,indent=2))
                    view_decisions[view_index]=response['model']['decision']
                    combined=('uncertain' if a.inspection_two_views and not all(i in view_decisions for i in [0,1]) else
                              'defect' if 'defect' in view_decisions.values() else
                              'good' if all(view_decisions.get(i)=='good' for i in ([0,1] if a.inspection_two_views else [0])) else 'uncertain')
                    e.event('inspection_view_aggregation',object_id=product.name,view_decisions=dict(view_decisions),decision=combined,
                            rule='both opposite views required; any defect rejects; both good approve' if a.inspection_two_views else 'single-view decision',ground_truth_used=False)
                    observe();inspection_decision=tasks.inspect(product.name,combined,response['baseline']['decision'])
                    if inspection_decision in ['good','defect']:break
                    if a.inspection_two_views and inspection_attempt==0:
                        e.event('inspection_view_pending',object_id=product.name,required_next_view=1)
                        continue
                except Exception as exc:e.event('inspection_request_failed',attempt=inspection_attempt,error=repr(exc))
                if inspection_attempt<2:
                    tasks.transition('inspection_'+job_id,'cosmos','failed',reason='uncertain or request failure')
                    tasks.transition('inspection_'+job_id,'cosmos','retrying');tasks.transition('inspection_'+job_id,'cosmos','started');tasks.transition('inspection_'+job_id,'cosmos','running')
            inspection_passed=inspection_decision=='good'
            tasks.transition('inspection_'+job_id,'cosmos','succeeded' if inspection_decision in ['good','defect'] else 'failed',quality=inspection_decision)
            advance(1.,'inspection_decision');observe()
            if inspection_passed and not a.g1:
                inspection_passed=tasks.confirm_handoff(product.name,'loading_input',config['source_position'],(.035,.035,.03),max_speed=.03)
    def reject_at_inspection():
        kwargs=dict(
            placement_validator=(lambda:reject_sensor.placement(world.current_time,product.name)) if reject_sensor else None,
            station_observation=(lambda:carton_sensor.latest(world.current_time,product.name)) if carton_sensor else None)
        if reject_config.get('layout')=='arm_push':
            return ArmReject(reject_config,active_inspector,e.event).divert(product,advance,inspection_decision,**kwargs)
        return RejectStation(stage,reject_config,e.event).divert(product,advance,inspection_decision,
            clearance_validator=active_inspector.line_clearance if active_inspector else None,**kwargs)
    if a.wait_for_start:
        e.event('live_review_waiting_for_start')
        print('LIVE_REVIEW_READY: connect Streaming Client and click Start',flush=True)
        wait_started=time.monotonic()
        wait_for_review()
        e.event('live_review_started',waiting_wall_s=time.monotonic()-wait_started)
    supply_and_inspect('job_01',a.supply_carton_variant)
    if a.supply_inspection_only:
        if inspection_decision=='defect' and reject_config:
            conveyor.stop()
            reject_result=reject_at_inspection()
        expected='good' if a.supply_carton_variant=='normal' else 'defect'
        passed=bool(g1_succeeded and inspection_decision==expected and (expected=='good' or reject_result and reject_result['success']))
        recorder.flush();save_rgb(record,out/'final.png')
        (out/'component_timing.json').write_text(json.dumps(timing.summary(),indent=2))
        e.finish('succeeded' if passed else 'failed',
            g1_supply_success=g1_succeeded,g1_trials=g1_results,inspection_decision=inspection_decision,
            reject_result=reject_result,variant=a.supply_carton_variant,torn_style=a.torn_style,
            video_frames=frame if record_video else 0,video_fps=20,record_video=record_video,factory_production_completed=False,
            loading_executed=False,dispatch_executed=False,traditional_fallback_used=False,
            sampling_design='bounded supply retries; no unbiased success-rate claim')
        hold_review()
        raise SystemExit(0)
    normal_inspection_passed=inspection_passed;normal_g1_succeeded=g1_succeeded
    if a.g1 and inspection_passed:
        conveyor.transfer(product,advance,'x',config['source_position'][0],'conveyor_to_loading')
        if loading_aligner:loading_aligner.align(conveyor,advance,conveyor.observation_provider)
        observe();center=np.asarray(config['source_position'])+[0,0,a.carton_size[2]/2]
        inspection_passed=tasks.confirm_handoff(product.name,'loading_input',center,(.04,.04,.035),max_speed=.05)
        if not inspection_passed:raise RuntimeError('Same carton did not reach picking nest; VLA blocked')
    if a.mode=='learned-load-dispatch' and inspection_passed:
        for episode in range(a.episodes):
            if (out/'STOP').exists():raise RuntimeError('Run stopped before next loading policy trial')
            episode_seed=(retry_fixture['first_retry_seed']+episode-1
                          if retry_fixture and episode else a.seed+episode)
            if vacuum:vacuum.open()
            if episode:tasks.transition('loading','pi05','retrying')
            tasks.transition('loading','pi05','started');tasks.transition('loading','pi05','running')
            arm.set_joint_positions(initial_q);arm.set_joint_velocities(np.zeros(9));arm.apply_action(ArticulationAction(joint_positions=initial_q))
            if not a.g1 or episode:
                position=np.asarray(config['source_position'])+([0,0,a.carton_size[2]/2] if a.g1 else [0,0,0])
                orientation=np.array(supply_config['source_quaternion']) if a.g1 else np.array([1.,0,0,0])
                if retry_fixture and episode:
                    position=position+np.r_[retry_fixture['xy_offset_from_nominal_m'],0.]
                    orientation=np.asarray(retry_fixture['orientation_wxyz'])
                product.set_world_pose(position,orientation)
                product.set_linear_velocity(np.zeros(3));product.set_angular_velocity(np.zeros(3))
                if a.g1:e.event('stage_retry_reset',stage='loading',attempt=episode,method='explicit simulated operator reset of failed trial',
                               object_id=product.name,position=position.tolist(),orientation=orientation.tolist(),
                               fixture_profile=retry_fixture,learned_recovery=False)
            if a.g1 and episode:
                dock=np.asarray(config['amr_chassis_initial_position'])
                if np.linalg.norm(amr.get_world_pose()[0][:2]-dock[:2])>.02:
                    before=amr.get_world_pose()[0].tolist()
                    # Explicit inter-trial reset, like restoring the failed
                    # arm/carton. This is not a claimed autonomous docking task.
                    amr.set_world_pose(dock,np.array([1.,0,0,0]))
                    amr.set_linear_velocity(np.zeros(3));amr.set_angular_velocity(np.zeros(3))
                    amr.set_joint_velocities(np.zeros(amr.num_dof))
                    e.event('stage_retry_reset',stage='empty_amr_dock',attempt=episode,
                        method='explicit simulated operator reset after failed loading',
                        before=before,after=dock.tolist(),learned_recovery=False,nav2_docking_success=False)
            start=time.monotonic();first=frame
            e.event('episode_initialized',episode=episode,seed=episode_seed,robot_reset=True,object_reset=not a.g1 or bool(episode),
                    amr_removed=False,continuous_factory_run=a.g1 and episode==0)
            advance(1.,'episode_settle')
            for _ in range(8):world.render()
            save_rgb(external,out/f'episode_{episode:02d}_policy_initial.png')
            if episode==0:save_rgb(record,out/'industrial_cell_initial.png')
            try:
                learned_success,reason=try_pi05(arm,product,{'image':external,'image2':wrist},advance,e.event,
                    a.steps,episode,out/'policy_inputs',cargo_center=config['target_position'],cargo_half_extent=[.16,.11,.025],
                    instruction=instruction,reference_profile='object',seed=episode_seed,
                    workspace_bounds=(np.array([2.15,-3.70,.55])+cell_offset,np.array([3.65,-2.40,1.55])+cell_offset),
                    placement_validator=geometry,gripper_adapter=vacuum,server_url=a.policy_url,
                    release_distance=.24 if max(a.carton_size)>=.20 else .12,object_observer=observed_carton if carton_sensor else None,
                    infer_wait=policy_infer_wait)
            except Exception as exc:learned_success=False;reason=repr(exc)
            save_rgb(record,out/f'episode_{episode:02d}_final.png')
            row={'episode':episode,'seed':episode_seed,'success':learned_success,'reason':reason,'wall_s':time.monotonic()-start,
                 'first_frame':first,'end_frame_exclusive':frame,'final_geometry':geometry()}
            results.append(row);e.event('episode_end',**row);(out/'episodes.json').write_text(json.dumps(results,indent=2))
            tasks.transition('loading','pi05','succeeded' if learned_success else 'failed',attempt=episode,reason=reason)
            if learned_success:load_verified=True;break
    elif a.mode=='transport-preloaded' and inspection_passed:
        # Explicit separate transport test initialization; never an automatic failure recovery.
        product.set_world_pose(np.array(config['target_position'])+[0,0,.012],np.array([1.,0,0,0]))
        product.set_linear_velocity(np.zeros(3));product.set_angular_velocity(np.zeros(3))
        e.event('independent_preloaded_initialization',object_id=product.name,vla_policy_executed=False,
                initialization_only=True,not_a_learned_loading_success=True)
        advance(2.,'preloaded_settle')
        stable_load=0
        for _ in range(30 if cargo_sensor else 1):
            if cargo_sensor:advance(.1,'preloaded_sensor_recheck')
            stable_load=stable_load+1 if geometry()['inside'] and load_speed()<.03 else 0
            if stable_load>=(5 if cargo_sensor else 1):break
        load_verified=stable_load>=(5 if cargo_sensor else 1)
        save_rgb(record,out/'industrial_cell_initial.png')
    else:e.event('loading_blocked',reason='Cosmos has not accepted this actual carton',quality=inspection_decision)
    if load_verified:
        e.event('load_handoff_accepted',learned_loading=learned_success,**(geometry()|{'object_id':product.name}))
        if nav:
            # Hold the learned policy's final arm pose. No scripted task or retreat trajectory.
            fk=KinematicsSolver(arm,end_effector_frame_name='panda_hand');hand,_=fk.compute_end_effector_pose()
            if a.mode=='learned-load-dispatch' and np.linalg.norm(hand-np.asarray(observed_carton()['position'] if carton_sensor else product.get_world_pose()[0]))<(.24 if max(a.carton_size)>=.20 else .12):
                raise RuntimeError('Gripper not clear; dispatch inhibited')
            wait_start=frame
            for _ in range(400):
                advance(.1,'await_nav2')
                if (nav.last_scan>=0 and world.current_time-nav.last_scan<2 and nav.counts['amcl'] and
                        nav.client.server_is_ready() and (not a.sensor_localization or nav.estimated_world_xy() is not None)):break
            else:raise TimeoutError('RTX/AMCL/Nav2 readiness timeout')
            # Recheck the physical load immediately before enabling wheels.
            if not geometry()['inside'] or load_speed()>=.03:
                raise RuntimeError('Cargo moved while waiting; dispatch inhibited')
            original=relative_position(product.get_world_pose()[0],*amr.get_world_pose());drift=0.;lost=False
            observed_original=np.asarray(geometry()['carton_position_in_tray']) if cargo_sensor else None
            observed_drift=0.
            tasks.transition('dispatch','nav2','started');tasks.transition('dispatch','nav2','running')
            dispatch_started=True
            dispatch_first=frame;start=time.monotonic();distance=0.;legs=[]
            previous=amr.get_world_pose()[0][:2].copy();status='running'
            for leg,goal in enumerate(route):
                for retry in range(3):
                    e.event('dispatch_leg_start',leg=leg,attempt=retry,goal=goal,route_profile=a.route)
                    if not nav.send_goal(*goal):raise RuntimeError('Nav2 action server disappeared')
                    timed_out=True;motion_history=[];stalled=False
                    for _ in range(1800):
                        advance(.1,'dispatch')
                        pos=amr.get_world_pose()[0][:2].copy();distance+=float(np.linalg.norm(pos-previous));previous=pos
                        navigation_position=nav.estimated_world_xy() if a.sensor_localization else pos
                        if navigation_position is None:
                            nav.enabled=False
                            e.event('amr_localization_hold',reason=nav.pose_failure_reason,ground_truth_fallback=False)
                            for _ in range(20):
                                advance(.1,'dispatch_localization_reobserve');navigation_position=nav.estimated_world_xy()
                                if navigation_position is not None:break
                            if navigation_position is None:raise RuntimeError('AMCL/encoder estimate unavailable after stopped reobservation')
                            nav.enabled=True;e.event('amr_localization_recovered',position=navigation_position.tolist(),object_reset=False)
                        motion_history.append(navigation_position)
                        if len(motion_history)>201:motion_history.pop(0)
                        if len(motion_history)==201 and np.linalg.norm(navigation_position-motion_history[0])<.10 and np.linalg.norm(navigation_position-goal[:2])>1.:
                            stalled=True;nav.goal.result().cancel_goal_async();nav.enabled=False;timed_out=False;break
                        drift=max(drift,float(np.linalg.norm(relative_position(product.get_world_pose()[0],*amr.get_world_pose())-original)))
                        observed_geometry=geometry()
                        if cargo_sensor and 'carton_position_in_tray' in observed_geometry:
                            observed_drift=max(observed_drift,float(np.linalg.norm(np.asarray(observed_geometry['carton_position_in_tray'])-observed_original)))
                        if not observed_geometry['inside']:
                            lost=True;nav.enabled=False;timed_out=False
                            if nav.goal and nav.goal.done():nav.goal.result().cancel_goal_async()
                            e.event('cargo_interlock_stop',leg=leg,attempt=retry,relative_drift_m=drift,**observed_geometry)
                            break
                        if world.current_time-nav.last_scan>2:nav.enabled=False;raise RuntimeError('RTX scan stale during transport')
                        if nav.status()!='running':timed_out=False;break
                    status='cargo_lost' if lost else 'stalled' if stalled else 'timeout' if timed_out else nav.status();nav.enabled=False
                    if timed_out and nav.goal and nav.goal.done():nav.goal.result().cancel_goal_async()
                    advance(1.,'dispatch_settle')
                    if lost:
                        stable=[]
                        for _ in range(10):
                            advance(.1,'cargo_recheck')
                            measurement=geometry();measurement['speed_m_s']=load_speed()
                            stable.append(measurement['inside'] and measurement['speed_m_s']<.03)
                        recovered=all(stable) and (observed_drift if cargo_sensor else drift)<.10
                        e.event('cargo_interlock_recheck',leg=leg,attempt=retry,recovered=recovered,
                                consecutive_stable_observations=stable,object_reset=False,
                                action='retry same Nav2 leg' if recovered else 'keep departure blocked',**(geometry()|{'object_id':product.name}))
                        if recovered:lost=False;status='cargo_interlock_recovered'
                    error=float(np.linalg.norm(amr.get_world_pose()[0][:2]-goal[:2]))
                    estimated=nav.estimated_world_xy() if a.sensor_localization else amr.get_world_pose()[0][:2]
                    navigation_error=None if estimated is None else float(np.linalg.norm(estimated-goal[:2]))
                    reached=bool(status=='succeeded' and navigation_error is not None and navigation_error<.35 and not lost)
                    row={'leg':leg,'attempt':retry,'goal':goal,'nav2_status':status,'goal_error_m':error,'estimated_goal_error_m':navigation_error,
                         'goal_error_is_evaluation_only':a.sensor_localization,'success':reached,'distance_so_far_m':distance,'video_frame':frame-1}
                    legs.append(row);e.event('dispatch_leg_end',**row)
                    if reached or lost:break
                    if retry<2:
                        tasks.transition('dispatch','nav2','failed',leg=leg,reason=status)
                        tasks.transition('dispatch','nav2','retrying',leg=leg)
                        tasks.transition('dispatch','nav2','started');tasks.transition('dispatch','nav2','running')
                if not reached:break
            error=float(np.linalg.norm(amr.get_world_pose()[0][:2]-config['dispatch_goal']))
            dispatch_success=bool(leg==len(route)-1 and reached and
                (navigation_error if a.sensor_localization else error)<.35 and
                (observed_drift if cargo_sensor else drift)<.10 and not lost and geometry()['inside'])
            dispatch_evaluation_passed=bool(error<.35 and drift<.10)
            dispatch_details={'success':dispatch_success,'nav2_status':status,'goal_error_m':error,'maximum_cargo_drift_m':drift,
                'completion_source':'sensor estimates' if a.sensor_localization and cargo_sensor else 'mixed or simulator evaluation',
                'maximum_observed_cargo_drift_m':observed_drift if cargo_sensor else None,
                'post_run_ground_truth_evaluation_passed':dispatch_evaluation_passed,
                'cargo_left_tote':lost,'sensor_counts':nav.counts,'amcl':nav.latest_amcl,'first_frame':dispatch_first,
                'end_frame_exclusive':frame,'wait_start_frame':wait_start,'wall_s':time.monotonic()-start,'final_geometry':geometry(),
                'route_profile':a.route,'measured_distance_m':distance,'legs':legs}
            e.event('dispatch_end',**dispatch_details)
            tasks.transition('dispatch','nav2','succeeded' if dispatch_success else 'failed')
    else:e.event('dispatch_blocked',reason='No verified cargo observation after explicit preloaded initialization' if a.mode=='transport-preloaded' else 'No measured learned loading success; mobile remains required',vla_fallback_used=False)
    production_jobs.append({'job_id':'job_01','object_id':normal_product.name,'variant':'normal',
        'g1_supply_success':normal_g1_succeeded,'quality':inspection_decision,'destination':'shipping',
        'learned_loading_success':learned_success,'success':bool(normal_g1_succeeded and normal_inspection_passed and dispatch_success),
        'end_frame_exclusive':frame})
    e.event('production_job_completed',**production_jobs[-1])
    (out/'production_jobs.json').write_text(json.dumps(production_jobs,indent=2))
    if a.two_jobs and production_jobs[0]['success']:
        # A new work order initializes a different physical carton at the rack.
        # The already shipped normal carton and AMR are never reset or removed.
        product=torn_product
        e.event('next_work_order_initialized',object_id=product.name,previous_object_id=normal_product.name,
                previous_object_position=normal_product.get_world_pose()[0].tolist(),previous_cargo_reset=False,video_frame=frame)
        supply_and_inspect('job_02','torn')
        if inspection_decision=='defect':
            reject_controller='inspection_franka' if active_inspector else 'reject_plc'
            tasks.transition('reject_job_02',reject_controller,'started');tasks.transition('reject_job_02',reject_controller,'running')
            conveyor.stop()
            reject_result=reject_at_inspection()
            observe();tasks.transition('reject_job_02',reject_controller,'succeeded' if reject_result['success'] else 'failed',**reject_result)
        else:
            e.event('reject_branch_not_taken',object_id=product.name,actual_model_decision=inspection_decision,
                    reason='defect was not confirmed; no forced routing from ground truth; evaluation stops at this branch')
        production_jobs.append({'job_id':'job_02','object_id':product.name,'variant':'torn','g1_supply_success':g1_succeeded,
            'quality':inspection_decision,'destination':'reject_bin','success':bool(g1_succeeded and reject_result and reject_result['success']),
            'end_frame_exclusive':frame,'rejection':reject_result})
        e.event('production_job_completed',**production_jobs[-1])
    (out/'production_jobs.json').write_text(json.dumps(production_jobs,indent=2))
    survey_result=None
    if nav and a.route=='survey':
        advance(3.,'survey_finish');survey_result=nav.save_survey()
        survey_result['loop_completed']=dispatch_success
        survey_result['measured_distance_m']=dispatch_details.get('measured_distance_m') if dispatch_details else None
        (out/'survey/provenance.json').write_text(json.dumps(survey_result,indent=2))
    if patrol and a.route!='short' and not patrol.fallen:
        for _ in range(1800):
            if patrol.waypoint>=len(patrol.points) or patrol.fallen or patrol.stalled:break
            advance(.1,'patrol_finish')
    recorder.flush();save_rgb(record,out/'final.png')
    if watch:watch.capture_placement(world)
    (out/'component_timing.json').write_text(json.dumps(timing.summary(),indent=2))
    complete=bool(learned_success and dispatch_success)
    dispatch_evaluated=bool(dispatch_details and dispatch_details.get('post_run_ground_truth_evaluation_passed',False))
    full_complete=bool(a.g1 and normal_g1_succeeded and normal_inspection_passed and complete and dispatch_evaluated and
                       (not a.two_jobs or len(production_jobs)==2 and all(j['success'] for j in production_jobs)))
    five_robot_complete=bool(full_complete and patrol and patrol.waypoint>=len(patrol.points) and not patrol.fallen and not patrol.stalled)
    production_scope_complete=bool(((full_complete if a.two_jobs else complete) or a.mode=='transport-preloaded' and dispatch_success) and dispatch_evaluated)
    requested_patrol_complete=bool(not a.patrol or patrol and patrol.waypoint>=len(patrol.points) and not patrol.fallen and not patrol.stalled)
    e.finish('succeeded' if production_scope_complete and requested_patrol_complete else 'failed',
        requested_scope_complete=production_scope_complete and requested_patrol_complete,
        mode=a.mode,two_jobs_requested=a.two_jobs,production_jobs=production_jobs,
        production_passes_completed=sum(j['success'] for j in production_jobs),reject_result=reject_result,
        episodes=len(results),successes=sum(r['success'] for r in results),results=results,
        physical_load_verified=bool(load_verified),learned_load_success=learned_success,
        dispatch=dispatch_details,dispatch_success=dispatch_success,mobile_robot_required=True,mobile_robot_present=True,
        learned_loading_dispatch_complete=complete,factory_production_completed=full_complete,
        five_robot_scenario_completed=five_robot_complete,g1_supply_executed=a.g1,g1_supply_success=g1_succeeded,g1_trials=g1_results,
        object_handoff_identity=normal_product.name,loading_retry_resets=max(0,len(results)-1) if a.g1 else len(results),
        inspection_requested=a.inspection,inspection_decision=inspection_decision,
        inspection_loading_dispatch_complete=bool(a.inspection and normal_inspection_passed and complete),
        patrol_requested=a.patrol,patrol_waypoints=patrol.waypoint if patrol else None,
        patrol_alert=watch.alerted if watch else None,patrol_fallen=patrol.fallen if patrol else None,
        patrol_distance_m=patrol.distance_m if patrol else None,
        patrol_full_route_completed=bool(patrol and patrol.waypoint>=len(patrol.points) and not patrol.fallen and not patrol.stalled),
        patrol_progress_stalled=patrol.stalled if patrol else None,
        route_profile=a.route,survey=survey_result,
        policy_executed=bool(results or g1_results or patrol),manipulation_policy_executed=bool(results or g1_results),traditional_fallback_used=False,object_attached=bool(vacuum and vacuum.ever_held),suction_tool_requested=a.vacuum_tool,
        preloaded_initialization=a.mode=='transport-preloaded',video_frames=frame if record_video else 0,video_fps=20,record_video=record_video,
        sampling_design='bounded learned retries, stop on first success; no unbiased success-rate claim')
    if nav:nav.close();nav=None
    hold_review()
except Exception as exc:
    import traceback
    (out/'exception.txt').write_text(traceback.format_exc())
    if 'recorder' in locals():recorder.flush()
    if locals().get('watch') and 'world' in locals():
        try:watch.capture_placement(world)
        except Exception as photo_error:e.event('person_placement_capture_failed',error=repr(photo_error))
    if 'timing' in locals():(out/'component_timing.json').write_text(json.dumps(timing.summary(),indent=2))
    e.finish('failed',error=repr(exc),results=locals().get('results',[]),factory_production_completed=False,
             two_jobs_requested=a.two_jobs,production_jobs=locals().get('production_jobs',[]),
             production_passes_completed=sum(j['success'] for j in locals().get('production_jobs',[])),
             mode=a.mode,episodes=len(locals().get('results',[])),
             successes=sum(bool(r.get('success')) for r in locals().get('results',[])),
             g1_supply_executed=a.g1,g1_supply_success=locals().get('g1_succeeded',False),g1_trials=locals().get('g1_results',[]),
             inspection_requested=a.inspection,inspection_passed=locals().get('inspection_passed',False),
             inspection_decision=locals().get('inspection_decision'),learned_success=locals().get('learned_success',False),
             dispatch_success=locals().get('dispatch_success',False),dispatch=locals().get('dispatch_details'),five_robot_scenario_completed=False,
             patrol_requested=a.patrol,patrol_waypoints=getattr(locals().get('patrol'),'waypoint',None),
             patrol_distance_m=getattr(locals().get('patrol'),'distance_m',None),
             patrol_fallen=getattr(locals().get('patrol'),'fallen',None),
             patrol_stalled=getattr(locals().get('patrol'),'stalled',None),
             patrol_full_route_completed=bool(locals().get('patrol') and
                 patrol.waypoint>=len(patrol.points) and not patrol.fallen and not patrol.stalled),
             patrol_alert=getattr(locals().get('watch'),'alerted',None),
             policy_executed=bool(locals().get('results') or locals().get('g1_results')),
             traditional_fallback_used=False,mobile_robot_required=not a.supply_inspection_only,
             video_frames=locals().get('frame',0) if record_video else 0,video_fps=20,record_video=record_video);raise
finally:
    if 'nav' in locals() and nav:nav.close()
    if 'recorder' in locals():recorder.close()
    app.close()
