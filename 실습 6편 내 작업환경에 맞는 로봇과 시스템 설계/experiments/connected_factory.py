"""Learned-policy-required factory. Classical diagnostic runs must be explicitly requested."""
import argparse,json,sys,time,base64,hashlib,urllib.request
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--output',required=True)
p.add_argument('--patrol',action='store_true');p.add_argument('--nav2',action='store_true');p.add_argument('--gui',action='store_true')
p.add_argument('--hold-gui',action='store_true');p.add_argument('--vla-steps',type=int,default=400)
p.add_argument('--groot-actions',type=int,default=2000,help='50 Hz learned action budget per attempt (40 simulation seconds by default)')
p.add_argument('--groot-camera-height',type=float,default=.65325,help='Factory shelf camera offset above head_link; official Arena offset is .35325')
p.add_argument('--g1',action='store_true',help='Require real rack supply before inspection; failure blocks production')
p.add_argument('--grasp-assist',action='store_true',help='Explicit temporary proximity-gated fixed-joint grasp; never GR00T success')
p.add_argument('--g1-recovery-only',action='store_true',help='Isolate traditional supply from stochastic GR00T trials; never learned supply success')
p.add_argument('--classical-baseline',action='store_true',help='Historical diagnostic; never learned factory completion')
p.add_argument('--render-fps',type=int,default=40)
p.add_argument('--record-fps',type=int,default=20)
p.add_argument('--physics-threads',type=int,default=4)
p.add_argument('--profile-seconds',type=float,default=0.,help='Measure the real shared loop, then exit before production')
a=p.parse_args()
if (a.grasp_assist or a.g1_recovery_only) and not a.classical_baseline:
    p.error('Temporary attachment or GR00T bypass is prohibited in learned-policy-required mode')
assert 200%a.render_fps==0 and 200%a.record_fps==0 and a.render_fps%a.record_fps==0
render_every=200//a.render_fps;record_every=200//a.record_fps
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from factory.evidence import Evidence,save_rgb,FrameRecorder
e=Evidence(a.output,'connected_inspection_loading_dispatch')
from factory.tasks import FactoryTasks,ObjectState
tasks=FactoryTasks(e.event,inspection_authority='consensus_baseline' if a.classical_baseline else 'reasoner')
from isaacsim import SimulationApp
app=SimulationApp({'headless':not a.gui,'renderer':'RaytracedLighting','anti_aliasing':0})
try:
    import numpy as np,omni.usd,omni.replicator.core as rep
    from pxr import UsdPhysics,UsdShade,UsdGeom,PhysxSchema,Gf
    from isaacsim.core.api import World
    from isaacsim.core.prims import SingleRigidPrim,SingleArticulation
    from isaacsim.core.utils.stage import open_stage,add_reference_to_stage
    from isaacsim.core.utils.viewports import set_camera_view
    from isaacsim.core.utils.types import ArticulationAction
    from isaacsim.robot.manipulators.examples.franka import Franka
    from isaacsim.sensors.camera import Camera
    from factory.layout_assets import Assets
    from factory.manipulation import FrankaRecovery
    if a.nav2:
        from isaacsim.core.utils.extensions import enable_extension
        enable_extension('isaacsim.ros2.bridge');app.update()
    open_stage('/factory/scenes/factory_v2.usda');stage=omni.usd.get_context().get_stage()
    for name in (['G1'] if a.patrol else ['G1','Go2']):stage.RemovePrim('/World/Robots/'+name)
    stage.RemovePrim('/World/Products')
    if a.g1:
        add_reference_to_stage('https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.0/Isaac/Samples/Groot/Robots/g1_29dof_with_hand_rev_1_0.usd','/World/FactoryG1')
        for prim in list(stage.Traverse()):
            if str(prim.GetPath()).startswith('/World/FactoryG1'):
                if prim.IsInstanceable():prim.SetInstanceable(False)
                if prim.IsA(UsdPhysics.Joint):PhysxSchema.PhysxJointAPI.Apply(prim).CreateArmatureAttr(.03)
                if prim.HasAPI(UsdPhysics.ArticulationRootAPI):PhysxSchema.PhysxArticulationAPI.Apply(prim).CreateEnabledSelfCollisionsAttr(False)
    import carb
    carb.settings.get_settings().set_int('/persistent/physics/numThreads',a.physics_threads)
    world=World(stage_units_in_meters=1.,physics_dt=.005,rendering_dt=.005)
    world.get_physics_context().enable_fabric(True)
    art=Assets(stage);belt_z=json.loads(Path('/factory/configs/factory_v2.json').read_text())['conveyor']['surface_height_m']
    from factory.conveyor_guides import add_guides,FEED_CENTER,FEED_HALF_EXTENT,feed_geometry
    add_guides(stage,belt_z)
    carton_prim=art.carton('parcel_000',[-3.85,.40,1.11316] if a.g1 else [-1.85,-2.,belt_z+.004],'normal')
    if a.g1:
        # Prescribed stock orientation: after the 180-degree carry turn the label
        # faces the inspection station. This is initialization, not a pose reset.
        UsdGeom.Xformable(carton_prim).AddRotateZOp().Set(180.)
    e.event('product_initialized',object_id='parcel_000',rack_yaw_deg=180. if a.g1 else None,
            standardized_stock_orientation=True,subsequent_pose_commands=False)
    material=UsdShade.Material.Define(stage,'/World/Looks/GraspFriction')
    mat=UsdPhysics.MaterialAPI.Apply(material.GetPrim());mat.CreateStaticFrictionAttr(1.2);mat.CreateDynamicFrictionAttr(1.)
    for prim in stage.Traverse():
        path=str(prim.GetPath())
        if ('/Products/parcel_000' in path or '/panda_leftfinger/' in path or '/panda_rightfinger/' in path or ('/FactoryG1/' in path and '_hand_' in path)) and prim.HasAPI(UsdPhysics.CollisionAPI):
            UsdShade.MaterialBindingAPI.Apply(prim).Bind(material,UsdShade.Tokens.weakerThanDescendants,'physics')
            shape=PhysxSchema.PhysxCollisionAPI.Apply(prim);shape.CreateContactOffsetAttr(.001);shape.CreateRestOffsetAttr(0.)
    arm=world.scene.add(Franka('/World/Robots/LoadingFranka',name='loading_arm'))
    inspection_arm=world.scene.add(SingleArticulation('/World/Robots/InspectionFranka',name='inspection_arm'))
    amr=world.scene.add(SingleArticulation('/World/Robots/ShippingAMR/Model',name='amr'))
    product=world.scene.add(SingleRigidPrim('/World/Products/parcel_000',name='parcel_000'))
    camera=Camera('/World/LoadingRecordCamera',resolution=(1280,720))
    inspection=Camera('/World/CartonInspectionCamera',resolution=(1024,768))
    external=Camera('/World/PolicyExternal',resolution=(256,256))
    wrist=Camera('/World/Robots/LoadingFranka/panda_hand/WristCamera',resolution=(256,256))
    for prim in list(stage.Traverse()):
        if '/LoadingFranka/' in str(prim.GetPath()) and prim.IsInstanceable():prim.SetInstanceable(False)
    go2=None;watch=None
    g1_robot=None;g1=None;g1_camera=None
    if a.g1:
        g1_robot=world.scene.add(SingleArticulation('/World/FactoryG1',name='g1',position=np.array([-3.85,-.22,.78]),orientation=np.array([2**-.5,0,0,2**-.5])))
        g1_camera=Camera('/World/FactoryG1/head_link/FactoryCamera',resolution=(640,480))
    if a.patrol:
        go2=world.scene.add(SingleArticulation('/World/Robots/Go2/Model',name='go2'))
        from factory.patrol_vision import PatrolVision
        watch=PatrolVision(go2,tasks,e.event,a.output)
    world.reset();camera.initialize();camera.set_focal_length(2.4);camera.set_horizontal_aperture(2.8);camera.set_clipping_range(.01,100.)
    set_camera_view(np.array([4.5,-4.6,2.0]),np.array([2.4,-2.65,.65]),camera_prim_path=camera.prim_path)
    for cam in [inspection,external,wrist]:
        cam.initialize();cam.set_focal_length(2.4);cam.set_horizontal_aperture(2.8);cam.set_clipping_range(.01,100.)
    set_camera_view(np.array([-1.25,-2.34,1.22]),np.array([-1.25,-2.,belt_z+.055]),camera_prim_path=inspection.prim_path)
    # Rigidly map the installed LIBERO agentview camera into the factory robot
    # frame. This calibrates an input sensor; it supplies no manipulation plan.
    from factory.pi05_frames import LiberoFrames
    from scipy.spatial.transform import Rotation
    policy_frames=LiberoFrames(*arm.get_world_pose())
    camera_position,camera_orientation=policy_frames.external_camera_pose()
    external.set_world_pose(camera_position,camera_orientation,camera_axes='usd')
    external.set_horizontal_aperture(2*2.4*np.tan(np.deg2rad(45/2)))
    e.event('vla_camera_contract',source='measured installed LIBERO agentview rigidly mapped through Panda base',
            position=camera_position.tolist(),orientation_wxyz=camera_orientation.tolist(),fovy_deg=45.)
    wrist.set_horizontal_aperture(2*2.4*np.tan(np.deg2rad(75/2)))
    wrist.set_local_pose(np.array([.05,0,0]),np.array([0,2**-.5,2**-.5,0]),camera_axes='usd')
    patrol=None
    if g1_robot:
        from factory.g1_homie import Homie
        g1=Homie(g1_robot,e.event)
        g1_camera.initialize();g1_camera.set_focal_length(1.5);g1_camera.set_horizontal_aperture(2.0955);g1_camera.set_clipping_range(.1,5.)
        g1_camera.set_local_pose(np.array([.04485,0,a.groot_camera_height]),np.array([.32651,-.62721,.62721,-.32651]),camera_axes='ros')
        e.event('groot_camera_contract',source='explicit factory shelf override of Arena g1.py camera',
                head_local_position=[.04485,0,a.groot_camera_height],official_head_local_position=[.04485,0,.35325],
                resolution=[640,480],training_view_equivalence=False)
    if go2:
        from factory.go2_controller import Go2Patrol
        patrol=Go2Patrol(go2,e.event);watch.initialize()
    inspect_q=inspection_arm.get_joint_positions().copy()
    nav=None
    if a.nav2:
        from factory.amr_ros import AMRROS
        nav=AMRROS(amr,e.event)
    # Keep the saved ready pose. Only joint targets, never object transforms, are commanded.
    q=arm.get_joint_positions().copy();q[-2:]=.04
    arm.set_joint_positions(q);arm.apply_action(ArticulationAction(joint_positions=q))
    for _ in range(15):
        if patrol:patrol.update();watch.pose(world.current_time)
        if g1:g1.update()
        world.step(render=True)
    rep.orchestrator.set_capture_on_play(True)
    if a.gui:
        from omni.kit.viewport.utility import get_active_viewport
        viewport=get_active_viewport();viewport.camera_path=camera.prim_path;viewport.updates_enabled=True
    if g1:stage.GetRootLayer().Export('/factory/scenes/factory_full.usda')
    step=0;frame=0;recorder=FrameRecorder()
    timings={}
    def timed(name,fn):
        started=time.perf_counter();result=fn()
        timings[name]=timings.get(name,0.)+time.perf_counter()-started
        return result
    config=json.loads(Path('/factory/configs/factory_v2.json').read_text())
    surfaces=[PhysxSchema.PhysxSurfaceVelocityAPI(stage.GetPrimAtPath(path)) for path in config['conveyor']['contact_paths']]
    def belt(value):
        for surface in surfaces:surface.GetSurfaceVelocityAttr().Set(Gf.Vec3f(value,0,0))
        e.event('conveyor_command',speed_m_s=value)
    def observe():
        tasks.observe(ObjectState(product.name,tuple(map(float,product.get_world_pose()[0])),tuple(map(float,product.get_linear_velocity())),time.monotonic()))
    def begin(name,robot):
        tasks.transition(name,robot,'started');tasks.transition(name,robot,'running')
    wheel_indices=np.array([amr.get_dof_index(n) for n in ['left_wheel_joint','right_wheel_joint']])
    sensor_state={};last_record_view=None
    def select_sensors(phase):
        enabled=[(inspection,phase in ['feed_to_inspection','inspect']),
                 (external,phase=='learned_PI05'),(wrist,phase=='learned_PI05')]
        if g1_camera:enabled.append((g1_camera,phase in ['g1_stabilize','g1_learned_GR00T']))
        for cam,active in enabled:
            if sensor_state.get(cam.prim_path)!=active:
                cam._render_product.hydra_texture.set_updates_enabled(active)
                sensor_state[cam.prim_path]=active
    def advance(seconds,phase):
        select_sensors(phase)
        global step,frame,last_record_view
        for _ in range(round(seconds/.005)):
            inspection_arm.apply_action(ArticulationAction(joint_positions=inspect_q))
            if nav:
                if step%10==0:nav.update(world.current_time,.05)
            else:amr.apply_action(ArticulationAction(joint_velocities=np.zeros(2),joint_indices=wheel_indices))
            if patrol:
                timed('go2_control',patrol.update)
                if step%render_every==render_every-1:timed('patrol_camera_pose',lambda:watch.pose(world.current_time))
            if g1 and not timed('g1_control',g1.update):raise RuntimeError('G1 physically fell; supply/production blocked')
            before=world.current_time
            timed('physics_and_render' if step%render_every==render_every-1 else 'physics',lambda:world.step(render=(step%render_every==render_every-1)));step+=1
            if abs(world.current_time-before-.005)>1e-6:raise RuntimeError("Physics step drift")
            if step%record_every==0:
                if phase.startswith('g1_'):
                    eye=np.array([-6.,-4.,2.3]);target=np.array([-3.5,-.5,.8])
                    if any(word in phase for word in ['carry','conveyor','withdraw_from_rack']):
                        eye=np.array([-5.5,-4.7,2.6]);target=np.array([-2.8,-1.45,.8])
                elif phase in ['feed_to_inspection','inspect']:
                    eye=np.array([.7,-5.6,3.1]);target=np.array([-1.,-2.,.7])
                elif phase=='dispatch' or phase=='await_nav2':
                    pos=amr.get_world_pose()[0];eye=pos+np.array([3.,-3.,2.5]);target=pos+np.array([-.3,0,.25])
                else:eye=np.array([4.5,-4.6,2.]);target=np.array([2.4,-2.65,.65])
                view_key=tuple(eye)+tuple(target)
                if view_key!=last_record_view:
                    set_camera_view(eye,target,camera_prim_path=camera.prim_path);last_record_view=view_key
                timed('record_enqueue',lambda:recorder.save(camera,Path(a.output)/'frames'/f'{frame:06d}.png'));frame+=1
                observe()
                if watch:
                    timed('record_enqueue',lambda:recorder.save(watch.record,Path(a.output)/'patrol_frames'/f'{frame-1:06d}.png'))
                    if step%100==0:timed('person_inference',lambda:watch.inspect(step))
                e.event('loading_observation',phase=phase,simulation_time_s=world.current_time,
                        object_position=product.get_world_pose()[0].tolist(),object_velocity=product.get_linear_velocity().tolist(),
                        object_orientation_wxyz=product.get_world_pose()[1].tolist(),
                        joint_positions=arm.get_joint_positions().tolist(),amr_position=amr.get_world_pose()[0].tolist(),
                        amr_orientation_wxyz=amr.get_world_pose()[1].tolist())
    (Path(a.output)/'READY').write_text('single world running')
    e.event('scope',humanoid_supply_executed=bool(g1),patrol_executed=bool(patrol),
            execution_mode='classical_baseline' if a.classical_baseline else 'learned_required',
            classical_task_fallback_allowed=a.classical_baseline,inspection_authority=tasks.inspection_authority,
            physics_hz=200,render_hz=a.render_fps,record_hz=a.record_fps,passive_alignment_guides=True,
            object_initialization='one new carton at rack' if g1 else 'one new carton at feed',subsequent_object_pose_commands=False)
    supplied=False;groot_success=False;g1_attempts=[];grasp_assist_used=False
    if a.profile_seconds:
        import cProfile,pstats
        profiler=cProfile.Profile();started=time.perf_counter();sim_before=world.current_time
        profiler.enable();advance(a.profile_seconds,'performance_measurement');profiler.disable();recorder.flush()
        wall=time.perf_counter()-started
        profiler.dump_stats(str(Path(a.output)/'loop.prof'))
        with (Path(a.output)/'profile.txt').open('w') as report:
            pstats.Stats(profiler,stream=report).strip_dirs().sort_stats('cumulative').print_stats(65)
        e.finish('measured',simulation_seconds=world.current_time-sim_before,loop_wall_seconds=wall,
                 stage_wall_seconds=timings,record_queue_wait_s=recorder.wait_seconds,real_time_factor=(world.current_time-sim_before)/wall,video_frames=frame,video_fps=a.record_fps,
                 factory_production_completed=False,production_started=False)
        if nav:nav.close()
        raise SystemExit(0)
    if g1:
        advance(1.,'g1_stabilize');begin('supply_parcel','g1')
        from factory.g1_supply_policy import try_groot
        if a.g1_recovery_only:e.event('g1_policy_skipped',reason='explicit traditional recovery isolation',groot_executed=False,groot_success=False)
        for attempt in range(0 if a.g1_recovery_only else 2):
            try:groot_success,reason=try_groot(g1,product,g1_camera,advance,e.event,a.groot_actions,attempt,Path(a.output)/'groot_inputs')
            except Exception as exc:reason=repr(exc)
            g1_attempts.append({'attempt':attempt,'success':groot_success,'reason':reason})
            if groot_success:break
            tasks.transition('supply_parcel','g1','failed',reason=reason,control_source='learned_GR00T')
            if attempt==0 or a.classical_baseline:
                tasks.transition('supply_parcel','g1','retrying',recovery='fresh learned observation' if attempt==0 else 'explicit diagnostic baseline')
                begin('supply_parcel','g1')
        if not groot_success and not a.classical_baseline:
            e.event('learned_policy_required_failure',robot='g1',policy='GR00T',attempts=g1_attempts,traditional_fallback_used=False)
            raise RuntimeError('GR00T supply failed after learned retries; scripted supply is prohibited')
        if groot_success:supplied=True
        else:
            from factory.g1_recovery import G1Recovery
            e.event('control_mode_changed',robot='g1',previous='initial_hold' if a.g1_recovery_only else 'learned_GR00T',current='traditional_arm_IK_with_Homie',groot_success=False)
            def recovery_event(kind,**values):
                e.event(kind,**values)
                if kind=='g1_visual_hand_gap' and values['phase'] in ['palm_clamp','palm_realign','rack_lift','rack_withdraw','carry_pose','lower_to_conveyor']:
                    pose=camera.get_world_pose();box=product.get_world_pose()[0]
                    from scipy.spatial.transform import Rotation
                    q=g1_robot.get_world_pose()[1]
                    front=Rotation.from_quat(q[[1,2,3,0]]).apply([.7,.25,.25])
                    set_camera_view(box+front,box+[0,0,.055],camera_prim_path=camera.prim_path)
                    for _ in range(8):world.render()
                    save_rgb(camera,Path(a.output)/'grasp_closeups'/(values['phase']+'.png'))
                    camera.set_world_pose(*pose)
                    for _ in range(5):world.render()
            recovery=G1Recovery(g1,lambda seconds,phase:advance(seconds,'g1_'+phase),recovery_event,allow_assist=a.grasp_assist)
            supplied=recovery.supply(product)
            grasp_assist_used=bool(recovery.assist and recovery.assist.used)
        observe()
        accepted=supplied and feed_geometry(product) and tasks.confirm_handoff(product.name,'conveyor_feed',FEED_CENTER,FEED_HALF_EXTENT,max_speed=.03,required_quality='uninspected')
        tasks.transition('supply_parcel','g1','succeeded' if accepted else 'failed',groot_success=groot_success,physical_supply_success=bool(accepted))
        if not accepted:raise RuntimeError('Physical G1 supply failed; downstream not started')
        g1.command[:]=0
        if not groot_success:
            recovery.navigate([-2.55,-.90],-np.pi/2,10.,'clear_conveyor')
            g1.command[:]=0
    begin('inspect_parcel','inspection_cell')
    belt(.15)
    for _ in range(400):
        advance(.05,'feed_to_inspection')
        if product.get_world_pose()[0][0]>=-1.25:break
    else:raise RuntimeError('feed conveyor stalled')
    belt(0.);advance(.5,'inspect')
    aligned=abs(product.get_world_pose()[0][1]+2.)<.05
    e.event('conveyor_alignment_check',aligned=bool(aligned),position=product.get_world_pose()[0].tolist(),maximum_lateral_error_m=.05)
    if not aligned:raise RuntimeError('Passive alignment did not reach inspection center; quality stage inhibited')
    # Keep the same mount as the reference-capture cell; lateral carton
    # variation is represented by physical calibration poses, not pose-based
    # camera recentering. Flush the renderer before acquiring the observation.
    for _ in range(8):world.render()
    for inspection_attempt in range(3):
        image=Path(a.output)/f'inspection_{inspection_attempt:02d}.png'
        save_rgb(inspection,image);payload=image.read_bytes()
        request=urllib.request.Request('http://127.0.0.1:18768/inspect',json.dumps({'png_base64':base64.b64encode(payload).decode()}).encode(),{'Content-Type':'application/json'})
        def inspect_request():
            with urllib.request.urlopen(request,timeout=180) as response:return json.load(response)
        try:
            from concurrent.futures import ThreadPoolExecutor
            before=world.current_time;observed_position,observed_orientation=product.get_world_pose()
            observed_position=observed_position.copy();observed_orientation=observed_orientation.copy()
            with ThreadPoolExecutor(max_workers=1) as pool:
                future=pool.submit(inspect_request)
                while not future.done():advance(.025,'inspect')
                decision=future.result()
            observation_drift=float(np.linalg.norm(product.get_world_pose()[0]-observed_position))
            rotation_drift=float(2*np.arccos(np.clip(abs(np.dot(observed_orientation,product.get_world_pose()[1])),0.,1.)))
            e.event('inspection_async_wait',simulation_advanced_s=world.current_time-before,
                    inspected_object_drift_m=observation_drift,rotation_drift_rad=rotation_drift,other_robots_continued=True)
            if observation_drift>.005 or rotation_drift>.035:raise RuntimeError('Inspection object moved while model was reasoning; discard stale decision')
            assert decision['image_sha256']==hashlib.sha256(payload).hexdigest()
            (Path(a.output)/f'inspection_{inspection_attempt:02d}.json').write_text(json.dumps(decision,indent=2))
            (Path(a.output)/'inspection.json').write_text(json.dumps(decision,indent=2))
            observe();quality=tasks.inspect(product.name,decision['model']['decision'],decision['baseline']['decision'])
            if quality!='uncertain':break
            reason='uncertain reasoner decision; reobserve without advancing belt'
        except Exception as exc:
            quality='uncertain';reason=repr(exc)
        tasks.transition('inspect_parcel','inspection_cell','failed',reason=reason,attempt=inspection_attempt)
        if inspection_attempt==2:raise RuntimeError('Inspection retry budget exhausted; downstream inhibited')
        tasks.transition('inspect_parcel','inspection_cell','retrying',reason=reason)
        begin('inspect_parcel','inspection_cell')
        advance(.2,'inspect')
        y=-2.;x=-1.25+(.015 if inspection_attempt==0 else -.015)
        set_camera_view(np.array([x,y-.34,1.22]),np.array([-1.25,y,belt_z+.055]),camera_prim_path=inspection.prim_path)
        e.event('inspection_camera_reobserve',position=[x,y-.34,1.22],
                source='explicit simulated camera offset; inspection arm remains fixed')
        for _ in range(8):world.render()
    tasks.transition('inspect_parcel','inspection_cell','succeeded',quality=quality)
    if quality!='good':raise RuntimeError('Inspection authority blocked downstream handoff')
    begin('transfer_parcel','conveyor');belt(.30)
    for _ in range(300):
        advance(.05,'conveyor_transfer')
        if product.get_world_pose()[0][0]>=2.:break
    else:raise RuntimeError('loading conveyor stalled')
    belt(0.);advance(.5,'conveyor_transfer');observe()
    if not tasks.confirm_handoff(product.name,'loading_input',(2.,-2.,belt_z),(.08,.12,.025),max_speed=.02):
        raise RuntimeError('Loading input gate rejected actual carton')
    tasks.transition('transfer_parcel','conveyor','succeeded')
    select_sensors('learned_PI05')
    for _ in range(8):world.render()
    from factory.vla_loading import try_pi05
    begin('load_parcel','loading_franka');learned_success=False;attempts=[]
    for attempt in range(2):
        try:
            learned_success,reason=try_pi05(arm,product,{'image':external,'image2':wrist},advance,e.event,a.vla_steps,attempt,Path(a.output)/'vla_inputs')
        except Exception as exc:reason=repr(exc)
        attempts.append({'attempt':attempt,'learned_success':learned_success,'reason':reason})
        if learned_success:break
        tasks.transition('load_parcel','loading_franka','failed',reason=reason,control_source='learned_PI05')
        if attempt==0 or a.classical_baseline:
            tasks.transition('load_parcel','loading_franka','retrying',recovery='fresh learned observation' if attempt==0 else 'explicit diagnostic baseline')
            begin('load_parcel','loading_franka')
    recovered=False
    if not learned_success and a.classical_baseline:
        e.event('control_mode_changed',previous='learned_PI05',current='traditional_recovery',vla_success=False)
        recovered=FrankaRecovery(arm,advance,e.event).grasp_and_place(product,[2.45,-3.18,.2725])
    if not (learned_success or recovered):
        e.event('learned_policy_required_failure',robot='loading_franka',policy='PI05',attempts=attempts,traditional_fallback_used=False)
        raise RuntimeError('PI05 loading failed after learned retries; scripted Pick & Place is prohibited')
    observe()
    accepted=tasks.confirm_handoff(product.name,'shipping_amr',(2.45,-3.18,.2725),(.10,.10,.035),max_speed=.03)
    tasks.transition('load_parcel','loading_franka','succeeded' if accepted else 'failed',learned_success=learned_success,traditional_recovery_success=recovered)
    if not accepted:raise RuntimeError('Physical cargo handoff rejected')
    dispatch_success=False
    if nav:
        begin('dispatch_parcel','shipping_amr')
        arm_safe=FrankaRecovery(arm,advance,e.event)
        arm_safe.move([2.25,-2.45,1.12],3.,'clear_amr_departure')
        for _ in range(1200):
            advance(.1,'await_nav2')
            if nav.last_scan<0 or world.current_time-nav.last_scan>2:
                raise RuntimeError('RTX scan stream stale; dispatch inhibited')
            if nav.counts['amcl'] and nav.send_goal(5.5,-3.4):break
        else:raise TimeoutError('Nav2/AMCL never ready')
        from factory.cargo_metrics import relative_position
        base_position,base_orientation=amr.get_world_pose()
        cargo_before=relative_position(product.get_world_pose()[0],base_position,base_orientation)
        maximum_cargo_drift=0.
        for _ in range(1800):
            advance(.1,'dispatch')
            base_position,base_orientation=amr.get_world_pose()
            maximum_cargo_drift=max(maximum_cargo_drift,float(np.linalg.norm(
                relative_position(product.get_world_pose()[0],base_position,base_orientation)-cargo_before)))
            status=nav.status()
            if status!='running':break
        else:status='timeout'
        advance(1.,'dispatch');pos=amr.get_world_pose()[0];obj=product.get_world_pose()[0]
        base_position,base_orientation=amr.get_world_pose()
        maximum_cargo_drift=max(maximum_cargo_drift,float(np.linalg.norm(
            relative_position(obj,base_position,base_orientation)-cargo_before)))
        dispatch_success=bool(status=='succeeded' and np.linalg.norm(pos[:2]-[5.5,-3.4])<.35 and obj[2]>.22 and maximum_cargo_drift<.10)
        tasks.transition('dispatch_parcel','shipping_amr','succeeded' if dispatch_success else 'failed',nav2_status=status,
                         cargo_metric_frame='measured AMR body',maximum_cargo_drift_m=maximum_cargo_drift,
                         pose=pos.tolist(),cargo_position=obj.tolist(),sensor_counts=nav.counts,amcl=nav.latest_amcl)
    recorder.flush()
    (Path(a.output)/'performance.json').write_text(json.dumps({'stage_wall_seconds':timings,'record_queue_wait_s':recorder.wait_seconds,'simulation_seconds':world.current_time},indent=2))
    e.finish('succeeded' if (dispatch_success if nav else accepted) else 'failed',
             execution_mode='classical_baseline' if a.classical_baseline else 'learned_required',
             learned_factory_complete=bool(not a.classical_baseline and groot_success and learned_success and dispatch_success),
             inspection_authority=tasks.inspection_authority,
             inspection_quality=quality,physical_load_success=accepted,vla_policy_executed=True,
             vla_success=learned_success,vla_attempts=attempts,traditional_recovery_success=recovered,
             nav2_executed=bool(nav),dispatch_success=dispatch_success,object_teleported=False,object_attached=grasp_assist_used,
             temporary_grasp_assist_used=grasp_assist_used,
             video_frames=frame,video_fps=a.record_fps,factory_production_completed=bool(supplied and dispatch_success),
             g1_supply_success=supplied,groot_success=groot_success,g1_attempts=g1_attempts,groot_policy_executed=bool(g1_attempts),
             patrol_waypoints=patrol.waypoint if patrol else 0,patrol_fallen=patrol.fallen if patrol else None,
             patrol_alert=watch.alerted if watch else False,
             remaining=[] if supplied and dispatch_success else ['Full rack-to-dispatch completion'])
    if a.gui and a.hold_gui:
        import omni.timeline
        omni.timeline.get_timeline_interface().pause()
        while app.is_running():app.update();time.sleep(1/60)
    if nav:nav.close()
except Exception as exc:
    if 'recorder' in locals():recorder.flush()
    for task,status in list(tasks.tasks.items()):
        if status in {'running','started'}:tasks.transition(task,'factory_supervisor','failed',reason=repr(exc))
    e.finish('failed',error=repr(exc),video_frames=locals().get('frame',0),video_fps=a.record_fps,
             execution_mode='classical_baseline' if a.classical_baseline else 'learned_required',learned_factory_complete=False,
             inspection_authority=tasks.inspection_authority,g1_attempts=locals().get('g1_attempts',[]),
             vla_attempts=locals().get('attempts',[]),vla_policy_executed=bool(locals().get('attempts',[])),
             traditional_recovery_success=locals().get('recovered',False),
             factory_production_completed=False,groot_success=locals().get('groot_success',False),
             g1_supply_success=locals().get('supplied',False),
             groot_policy_executed=bool(locals().get('g1_attempts',[])),
             vla_success=locals().get('learned_success',False),
             temporary_grasp_assist_used=bool(getattr(getattr(locals().get('recovery'),'assist',None),'used',False)),
             object_teleported=False);raise
finally:
    if 'recorder' in locals():recorder.close()
    app.close()
