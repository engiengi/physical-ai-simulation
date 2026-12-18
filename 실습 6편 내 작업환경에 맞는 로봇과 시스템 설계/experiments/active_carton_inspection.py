"""Independent physical eye-in-hand inspection of full-size factory cartons."""
import argparse
import os
import json
import sys
import time
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument('--output', required=True)
p.add_argument('--variants', nargs='+', choices=['normal', 'open_cut_top', 'side_tear'], default=['normal', 'open_cut_top', 'side_tear'])
p.add_argument('--motion-only', action='store_true')
p.add_argument('--scene-style',choices=['baseline','industrial','industrial_detail'],default='baseline')
p.add_argument('--inline-reject', action='store_true',
               help='Real Cosmos routes good cartons forward and defects directly sideways at this stop')
p.add_argument('--arm-reject', action='store_true',
               help='Use the inspection Franka to push; only a passive chute remains')
p.add_argument('--normal-source', choices=['factory', 'layout'], default='factory',
               help='Use the production GR00T brown-box USD or the authored layout carton')
p.add_argument('--carton-yaw-deg', type=float, nargs='+', default=[0.],
               help='One physical yaw for all cases, or one per variant; never sent to Cosmos')
p.add_argument('--carton-offset-xy',type=float,nargs=2,default=[0.,0.])
p.add_argument('--carton-quaternion',type=float,nargs=4,
               help='Replay a measured incoming carton orientation, WXYZ; initialization only')
p.add_argument('--sensor-handoffs',action=argparse.BooleanOptionalAction,default=True,
               help='Use RGB-D carton observations; --no-sensor-handoffs is a simulator-geometry diagnostic')
p.add_argument('--station-settle-seconds',type=float,default=.5)
p.add_argument('--gui', action='store_true')
p.add_argument('--hold-gui', action='store_true')
p.add_argument('--livestream', action='store_true', help='Stream the running Isaac Sim GUI over WebRTC')
p.add_argument('--wait-for-start', action='store_true', help='Wait for Start before inspecting each carton')
p.add_argument('--server', default='http://127.0.0.1:18768')
p.add_argument('--record-video',action=argparse.BooleanOptionalAction,default=None)
a = p.parse_args()
if a.gui and a.livestream:p.error('Choose --gui or --livestream')
view_enabled=a.gui or a.livestream
record_video=(not view_enabled) if a.record_video is None else a.record_video
if a.wait_for_start and not view_enabled:p.error('--wait-for-start requires a live GUI')
if a.arm_reject:
    a.inline_reject = True
if a.inline_reject and (a.motion_only or a.normal_source != 'factory'):
    p.error('--inline-reject requires actual Cosmos and centre-origin production cartons')
if len(a.carton_yaw_deg) not in [1, len(a.variants)]:
    p.error('--carton-yaw-deg must contain one angle or one per variant')
yaws = a.carton_yaw_deg*len(a.variants) if len(a.carton_yaw_deg) == 1 else a.carton_yaw_deg
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
out = Path(a.output)
if (out/'events.jsonl').exists():
    raise RuntimeError('Choose a new evidence directory')
out.mkdir(parents=True, exist_ok=True)
from factory.evidence import Evidence, FrameRecorder, save_rgb
e = Evidence(out, 'independent physical robot camera inspection; no full factory completion claim')
from isaacsim import SimulationApp
kit_args=[]
if a.livestream:
    for key,value in [('publicIp',os.environ.get('ISAACSIM_HOST','')),
                      ('signalPort',os.environ.get('ISAACSIM_SIGNAL_PORT','49100')),
                      ('streamPort',os.environ.get('ISAACSIM_STREAM_PORT','47998'))]:
        if value:kit_args.append(f'--/exts/omni.kit.livestream.app/primaryStream/{key}={value}')
    kit_args.append('--/exts/omni.services.livestream.session/quitOnSessionEnded=false')
app = SimulationApp({'headless': not a.gui, 'hide_ui':not view_enabled,
                     'renderer': 'RaytracedLighting', 'anti_aliasing': 0,
                     'window_width':1600,'window_height':900,'extra_args':kit_args})
recorder = None
try:
    import numpy as np
    import omni.usd
    import carb
    if a.livestream:
        from isaacsim.core.utils.extensions import enable_extension
        enable_extension('omni.kit.livestream.app');app.update()
    from pxr import UsdGeom, UsdPhysics, PhysxSchema, Gf
    from isaacsim.core.api import World
    from isaacsim.core.prims import SingleArticulation, SingleRigidPrim
    from isaacsim.core.utils.stage import open_stage, add_reference_to_stage
    from isaacsim.core.utils.types import ArticulationAction
    from isaacsim.core.utils.viewports import set_camera_view
    from isaacsim.sensors.camera import Camera
    from factory.active_inspection import ARM, CAMERA, SCAN_CENTER, install_station, mount_camera, ActiveInspection
    from factory.layout_assets import Assets
    from factory.reject_station import torn_carton, build_reject_station, RejectStation
    from factory.arm_reject import build_arm_reject_station, ArmReject
    open_stage('/factory/scenes/factory_v2.usda')
    stage = omni.usd.get_context().get_stage()
    for n in ['G1', 'Go2', 'ShippingAMR', 'LoadingFranka']:
        stage.RemovePrim('/World/Robots/'+n)
    stage.RemovePrim('/World/Products')
    config = install_station(stage)
    height = json.loads(Path('/factory/configs/factory_v2.json').read_text())['conveyor']['surface_height_m']
    reject_config = (build_arm_reject_station(stage, height) if a.arm_reject else
                     build_reject_station(stage, height, layout='at_inspection') if a.inline_reject else None)
    if reject_config:
        reject_config['requires_arm_clearance'] = True
        config['reject_station'] = reject_config
    conveyor_paths = json.loads(Path('/factory/configs/factory_v2.json').read_text())['conveyor']['contact_paths']
    belt_surfaces = [PhysxSchema.PhysxSurfaceVelocityAPI(stage.GetPrimAtPath(path)) for path in conveyor_paths]
    def belt(speed):
        for surface in belt_surfaces:
            surface.GetSurfaceVelocityAttr().Set(Gf.Vec3f(speed, 0., 0.))
        e.event('conveyor_command', direction='x', speed_m_s=speed,
                control='physical roller surface velocity', object_pose_command=False)
    belt(0.)
    art = Assets(stage)
    products = []
    for i, variant in enumerate(a.variants):
        name = f'active_carton_{i:03d}'
        if variant == 'normal':
            if a.normal_source == 'layout':
                prim = art.carton(name, [-6., 10.+i, .02], 'normal', size=(.2, .2, .2))
            else:
                path = '/World/Products/'+name
                add_reference_to_stage('/factory/assets/arena_supply/brown_box/brown_box.usd', path)
                for prim in stage.Traverse():
                    if str(prim.GetPath()).startswith(path+'/') and prim.HasAPI(UsdPhysics.RigidBodyAPI):
                        prim.RemoveAPI(UsdPhysics.RigidBodyAPI)
                prim = stage.GetPrimAtPath(path)
                UsdPhysics.RigidBodyAPI.Apply(prim)
                UsdPhysics.MassAPI.Apply(prim).CreateMassAttr(.12)
                xf = UsdGeom.Xformable(prim)
                xf.ClearXformOpOrder()
                xf.AddTranslateOp().Set(Gf.Vec3d(-6., 10.+i, .12))
                xf.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Quatd(1., 0., 0., 0.))
                xf.AddScaleOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Vec3d(1., 1., 1.))
        else:
            torn_carton(stage, name, (.2, .2, .2), [1., 0., 0., 0.], style=variant)
            # Separate waiting cartons before the first physics step.
            xf = UsdGeom.Xformable(stage.GetPrimAtPath('/World/Products/'+name))
            xf.GetOrderedXformOps()[0].Set(Gf.Vec3d(-6., 10.+i, .12))
        products.append((name, variant))
    from factory.scene_dressing import install,physics_signature
    signature=physics_signature(stage)
    config['scene_dressing']=install(stage,a.scene_style)
    if signature!=physics_signature(stage):raise RuntimeError('Scene dressing changed task physics')
    carb.settings.get_settings().set_int('/persistent/physics/numThreads', 4)
    world = World(stage_units_in_meters=1., physics_dt=.005, rendering_dt=.05)
    # This isolated runner resets referenced rigid cartons between cases.
    # Keep physics-to-USD updates enabled so all newly mounted RGB-D cameras
    # observe that same physical pose, including sleeping referenced bodies.
    world.get_physics_context().enable_fabric(False)
    arm = world.scene.add(SingleArticulation(ARM, name='inspection_arm'))
    objects = [world.scene.add(SingleRigidPrim('/World/Products/'+n, name=n)) for n, _ in products]
    camera = Camera(CAMERA, resolution=(640, 480))
    record = Camera('/World/ActiveInspectionRecord', resolution=(1280, 720))
    world.reset()
    arm.set_joint_positions(np.array([0., -.785, 0., -2.356, 0., 1.571, .785, .015, .015]))
    arm.apply_action(ArticulationAction(joint_positions=arm.get_joint_positions()))
    mount_camera(camera)
    record.initialize()
    record.set_focal_length(2.8); record.set_horizontal_aperture(3.6); record.set_clipping_range(.01, 100.)
    eye = np.array([SCAN_CENTER[0]+1.8, -4.65, 2.65]); look = np.array([SCAN_CENTER[0], -2., .95])
    if reject_config:
        eye = np.array(reject_config['record_eye']); look = np.array(reject_config['record_look'])
    set_camera_view(eye, look, camera_prim_path=record.prim_path)
    if view_enabled:
        set_camera_view(eye, look)
    for _ in range(16):
        world.render()
    controller = ActiveInspection(stage, arm, camera, e.event)
    reject_sensor = station_sensor = None
    if a.sensor_handoffs:
        from factory.carton_rgbd import RejectRGBD, ConveyorTracker
        station_sensor = ConveyorTracker(e.event,out/'station_tracking',belt_height=height,
                                        optimized=True,strict_time=True,inspection_x=SCAN_CENTER[0])
        if reject_config:
            reject_sensor = RejectRGBD(reject_config,e.event,out/'reject_tracking')
        for view in station_sensor.views:view.save_images=record_video
        if reject_sensor:reject_sensor.save_images=record_video
        import omni.replicator.core as rep
        rep.orchestrator.set_capture_on_play(True)
        for _ in range(8):world.render()
    def gui_infer_wait(infer):
        # Keep the local viewport responsive while inference owns a worker thread.
        # Hold current joint targets while continuing physics, sensors and rendering.
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(infer)
            while not future.done():
                if not app.is_running():
                    raise RuntimeError('GUI closed during inspection inference')
                advance(.02,'inspection_inference_wait')
            return future.result()
    recorder = FrameRecorder()
    tick = frame = 0
    active = None
    review_paused=False
    current_case='Preparing scene'
    if view_enabled:
        import omni.ui as ui
        def resume_review():
            global review_paused
            review_paused=False
        review_window=ui.Window('Exercise 3-3 | Active inspection',width=430,height=170)
        with review_window.frame:
            with ui.VStack(spacing=6):
                review_label=ui.Label(current_case,word_wrap=True)
                with ui.HStack(spacing=6):
                    start_button=ui.Button('Start',clicked_fn=resume_review)
                ui.Label('Observe: camera views, decision, physical routing.',word_wrap=True)
    def wait_for_review():
        if not view_enabled:return
        if not app.is_running():raise RuntimeError('Live window closed before completion')
        if review_paused:
            world.pause();started=time.monotonic()
            review_label.text=current_case+' | Ready. Click Start.'
            e.event('waiting_for_start',case=current_case)
            while review_paused and app.is_running():app.update();time.sleep(1/60)
            if not app.is_running():raise RuntimeError('Live window closed before completion')
            world.play()
            e.event('trial_started',case=current_case,waiting_wall_s=time.monotonic()-started)
        start_button.enabled=False
        review_label.text=current_case+' | Running'
    def hold_review(message):
        if not (view_enabled and a.hold_gui):return
        world.pause();review_label.text=message+' | File > Exit to close.'
        start_button.enabled=False
        print('LIVE_REVIEW_COMPLETE: '+message,flush=True)
        while app.is_running():app.update();time.sleep(1/60)
    def advance(seconds, phase):
        global tick, frame
        for _ in range(round(seconds/.005)):
            if tick%10==0:wait_for_review()
            world.step(render=False); tick += 1
            if tick % 10 == 0:
                world.render()
                if station_sensor and active:
                    station_sensor.update(world.current_time,active.name)
                if reject_sensor and active and phase.startswith('reject'):
                    reject_sensor.update(world.current_time,active.name)
                if record_video:
                    recorder.save(record, out/'frames'/f'{frame:06d}.png')
                    recorder.save(camera, out/'wrist_frames'/f'{frame:06d}.png')
                e.event('inspection_motion_sample', simulation_time_s=world.current_time, video_frame=frame,
                        phase=phase, joint_positions=arm.get_joint_positions().tolist(),
                        object_id=active.name if active else None,
                        object_position=active.get_world_pose()[0].tolist() if active else None,
                        object_quaternion=active.get_world_pose()[1].tolist() if active else None)
                frame += 1
    stage.GetRootLayer().Export(str(out/'initial_scene.usda'))
    (out/'condition.json').write_text(json.dumps({**config, 'variants_for_evaluation_only': a.variants,
        'carton_yaw_deg_for_evaluation_only': yaws,
        'carton_offset_xy':a.carton_offset_xy,'carton_quaternion':a.carton_quaternion,
        'reject_sensor_handoffs':a.sensor_handoffs,
        'normal_source': a.normal_source,
        'camera_resolution': [640, 480], 'motion_only': a.motion_only, 'video_fps': 20,
        'inference_wait': 'physics continues at held joint targets during inference; latency logged',
        'initialization': 'each carton explicitly fixtured at station; no supply claim'}, indent=2))
    results = []
    for i, ((name, variant), product) in enumerate(zip(products, objects)):
        if active and not a.inline_reject:
            active.set_world_pose(np.array([-6., 10.+i, .12]))
            active.set_linear_velocity(np.zeros(3)); active.set_angular_velocity(np.zeros(3))
        active = product
        current_case=f'Case {i+1}/{len(products)}: {variant}'
        bottom_origin = variant == 'normal' and a.normal_source == 'layout'
        origin_z = height+.004 if bottom_origin else height+.104
        half_angle = np.deg2rad(yaws[i])/2.
        product.set_world_pose(np.array([SCAN_CENTER[0]+a.carton_offset_xy[0], -2.+a.carton_offset_xy[1], origin_z]),
                               np.array(a.carton_quaternion or [np.cos(half_angle), 0., 0., np.sin(half_angle)]))
        product.set_linear_velocity(np.zeros(3)); product.set_angular_velocity(np.zeros(3))
        e.event('inspection_station_initialization', object_id=name, variant_for_evaluation_only=variant,
                carton_yaw_deg_for_evaluation_only=yaws[i], supply_executed=False, camera_mounted_on_hand=True)
        advance(a.station_settle_seconds, 'inspection_station_settle')
        def station_observation():
            return station_sensor.latest(world.current_time,product.name) if station_sensor else None
        if station_sensor:
            for _ in range(15):
                if station_observation() is not None:break
                advance(.1,'await_station_rgbd')
            observed=station_observation()
            if observed is None:raise RuntimeError('No fresh RGB-D carton at inspection station; no truth fallback')
            center=np.asarray(observed['position'])
            e.event('inspection_target_observation',**observed)
        else:
            center = product.get_world_pose()[0]+np.array([0., 0., .1 if bottom_origin else 0.])
        if a.wait_for_start:
            review_paused=True
            start_button.enabled=True
            print('LIVE_REVIEW_READY: '+current_case,flush=True)
            wait_for_review()
        row = controller.inspect(product, center, advance, out/'inspection_inputs', name,
                                 server=a.server, motion_only=a.motion_only,
                                 direct_arm_reject=a.arm_reject,
                                 object_observer=station_observation if station_sensor else None,
                                 infer_wait=gui_infer_wait if view_enabled else None)
        row.update(object_id=name, truth='good' if variant == 'normal' else 'defect', variant=variant,
                   carton_yaw_deg=yaws[i],
                   asset_source=a.normal_source if variant == 'normal' else 'production reject_station.torn_carton')
        row['correct'] = row['decision'] == row['truth']
        if row['decision'] != 'defect':
            advance(2.5, 'inspection_decision')
        if reject_config:
            if row['decision'] == 'defect':
                belt(0.)
                if a.arm_reject:
                    row['routing'] = ArmReject(reject_config, controller, e.event).divert(
                        product, advance, row['decision'],
                        placement_validator=(lambda:reject_sensor.placement(world.current_time,product.name)) if reject_sensor else None,
                        station_observation=station_observation if station_sensor else None)
                else:
                    row['routing'] = RejectStation(stage, reject_config, e.event).divert(
                        product, advance, row['decision'], clearance_validator=controller.line_clearance)
                row['routing']['destination'] = 'reject_bin'
            elif row['decision'] == 'good':
                belt(.12)
                try:
                    for _ in range(240):
                        advance(.05, 'good_forward')
                        if not controller.line_clearance()['clear']:
                            raise RuntimeError('Inspection arm moved into the conveyor path')
                        observed=station_observation() if station_sensor else None
                        if station_sensor and observed is None:
                            raise RuntimeError('Downstream RGB-D lost; conveyor stopped without truth fallback')
                        if (observed['position'][0] if observed else product.get_world_pose()[0][0]) >= -.45:
                            break
                    else:
                        raise RuntimeError('Good carton did not reach downstream stop')
                finally:
                    belt(0.)
                advance(.7, 'good_forward_settle')
                observed=station_observation() if station_sensor else None
                if station_sensor and observed is None:raise RuntimeError('No downstream RGB-D handoff observation')
                position = np.asarray(observed['position']) if observed else product.get_world_pose()[0]
                velocity = np.asarray(observed['velocity']) if observed else product.get_linear_velocity()
                row['routing'] = {'destination': 'downstream', 'success': bool(position[0] > -.48 and
                                  abs(position[1]+2.) < .06 and np.linalg.norm(velocity) < .04),
                                  'position': position.tolist(), 'reject_actuator_used': False,
                                  'source':'RGB-D' if station_sensor else 'simulator-geometry diagnostic'}
                e.event('good_forward_handoff', object_id=name, **row['routing'])
            else:
                belt(0.)
                row['routing'] = {'destination': 'held_for_reinspection', 'success': False,
                                  'reject_actuator_used': False}
                e.event('quality_route_blocked', object_id=name, decision=row['decision'])
            save_rgb(record, out/(name+'_route.png'))
            advance(1., 'route_result')
        results.append(row)
        (out/'inspection_results.json').write_text(json.dumps(results, indent=2))
    recorder.flush()
    save_rgb(record, out/'final.png')
    passed = all(r['correct'] for r in results) if not a.motion_only else True
    if reject_config:
        passed = passed and all(r['routing']['success'] for r in results) and not controller.contacts
    e.finish('succeeded' if passed else 'failed', results=results, video_frames=frame if record_video else 0, video_fps=20,record_video=record_video,
             motion_only=a.motion_only, factory_production_completed=False, model='Cosmos Reason1-7B facts_v4',
             unintended_contacts=len(controller.contacts), inline_reject=a.inline_reject,
             simulation_duration_s=world.current_time)
    hold_review(('Completed' if passed else 'Failed')+': '+', '.join(r['variant']+' decision='+r['decision']+(', routing='+('succeeded' if r['routing']['success'] else 'failed') if 'routing' in r else '') for r in results))
except Exception as exc:
    import traceback
    (out/'exception.txt').write_text(traceback.format_exc())
    if recorder:
        recorder.flush()
    e.event('active_inspection_failure', error=repr(exc))
    e.finish('failed', error=repr(exc), video_frames=locals().get('frame', 0) if record_video else 0, video_fps=20,record_video=record_video,
             factory_production_completed=False, results=locals().get('results', []),
             inline_reject=a.inline_reject,
             unintended_contacts=len(controller.contacts) if 'controller' in locals() else None)
    if 'hold_review' in locals():hold_review('Failed: '+str(exc))
    raise
finally:
    if recorder:
        recorder.close()
    app.close()
