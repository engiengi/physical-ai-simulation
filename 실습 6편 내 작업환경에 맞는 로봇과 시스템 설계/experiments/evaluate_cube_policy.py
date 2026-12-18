"""Independent learned-only evaluation on the actual 20 cm supply carton.

No teacher imports or fallback. Initialisation is explicit, not G1 supply evidence.
"""
import argparse,json,sys,time,urllib.request,os
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--source',required=True);p.add_argument('--output',required=True)
p.add_argument('--episodes',type=int,default=3);p.add_argument('--steps',type=int,default=600)
p.add_argument('--server',default='http://127.0.0.1:18765');p.add_argument('--seed',type=int,default=142)
p.add_argument('--large-tote',action='store_true')
p.add_argument('--production-fixtures',action='store_true')
p.add_argument('--validation-protocol')
p.add_argument('--study-protocol')
p.add_argument('--zero-delay',action='store_true')
p.add_argument('--sensor-handoffs',action='store_true',help='Use calibrated RGB-D for placement and release evidence')
p.add_argument('--livestream',action='store_true')
p.add_argument('--wait-for-start',action='store_true')
p.add_argument('--hold-gui',action='store_true')
p.add_argument('--record-video',action=argparse.BooleanOptionalAction,default=None)
p.add_argument('--action-steps',type=int,default=10)
a=p.parse_args()
if not 1<=a.action_steps<=50:p.error('--action-steps must be 1..50')
record_video=(not a.livestream) if a.record_video is None else a.record_video
if (a.wait_for_start or a.hold_gui) and not a.livestream:p.error('Live review requires --livestream')
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from factory.evidence import Evidence,FrameRecorder,save_rgb
out=Path(a.output)
if out.exists():raise RuntimeError('Choose a new evidence directory')
with urllib.request.urlopen(a.server+'/health',timeout=5) as response:health=json.load(response)
if health.get('image_convention')!='isaac_top_left_to_libero_opengl_v1':raise RuntimeError('Unaudited server contract')
source=Path(a.source);config=json.loads((source/'condition.json').read_text())
e=Evidence(out,'independent learned-only 20 cm carton evaluation, not full factory')
from isaacsim import SimulationApp
kit_args=['--/app/hydraEngine/waitIdle=1','--/app/updateOrder/checkForHydraRenderComplete=1000'] if a.zero_delay else []
if a.livestream:
    for key,value in [('publicIp',os.environ.get('ISAACSIM_HOST','')),('signalPort',os.environ.get('ISAACSIM_SIGNAL_PORT','49100')),('streamPort',os.environ.get('ISAACSIM_STREAM_PORT','47998'))]:
        if value:kit_args.append(f'--/exts/omni.kit.livestream.app/primaryStream/{key}={value}')
    kit_args.append('--/exts/omni.services.livestream.session/quitOnSessionEnded=false')
app=SimulationApp({'headless':True,'hide_ui':not a.livestream,'renderer':'RaytracedLighting','anti_aliasing':0,'window_width':1600,'window_height':900,'extra_args':kit_args})
try:
    import numpy as np,omni.usd
    if a.livestream:
        from isaacsim.core.utils.extensions import enable_extension
        enable_extension('omni.kit.livestream.app');app.update()
    from isaacsim.core.api import World
    from isaacsim.core.prims import SingleRigidPrim,SingleArticulation,XFormPrim
    from isaacsim.core.utils.stage import open_stage
    from isaacsim.core.utils.types import ArticulationAction
    from isaacsim.robot.manipulators.examples.franka import Franka
    from isaacsim.sensors.camera import Camera
    from factory.industrial_cell import cargo_geometry
    from factory.full_supply import clear_loading_dock
    from factory.vla_loading import try_pi05
    open_stage(str(source/'initial_scene.usda'));stage=omni.usd.get_context().get_stage()
    if not config.get('dock_clearance_change'):clear_loading_dock(stage,config)
    if a.large_tote:
        from factory.industrial_cell import enlarge_loading_tote
        enlarge_loading_tote(stage,config)
    if a.production_fixtures:
        from factory.production_fixtures import install
        from pxr import UsdGeom,Gf
        fixture=config['production_fixtures'] if stage.GetPrimAtPath('/World/ProductionAlignment/Stop') and config.get('production_fixtures') else install(stage,config)
        stop=UsdGeom.Xformable(stage.GetPrimAtPath(fixture['path'])).GetOrderedXformOps()[0]
        stop.Set(Gf.Vec3d(*(np.asarray(fixture['stop_position'])+[0,0,-fixture['stop_stroke_m']])))
        e.event('independent_fixture_initialization',fixture=fixture,stop='lowered before policy trial',physical_alignment_claimed=False)
    protocol=json.loads(Path(a.validation_protocol).read_text()) if a.validation_protocol else None
    study=json.loads(Path(a.study_protocol).read_text()) if a.study_protocol else None
    if study:
        from factory.learning_conditions import LightingConditions,episode_pose
        lighting=LightingConditions(stage)
        (out/'study_protocol.json').write_text(json.dumps(study,indent=2))
        if a.episodes!=len(study['test_conditions']):raise ValueError('Evaluate every declared test condition')
    if protocol:(out/'validation_protocol.json').write_text(json.dumps(protocol,indent=2))
    if protocol and a.episodes>len(protocol['pi05_validation_seeds']):raise ValueError('Too many episodes for predeclared conditions')
    for path in ['/World/FactoryG1','/World/Robots/Go2','/World/Robots/InspectionFranka']:stage.RemovePrim(path)
    world=World(physics_dt=.005,rendering_dt=.05);world.get_physics_context().enable_fabric(True)
    arm=world.scene.add(Franka('/World/Robots/LoadingFranka',name='arm'))
    amr=world.scene.add(SingleArticulation('/World/Robots/ShippingAMR/Model',name='amr'))
    product=world.scene.add(SingleRigidPrim('/World/Products/industrial_carton_000',name='industrial_carton_000'))
    tray=XFormPrim(config['tray_path'])
    lift=world.scene.add(SingleRigidPrim('/World/Robots/ShippingAMR/Model/lift',name='cargo_lift'))
    external=Camera('/World/IndustrialPolicyExternal',resolution=(256,256))
    wrist=Camera('/World/Robots/LoadingFranka/panda_hand/IndustrialWrist',resolution=(256,256))
    camera=Camera('/World/IndustrialRecord',resolution=(1280,720));world.reset()
    for c in [external,wrist,camera]:c.initialize()
    for _ in range(16):world.render()
    from factory.industrial_cell import RigidMountedFrame
    tray=RigidMountedFrame(lift,tray,e.event)
    carton_sensor=cargo_sensor=None
    if a.sensor_handoffs:
        from factory.carton_rgbd import ConveyorTracker,CargoRGBD
        if not config.get('inline_pick_nest'):
            raise ValueError('Sensor evaluation requires the calibrated production-line scene')
        carton_sensor=ConveyorTracker(e.event,out,belt_height=config['source_position'][2],optimized=True)
        cargo_sensor=CargoRGBD(tray,config['tray_inner_size_m'],e.event,out)
        for view in carton_sensor.views:view.save_images=record_video
        cargo_sensor.save_images=record_video
        for _ in range(12):world.render()
    from omni.kit.viewport.utility import get_active_viewport
    viewport=get_active_viewport()
    if viewport:
        viewport.updates_enabled=a.livestream
        if a.livestream:viewport.set_active_camera('/World/IndustrialRecord')
    wheels=np.array([amr.get_dof_index(x) for x in ['left_wheel_joint','right_wheel_joint']])
    recorder=FrameRecorder();frame=0;episode=0;results=[];q=np.asarray(config['initial_joints'])
    size=config['carton_size_m']
    config.update(server=health,source_scene=str(source),g1_supply_requested=False,inspection_requested=False,
        patrol_requested=False,independent_cell_not_full_factory=True,teacher_executed=False,
        mode='independent-learned-cube-evaluation',record_video=record_video,action_steps=a.action_steps)
    config['placement_authority']='calibrated RGB-D' if a.sensor_handoffs else 'simulator evaluation truth'
    (out/'condition.json').write_text(json.dumps(config,indent=2));stage.GetRootLayer().Export(str(out/'initial_scene.usda'))
    review_paused=False
    finish_requested=False
    current_case='Preparing scene'
    if a.livestream:
        import omni.ui as ui
        def resume_review():
            global review_paused
            review_paused=False
        def finish_review():
            global finish_requested
            finish_requested=True
        review_window=ui.Window('Exercise 3-11 | PI05 evaluation' if study else 'Exercise 3-4 | PI05 loading',width=430,height=200)
        with review_window.frame:
            with ui.VStack(spacing=6):
                review_label=ui.Label(current_case,word_wrap=True)
                with ui.HStack(spacing=6):
                    start_button=ui.Button('Start',clicked_fn=resume_review)
                with ui.HStack(spacing=6):
                    ui.Button('Scene',clicked_fn=lambda:viewport.set_active_camera('/World/IndustrialRecord'))
                    ui.Button('External camera',clicked_fn=lambda:viewport.set_active_camera('/World/IndustrialPolicyExternal'))
                    ui.Button('Wrist camera',clicked_fn=lambda:viewport.set_active_camera('/World/Robots/LoadingFranka/panda_hand/IndustrialWrist'))
                ui.Label(f'Execute {a.action_steps} actions, then observe again. Recording: {record_video}',word_wrap=True)
                finish_button=ui.Button('Finish / Close',clicked_fn=finish_review,enabled=False)
    def wait_for_review():
        if not a.livestream:return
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
        if not (a.livestream and a.hold_gui):return
        world.pause();review_label.text=message+' | Click Finish / Close to exit.'
        start_button.enabled=False
        finish_button.enabled=True
        print('LIVE_REVIEW_COMPLETE: '+message,flush=True)
        while app.is_running() and not finish_requested:app.update();time.sleep(1/60)
    def gui_infer_wait(infer):
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=1) as pool:
            future=pool.submit(infer)
            while not future.done():
                if not app.is_running():raise RuntimeError('Live window closed during inference')
                advance(.05,'policy_inference_wait')
            result=future.result()
        wait_for_review()
        return result
    def advance(seconds,phase):
        global frame
        for i in range(round(seconds/.005)):
            if i%10==0:wait_for_review()
            amr.apply_action(ArticulationAction(joint_velocities=np.zeros(2),joint_indices=wheels))
            world.step(render=False)
            if i%10==9:
                if cargo_sensor:cargo_sensor.mount()
                world.render()
                if carton_sensor:
                    carton_sensor.update(world.current_time,product.name)
                    cargo_sensor.update(world.current_time,product.name)
                if record_video:recorder.save(camera,out/'frames'/f'{frame:06d}.png')
                frame+=1
                e.event('industrial_observation',episode=episode,phase=phase,video_frame=frame-1,
                    object_position=product.get_world_pose()[0].tolist(),simulation_time_s=world.current_time,
                    amr_position=amr.get_world_pose()[0].tolist())
    def geometry():
        if cargo_sensor:return cargo_sensor.latest(world.current_time)
        return cargo_geometry(product,tray,size,config['tray_inner_size_m'],origin='center')
    def observed_carton():
        cargo=cargo_sensor.latest(world.current_time)
        if cargo.get('inside') and cargo.get('object_id')==product.name:
            return {'position':(np.asarray(config['target_position'])+np.asarray(cargo['carton_position_in_tray'])).tolist(),
                    'velocity':[cargo['relative_speed_m_s'],0.,0.]}
        return carton_sensor.latest(world.current_time,product.name)
    for episode in range(a.episodes):
        first=frame;started=time.monotonic()
        if carton_sensor:
            carton_sensor.clear();cargo_sensor.history.clear();cargo_sensor.measurement=None
        amr.set_world_pose(np.asarray(config['amr_chassis_initial_position']),np.array([1.,0.,0.,0.]))
        amr.set_linear_velocity(np.zeros(3));amr.set_angular_velocity(np.zeros(3));amr.set_joint_velocities(np.zeros(amr.num_dof))
        arm.set_joint_positions(q);arm.set_joint_velocities(np.zeros(9));arm.apply_action(ArticulationAction(joint_positions=q))
        seed=protocol['pi05_validation_seeds'][episode] if protocol else a.seed+episode
        delta=np.asarray(protocol['initialization_offsets_m_and_yaw_rad'][episode]) if protocol else np.r_[np.random.default_rng(seed).uniform(-.008,.008,2),0.]
        nominal=np.asarray(config['source_position']).copy()
        if a.production_fixtures:nominal[:2]=fixture['target_xy']
        position=nominal+np.r_[delta[:2],.1]
        orientation=np.array([np.cos(delta[2]/2),0,0,np.sin(delta[2]/2)])
        condition=study['test_conditions'][episode] if study else None
        if condition:
            seed=condition['policy_seed'];position,orientation=episode_pose(config,condition,fixture if a.production_fixtures else None)
            delta=np.asarray(condition['offset_m_yaw_rad'])
            e.event('study_test_condition',episode=episode,condition=condition,lighting=lighting.apply(condition['light_scale']))
        case_id=f" | {condition['id']}" if condition else ''
        current_case=f'Trial {episode+1}/{a.episodes}{case_id}: seed {seed}'
        product.set_world_pose(position,orientation);product.set_linear_velocity(np.zeros(3));product.set_angular_velocity(np.zeros(3))
        e.event('episode_initialized',episode=episode,seed=seed,robot_reset=True,object_reset=True,amr_reset=True,
            initial_position=position.tolist(),yaw_rad=float(delta[2]),predeclared_validation=bool(protocol),
            policy_executed=True,traditional_fallback=False)
        advance(1.,'episode_settle')
        if np.linalg.norm(amr.get_world_pose()[0][:2]-np.asarray(config['amr_chassis_initial_position'])[:2])>.03:
            raise RuntimeError('AMR dock is displaced; refuse to evaluate policy against a missing tray')
        if a.livestream and a.wait_for_start:
            review_paused=True
            start_button.enabled=True
            print('LIVE_REVIEW_READY: '+current_case,flush=True)
            wait_for_review()
        success,reason=try_pi05(arm,product,{'image':external,'image2':wrist},advance,e.event,steps=a.steps,
            attempt=episode,seed=seed,observation_dir=out/'policy_observations' if record_video else None,action_steps=a.action_steps,
            cargo_center=config['target_position'],
            instruction=config['instruction'],reference_profile='object',server_url=a.server,release_distance=.24,
            workspace_bounds=((2.7,-3.25,.65),(4.5,-1.45,1.65)),placement_validator=geometry,
            object_observer=observed_carton if carton_sensor else None,infer_wait=gui_infer_wait if a.livestream else None)
        row={'episode':episode,'seed':seed,'wall_s':time.monotonic()-started,'success':success,'reason':reason,'first_frame':first,'end_frame_exclusive':frame,
             'geometry':geometry()}
        if condition:row['condition']=condition
        results.append(row);e.event('episode_end',**row)
        (out/'episodes.json').write_text(json.dumps(results,indent=2))
        if record_video:save_rgb(camera,out/f'episode_{episode:03d}_final.png')
    recorder.flush();e.finish('succeeded' if any(r['success'] for r in results) else 'failed',
        results=results,successes=sum(r['success'] for r in results),policy_executed=True,
        traditional_fallback_used=False,factory_production_completed=False,video_frames=frame if record_video else 0,video_fps=20,record_video=record_video)
    hold_review(f'Completed: {sum(r["success"] for r in results)}/{len(results)} successful placements')
except Exception as exc:
    import traceback
    (out/'exception.txt').write_text(traceback.format_exc())
    if 'recorder' in locals():recorder.flush()
    e.finish('failed',error=repr(exc),results=locals().get('results',[]),
        successes=sum(r['success'] for r in locals().get('results',[])),
        policy_executed=bool(locals().get('results')),factory_production_completed=False,
        video_frames=locals().get('frame',0) if record_video else 0,video_fps=20,record_video=record_video)
    if 'hold_review' in locals():hold_review('Failed: '+str(exc))
finally:
    if 'recorder' in locals():recorder.close()
    app.close()
