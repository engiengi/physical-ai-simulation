"""Real carton transport, stop-and-inspect, and quality-gated downstream transport.

Calibration captures labeled reference views at specified orientations. Evaluation requests contain only PNG
bytes; simulator identity/quality never reaches the model. Each episode begins with
one new carton at the feed point. This is not humanoid supply or VLA loading.
"""
import argparse, base64, hashlib, json, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

p=argparse.ArgumentParser()
p.add_argument('--output',required=True)
p.add_argument('--calibration',action='store_true')
p.add_argument('--guides',action='store_true',help='Use the passive alignment hardware of the connected factory')
p.add_argument('--calibration-yaws',type=float,nargs='+',default=[0.],help='Reference orientations in degrees; calibration episodes only')
p.add_argument('--calibration-y-offsets',type=float,nargs='+',default=[0.],help='Physical transverse offsets in meters; calibration episodes only')
p.add_argument('--station-input',action='store_true',help='Isolate vision: initialize cartons at inspection, without claiming feed transport')
p.add_argument('--server',default='http://127.0.0.1:18768')
p.add_argument('--inspection-authority',choices=['reasoner','consensus_baseline'],default='reasoner',help='CV is evaluation-only in the default reasoner experiment')
p.add_argument('--camera-focal-length',type=float,default=2.4,help='Explicit optical condition; larger focal length gives the reasoner a closer view')
p.add_argument('--inject-request-failure',action='store_true')
p.add_argument('--gui',action='store_true')
p.add_argument('--heldout',action='store_true',help='Prespecified new poses for the frozen revised protocol')
p.add_argument('--heldout-set',type=int,choices=[1,2,3],default=1,help='Separate physical poses for evaluation after protocol/reference revision')
p.add_argument('--case-index',type=int,help='Run one selected episode, without treating it as a new benchmark')
p.add_argument('--hold-gui',action='store_true',help='Keep final physical state visible until the window is closed')
a=p.parse_args();sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from factory.evidence import Evidence,save_rgb,FrameRecorder
from factory.tasks import FactoryTasks,ObjectState
e=Evidence(a.output,'carton_stop_and_inspect');out=Path(a.output)
from isaacsim import SimulationApp
app=SimulationApp({'headless':not a.gui,'renderer':'RaytracedLighting','anti_aliasing':0})
try:
    import numpy as np
    import omni.usd
    import omni.replicator.core as rep
    from pxr import PhysxSchema,Gf,UsdGeom
    from isaacsim.core.api import World
    from isaacsim.core.prims import SingleRigidPrim,SingleArticulation
    from isaacsim.core.utils.stage import open_stage
    from isaacsim.core.utils.types import ArticulationAction
    from isaacsim.core.utils.viewports import set_camera_view
    from isaacsim.sensors.camera import Camera
    from factory.layout_assets import Assets

    open_stage('/factory/scenes/factory_v2.usda');stage=omni.usd.get_context().get_stage()
    for name in ['G1','Go2','ShippingAMR']:
        stage.RemovePrim('/World/Robots/'+name)
    stage.RemovePrim('/World/Products')
    config=json.loads(Path('/factory/configs/factory_v2.json').read_text())
    belt_z=config['conveyor']['surface_height_m'];art=Assets(stage)
    if a.guides:
        from factory.conveyor_guides import add_guides
        add_guides(stage,belt_z)
    import carb
    carb.settings.get_settings().set_int('/persistent/physics/numThreads',4)
    world=World(stage_units_in_meters=1.,physics_dt=1/120,rendering_dt=1/30)
    world.get_physics_context().enable_fabric(True)
    recorder=FrameRecorder()
    arms=[world.scene.add(SingleArticulation('/World/Robots/'+n,name=n))
          for n in ['InspectionFranka','LoadingFranka']]
    camera=Camera('/World/CartonInspectionCamera',resolution=(1024,768))
    world.reset();camera.initialize();camera.set_focal_length(3.6)
    camera.set_horizontal_aperture(2.8);camera.set_clipping_range(.01,100.)
    # Mount below the inspection bridge: an above-bridge view sees its housing.
    eye=np.array([-1.25,-2.34,1.22]);target=np.array([-1.25,-2.,belt_z+.055])
    camera.set_focal_length(a.camera_focal_length)
    e.event('inspection_optics',focal_length=a.camera_focal_length,horizontal_aperture=2.8,
            camera_position=eye.tolist(),look_at=target.tolist(),model_input='actual RGB only',
            baseline_calibration_focal_length=2.4)
    set_camera_view(eye,target,camera_prim_path=camera.prim_path)
    if a.gui:set_camera_view(np.array([3.,-6.,3.2]),np.array([-.4,-2.,.8]))
    viewport=None
    if a.gui:
        from omni.kit.viewport.utility import get_active_viewport
        viewport=get_active_viewport();viewport.updates_enabled=True
    arm_poses=[arm.get_joint_positions().copy() for arm in arms]
    surfaces=[PhysxSchema.PhysxSurfaceVelocityAPI(stage.GetPrimAtPath(path))
              for path in config['conveyor']['contact_paths']]
    def speed(value):
        for surface in surfaces:
            assert not surface.GetSurfaceVelocityLocalSpaceAttr().Get()
            surface.GetSurfaceVelocityAttr().Set(Gf.Vec3f(value,0,0))
        e.event('conveyor_command',speed_m_s=value,control_source='traditional_PhysX_surface_velocity')
    tasks=FactoryTasks(e.event,inspection_authority=a.inspection_authority);truth=[];results=[];transport_failures=[];frame=0;step=0;follow_object=False
    e.event('inspection_authority',authority=a.inspection_authority,baseline_role='evaluation_only' if a.inspection_authority=='reasoner' else 'consensus_veto')
    def observe(obj):
        tasks.observe(ObjectState(obj.name,tuple(map(float,obj.get_world_pose()[0])),
                                  tuple(map(float,obj.get_linear_velocity())),time.monotonic()))
    def advance(obj,n):
        global step,frame
        for _ in range(n):
            for arm,q in zip(arms,arm_poses):
                arm.apply_action(ArticulationAction(joint_positions=q))
            world.step(render=False);step+=1
            if step%4==0:
                if follow_object:
                    x=float(obj.get_world_pose()[0][0]);offset=np.array([x+1.25,0.,0.])
                    set_camera_view(eye+offset,target+offset,camera_prim_path=camera.prim_path)
                if viewport:viewport.updates_enabled=True
                world.render()
            if step%12==0:
                observe(obj)
                e.event('transport_observation',object_id=obj.name,simulation_time_s=world.current_time,
                        position=obj.get_world_pose()[0].tolist(),velocity=obj.get_linear_velocity().tolist())
                recorder.save(camera,out/'frames'/f'{frame:06d}.png');frame+=1
    def move_to(obj,x,velocity,max_seconds):
        for attempt in range(3):
            speed(velocity);last_x=float(obj.get_world_pose()[0][0]);stalled=0
            for tick in range(round(max_seconds*120)):
                advance(obj,1)
                current=float(obj.get_world_pose()[0][0])
                if current>=x:break
                if tick%120==119:
                    stalled=stalled+1 if current-last_x<.002 else 0
                    last_x=current
                    if stalled>=2:break
            else:current=float(obj.get_world_pose()[0][0])
            speed(0.)
            if current>=x:
                advance(obj,60);observe(obj)
                if np.linalg.norm(obj.get_linear_velocity())>.02:
                    raise RuntimeError('Carton not stable after conveyor stop')
                return
            shot=out/'failures'/f'{obj.name}_jam_{attempt}.png';save_rgb(camera,shot)
            e.event('transport_jam',object_id=obj.name,attempt=attempt,position=obj.get_world_pose()[0].tolist(),screenshot=str(shot),video_frame=frame)
            if attempt<2:
                e.event('transport_retry',object_id=obj.name,attempt=attempt+1,recovery='physical reverse belt then forward; no object pose commands')
                speed(-.12);advance(obj,120);speed(0.);advance(obj,30)
        raise RuntimeError(f'{obj.name}: physical conveyor retry budget exhausted before {x}')

    # Prespecified calibration/evaluation layouts. No fitting on evaluation frames.
    cases=[(kind,dy,yaw,False) for kind in ['normal','worn','open'] for dy in a.calibration_y_offsets for yaw in a.calibration_yaws] if a.calibration else [
        ('open',-.018,-4.,False),('normal',.015,3.,False),('worn',.012,-3.,False),
        ('normal',-.015,-4.,False),('open',.018,4.,False),('worn',-.012,3.,False),
        ('normal',0.,0.,True)]
    if a.heldout and not a.calibration:
        cases=[('worn',.017,5.,False),('open',.022,-6.,False),('normal',-.02,6.,False),
               ('normal',.02,-6.,False),('worn',-.017,-5.,False),('open',-.022,6.,False),
               ('normal',0.,0.,True)]
        if a.heldout_set==2:
            cases=[('worn',.025,8.,False),('open',.012,-9.,False),('normal',-.026,8.,False),
                   ('normal',.026,-8.,False),('worn',-.025,-8.,False),('open',-.012,9.,False),
                   ('normal',0.,0.,True)]
        if a.heldout_set==3:
            cases=[('worn',.020,10.,False),('normal',-.018,11.,False),('open',.015,-11.,False),
                   ('worn',-.020,-10.,False),('normal',.018,-11.,False),('open',-.015,11.,False),
                   ('normal',0.,0.,True)]
    if a.case_index is not None:cases=[cases[a.case_index]]
    e.event('experiment_configuration',calibration=a.calibration,heldout=a.heldout,heldout_set=a.heldout_set,
            calibration_y_offsets=a.calibration_y_offsets,calibration_yaws=a.calibration_yaws,
            passive_guides=a.guides,station_input=a.station_input,camera_eye=eye.tolist(),camera_target=target.tolist(),
            camera_resolution=[1024,768],removed_robots=['G1','Go2','ShippingAMR'],
            learned_motion_policy_executed=False,tracking_source='simulator_pose_and_prim_identity',
            inference_mode='synchronous stopped conveyor; simulation does not advance during HTTP request')
    for i,(kind,dy,yaw,occluded) in enumerate(cases):
        object_id=('reference' if a.calibration else 'parcel')+f'_{i:03d}'
        world.stop();speed(0.)
        follow_object=False
        set_camera_view(eye,target,camera_prim_path=camera.prim_path)
        prim=art.carton(object_id,[-1.25 if a.station_input else -1.85,-2.+dy,belt_z+.004],kind)
        UsdGeom.Xformable(prim).AddRotateZOp().Set(yaw)
        obj=world.scene.add(SingleRigidPrim(str(prim.GetPath()),name=object_id))
        if occluded:
            art.box('/World/InspectionOccluder',[-1.25,-2.27,1.14],[.6,.02,.6],
                    art.material('Occluder',(.04,.04,.04)))
        world.reset()
        for arm,q in zip(arms,arm_poses):arm.set_joint_positions(q)
        for _ in range(8):world.step(render=True)
        rep.orchestrator.step(rt_subframes=4,delta_time=0.,pause_timeline=False)
        e.event('episode_spawn',object_id=object_id,position=obj.get_world_pose()[0].tolist(),
                video_frame_begin=frame,
                supply_method='explicit episode initialization; no humanoid supply')
        task='inspect_'+object_id
        tasks.transition(task,'inspection_cell','started');tasks.transition(task,'inspection_cell','running')
        if a.station_input:
            speed(0.);advance(obj,60);observe(obj)
        else:
            try:move_to(obj,-1.25,.15,8.)
            except RuntimeError as exc:
                tasks.transition(task,'inspection_cell','failed',reason=str(exc))
                transport_failures.append({'object_id':object_id,'variant':kind,'reason':str(exc),'position':obj.get_world_pose()[0].tolist(),'quality_evaluated':False})
                world.stop();world.scene.remove_object(object_id)
                if occluded:stage.RemovePrim('/World/InspectionOccluder')
                continue
        rep.orchestrator.step(rt_subframes=4,delta_time=0.,pause_timeline=False)
        image=out/'images'/(object_id+'.png');save_rgb(camera,image)
        image_bytes=image.read_bytes();image_hash=hashlib.sha256(image_bytes).hexdigest()
        e.event('inspection_capture',object_id=object_id,image=str(image),sha256=image_hash,
                camera_resolution=[1024,768],model_input='RGB only; no ground truth')
        truth.append({'object_id':object_id,'image':str(image.relative_to(out)),
                      'truth':'good' if kind=='normal' else 'defect','variant':kind,
                      'initial_yaw_degrees':yaw,'initial_y_offset_m':dy,'captured_orientation_wxyz':obj.get_world_pose()[1].tolist(),
                      'occluded':occluded,'expected_observation':'uncertain' if occluded else 'visible',
                      'split':'calibration' if a.calibration else 'evaluation','sha256':image_hash})
        (out/'ground_truth.json').write_text(json.dumps(truth,indent=2))
        if a.calibration:
            tasks.transition(task,'inspection_cell','succeeded',scope='reference_capture_only')
        else:
            inference_start=time.monotonic();response=None
            for attempt in range(2):
                try:
                    if a.inject_request_failure and i==0 and attempt==0:
                        raise ConnectionError('explicitly injected client failure before request; network not interrupted')
                    body=json.dumps({'png_base64':base64.b64encode(image_bytes).decode()}).encode()
                    request=urllib.request.Request(a.server+'/inspect',body,{'Content-Type':'application/json'})
                    def infer():
                        with urllib.request.urlopen(request,timeout=120) as r:return json.load(r)
                    sim_before=world.current_time
                    if a.gui:
                        # World.render() pumps UI with playSimulations=False. Unlike
                        # app.update(), it cannot silently advance the conveyor.
                        with ThreadPoolExecutor(max_workers=1) as pool:
                            future=pool.submit(infer)
                            while not future.done():
                                viewport.updates_enabled=True;world.render();time.sleep(1/30)
                            response=future.result()
                    else:response=infer()
                    sim_delta=world.current_time-sim_before
                    if abs(sim_delta)>1e-8:raise RuntimeError('Physics advanced while awaiting inspection')
                    e.event('inference_wait_completed',object_id=object_id,simulation_time_delta_s=sim_delta,
                            gui_updates_pumped=a.gui)
                    if response['image_sha256']!=image_hash:raise ValueError('response-image hash mismatch')
                    break
                except Exception as exc:
                    tasks.transition(task,'inspection_cell','failed',error=repr(exc),attempt=attempt)
                    if attempt==1:raise
                    tasks.transition(task,'inspection_cell','retrying')
                    tasks.transition(task,'inspection_cell','started');tasks.transition(task,'inspection_cell','running')
            observe(obj)
            e.event('inspection_model_result',object_id=object_id,image=str(image),**response)
            quality=tasks.inspect(object_id,response['model']['decision'],response['baseline']['decision'])
            tasks.transition(task,'inspection_cell','succeeded',quality=quality,
                             wall_latency_s=time.monotonic()-inference_start,image_sha256=image_hash,
                             video_frame_at_decision=frame)
            row={'object_id':object_id,'image':str(image.relative_to(out)),**response,'quality':quality,
                 'loading_policy_started':False,'loading_input_arrival_verified':False}
            # Keep the physical decision visible in the raw recording as well.
            # This advances stopped-belt physics; it does not alter the judgment.
            advance(obj,120)
            if quality=='good':
                transfer='transfer_'+object_id
                tasks.transition(transfer,'conveyor','started');tasks.transition(transfer,'conveyor','running')
                follow_object=True
                move_to(obj,2.,.30,14.)
                accepted=tasks.confirm_handoff(object_id,'loading_input',(2.,-2.,belt_z),(.07,.08,.025),max_speed=.02)
                row['loading_input_arrival_verified']=accepted
                tasks.transition(transfer,'conveyor','succeeded' if accepted else 'failed',
                                 recipient='loading_input',learned_loading_started=False)
            else:
                # Quality gating is evaluated at the inspection station as well.
                accepted=tasks.confirm_handoff(object_id,'loading_input',tuple(obj.get_world_pose()[0]),(.1,.1,.1))
                assert not accepted
                e.event('product_held_for_review',object_id=object_id,quality=quality,
                        reject_sorter_executed=False,loading_policy_started=False)
            row['final_position']=obj.get_world_pose()[0].tolist();results.append(row)
            (out/'predictions.json').write_text(json.dumps(results,indent=2))
        e.event('episode_end',object_id=object_id,simulation_time_s=world.current_time,video_frame_end=frame)
        if not (a.gui and a.hold_gui and i==len(cases)-1):
            world.stop();world.scene.remove_object(object_id)
            if occluded:stage.RemovePrim('/World/InspectionOccluder')
    (out/'ground_truth.json').write_text(json.dumps(truth,indent=2))
    scores={}
    visible=[(r,t) for r,t in zip(results,truth) if not t['occluded']]
    for name in ['model','baseline','quality']:
        confusion={t:{d:0 for d in ['good','defect','uncertain']} for t in ['good','defect']}
        for row,label in visible:
            decision=row[name] if name=='quality' else row[name]['decision']
            confusion[label['truth']][decision]+=1
        scores[name]={'confusion':confusion,'correct':sum(confusion[c][c] for c in ['good','defect']),
                      'total':len(visible)}
    recorder.flush()
    e.finish('completed' if not transport_failures else 'completed_with_transport_failures',transport_failures=transport_failures,calibration_only=a.calibration,samples=len(cases),scores=scores,
             selected_case_index=a.case_index,station_input=a.station_input,inspection_authority=a.inspection_authority,
             camera_focal_length=a.camera_focal_length,
             loading_input_arrivals=sum(r['loading_input_arrival_verified'] for r in results),
             uncertainty_case=[{'quality':r['quality'],'handoff':r['loading_input_arrival_verified']} for r,t in zip(results,truth) if t['occluded']],
             mean_model_latency_s=float(np.mean([r['model_latency_s'] for r in results])) if results else None,
             video_frames=frame,video_fps=10,model_requests_have_ground_truth=False,
             learned_motion_policy_executed=False,factory_production_completed=False,
             limitation='isolated episodes with simulator tracking; carton initialization and removal are not robot supply or sorting')
    if a.gui and a.hold_gui:
        import omni.timeline
        omni.timeline.get_timeline_interface().pause()
        viewport.camera_path=camera.prim_path;viewport.updates_enabled=True
        (out/'GUI_HOLD').write_text('Evaluation complete; timeline paused; close window to exit')
        while app.is_running():
            app.update();time.sleep(1/60)
except Exception as exc:
    e.finish('failed',error=repr(exc));raise
finally:
    if 'recorder' in locals():recorder.close()
    app.close()
