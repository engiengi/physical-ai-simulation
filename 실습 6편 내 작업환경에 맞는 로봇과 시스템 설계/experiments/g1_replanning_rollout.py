"""Paired G1 action-prefix study derived from g1_adaptation_rollout.py.

Scene, control, initialization and physical success gate match the course runner.
Only chunk execution length and recording/inference diagnostics are changed.
Independent G1 study: real policy or explicitly offline trajectory teacher.

Success uses simulator pose ONLY as evaluation truth plus real contact release.
This is not production RGB-D acceptance. No object writes occur within a trial.
"""
import argparse, base64, hashlib, io, json, sys, time, urllib.request
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument('--output', required=True)
p.add_argument('--recipe', required=True)
p.add_argument('--mode', choices=['policy'], required=True)
p.add_argument('--variant', choices=['normal', 'open_cut_top'], required=True)
p.add_argument('--policy-url', default='http://127.0.0.1:18769')
p.add_argument('--max-actions', type=int, default=2500)
p.add_argument('--production-inspection-environment', action='store_true',
               help='Collect/evaluate with the current active inspection arm and passive reject chute in the camera background')
p.add_argument('--execution-horizon', type=int, choices=[10,50], required=True)
a = p.parse_args()
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from factory.evidence import Evidence
from factory.g1_replanning_study import VideoRecorder, action_prefix
out = Path(a.output)
if out.exists(): raise RuntimeError('Choose a new output directory')
recipe = json.loads(Path(a.recipe).read_text())
e = Evidence(out, 'offline teacher collection' if a.mode != 'policy' else 'independent learned GR00T evaluation')
(out/'recipe.json').write_text(json.dumps(recipe, indent=2))
if a.mode=='policy':
    with urllib.request.urlopen(a.policy_url,timeout=10) as response:identity=json.load(response)
    if identity.get('seed_control')!='torch_numpy_python_per_trial':raise RuntimeError('Audited seeded policy server required')
    (out/'model_identity.json').write_text(json.dumps(identity,indent=2))
from isaacsim import SimulationApp
app = SimulationApp({'headless': True, 'renderer': 'RaytracedLighting', 'anti_aliasing': 0})
recorder = None
try:
    import numpy as np, omni.usd, yaml
    from PIL import Image
    from scipy.spatial.transform import Rotation
    from isaacsim.core.api import World
    from isaacsim.core.prims import SingleArticulation, SingleRigidPrim
    from isaacsim.core.utils.stage import open_stage
    from isaacsim.core.utils.types import ArticulationAction
    from isaacsim.core.utils.viewports import set_camera_view
    from isaacsim.sensors.camera import Camera
    from factory.industrial_cell import build_cell, enlarge_loading_tote, extend_loading_jaws
    from factory.full_supply import build_supply, align_loading_to_line, clear_loading_dock, INSTRUCTION
    if a.production_inspection_environment:
        from factory.production_fixtures import install
    else:
        from factory.g1_course_fixtures import install
    from factory.reject_station import torn_carton, build_reject_station
    from factory.g1_homie import Homie
    from factory.supply_contacts import SupplyContacts
    from pxr import UsdShade,UsdPhysics,PhysxSchema
    open_stage('/factory/scenes/factory_v2.usda')
    stage = omni.usd.get_context().get_stage()
    config = build_cell(stage, (.2,.2,.2))
    enlarge_loading_tote(stage, config); extend_loading_jaws(stage)
    align_loading_to_line(stage, config); clear_loading_dock(stage, config)
    supply = build_supply(stage, config, [.2,.2,.2]); config['supply'] = supply
    install(stage, config)
    if a.variant == 'open_cut_top':
        stage.RemovePrim('/World/Products/industrial_carton_000')
        torn_carton(stage, 'industrial_carton_000', [.2,.2,.2], supply['source_quaternion'], style=a.variant)
    if a.production_inspection_environment:
        from factory.arm_reject import build_arm_reject_station
        from factory.active_inspection import install_station
        config['reject_station']=build_arm_reject_station(stage, config['source_position'][2]-.004)
        config['active_inspection_station']=install_station(stage)
        config['production_inspection_environment']=True
    else:
        build_reject_station(stage, config['source_position'][2]-.004)
    # Match industrial_loading_cell.py's existing production contact contract.
    # The first independent pilot omitted these authored carton settings.
    material=UsdShade.Material.Define(stage,'/World/Looks/IndustrialGraspFriction')
    mat=UsdPhysics.MaterialAPI.Apply(material.GetPrim())
    mat.CreateStaticFrictionAttr(1.2);mat.CreateDynamicFrictionAttr(1.)
    colliders=[]
    for prim in stage.Traverse():
        if any(s in str(prim.GetPath()) for s in ['/industrial_carton_','/panda_leftfinger/','/panda_rightfinger/','/IndustrialTopModule/']) and prim.HasAPI(UsdPhysics.CollisionAPI):
            UsdShade.MaterialBindingAPI.Apply(prim).Bind(material,UsdShade.Tokens.weakerThanDescendants,'physics')
            shape=PhysxSchema.PhysxCollisionAPI.Apply(prim);shape.CreateContactOffsetAttr(.001);shape.CreateRestOffsetAttr(0.)
            colliders.append(str(prim.GetPath()))
    config['contact_contract']={'source':'existing industrial_loading_cell.py production configuration',
        'static_friction':1.2,'dynamic_friction':1.,'contact_offset_m':.001,'rest_offset_m':0.,'colliders':colliders}
    (out/'condition.json').write_text(json.dumps(config, indent=2))
    contacts = SupplyContacts(stage, ['/World/Products/industrial_carton_000'], e.event)
    world = World(stage_units_in_meters=1., physics_dt=.005, rendering_dt=.05)
    robot = world.scene.add(SingleArticulation('/World/FactoryG1', name='g1', position=np.array(supply['robot_position']), orientation=np.array(supply['robot_quaternion'])))
    product = world.scene.add(SingleRigidPrim('/World/Products/industrial_carton_000', name='carton'))
    amr = world.scene.add(SingleArticulation('/World/Robots/ShippingAMR/Model', name='amr'))
    inspection_arm = world.scene.add(SingleArticulation('/World/Robots/InspectionFranka',name='inspection_arm')) if a.production_inspection_environment else None
    head = Camera('/World/FactoryG1/head_link/PolicyCamera', resolution=(640,480))
    camera = Camera('/World/G1StudyRecord', resolution=(1280,720))
    world.reset()
    if inspection_arm:
        inspection_q=np.array([0.,-.785,0.,-2.356,0.,1.571,.785,.015,.015])
        inspection_arm.set_joint_positions(inspection_q)
    head.initialize(); head.set_focal_length(1.5); head.set_horizontal_aperture(2.0955); head.set_clipping_range(.1,5.)
    head.set_local_pose(np.array([.04485,0,.35325]), np.array([.32651,-.62721,.62721,-.32651]), camera_axes='ros')
    camera.initialize(); camera.set_focal_length(2.4); camera.set_horizontal_aperture(2.8)
    set_camera_view(np.array([-6.8,-4.8,3.]), np.array([-4.6,-1.6,1.]), camera_prim_path=camera.prim_path)
    for _ in range(20):world.render()
    if np.asarray(camera.get_rgba()).ndim!=3 or np.asarray(head.get_rgba()).ndim!=3:
        raise RuntimeError('Render products unavailable before trials')
    wheels=[i for i,n in enumerate(amr.dof_names) if 'wheel' in n]
    order=yaml.safe_load(Path('/factory/configs/g1_sim_joint_order.yaml').read_text())['joints']
    if list(robot.dof_names)!=sorted(order,key=order.get):raise RuntimeError('Joint order mismatch')
    recorder=VideoRecorder(out,e.event); tick=0; frame=0; results=[]
    nominal_corners=np.array([[x,y,z] for x in [-.1,.1] for y in [-.1,.1] for z in [-.1,.1]])
    source_rotation=Rotation.from_quat(np.array(supply['source_quaternion'])[[1,2,3,0]])
    def advance():
        global tick,frame
        if (out/'STOP').exists():raise RuntimeError('Operator stopped study')
        for _ in range(4):
            if not controller.update():raise RuntimeError('G1 fell')
            if inspection_arm:inspection_arm.apply_action(ArticulationAction(joint_positions=inspection_q))
            amr.apply_action(ArticulationAction(joint_velocities=np.zeros(len(wheels)),joint_indices=wheels))
            world.step(render=False);tick+=1
            if tick%10==0:
                world.render();recorder.save(camera,out/'frames'/f'{frame:06d}.png');frame+=1
    def source_trial(row):
        source=Path(row['source_run'])
        if 'study_trial' in row:
            result=json.loads((source/f"trial_{row['study_trial']:03d}"/'result.json').read_text())
            condition=json.loads((source/'condition.json').read_text())['supply']
            initial={'robot_initial_position':condition['robot_position'], 'robot_initial_quaternion':condition['robot_quaternion']}
            initial['robot_initial_position']=np.asarray(initial['robot_initial_position']).copy()
            initial['robot_initial_position'][:2]+=result['recipe'].get('robot_xy_offset_m',[0,0])
            q=np.asarray(initial['robot_initial_quaternion'])
            initial['robot_initial_quaternion']=(Rotation.from_euler('z',result['recipe'].get('robot_yaw_offset_rad',0))*Rotation.from_quat(q[[1,2,3,0]])).as_quat()[[3,0,1,2]]
            data=np.load(source/f"trial_{row['study_trial']:03d}"/'trajectory.npz')
            return data['actions'][:row.get('prefix_actions',len(data['actions']))],initial
        result=next(r for r in json.loads((source/'supply_trials.json').read_text()) if r.get('job_id')==row.get('job_id') and r['attempt']==row['attempt'])
        if not result['success']:raise RuntimeError('Unsuccessful source teacher')
        current_job=None; selected=False; actions=[]; init=None
        for line in (source/'events.jsonl').open():
            event=json.loads(line)
            if event['event']=='production_job_started':current_job=event.get('job_id')
            if event['event']=='supply_trial_initialized':
                selected=(current_job==row.get('job_id') and event['attempt']==row['attempt'])
                if selected:init=event
            if selected and event['event']=='groot_action':actions.append(event['action'])
            if selected and event['event']=='supply_trial_end':break
        if not actions or init is None:raise RuntimeError('No auditable learned source sequence')
        return np.asarray(actions),init
    for trial,row in enumerate(recipe['trials']):
        if (out/'STOP').exists():
            e.event('collection_stopped_between_trials',completed_trials=len(results));break
        folder=out/f'trial_{trial:03d}';folder.mkdir()
        teacher,initial=source_trial(row) if a.mode!='policy' else (None,None)
        if teacher is not None and 'prefix_actions' in row:teacher=teacher[:row['prefix_actions']]
        position=np.array(supply['robot_position']);orientation=np.array(supply['robot_quaternion'])
        if initial:
            position=np.array(initial['robot_initial_position']);orientation=np.array(initial['robot_initial_quaternion'])
        position[:2]+=np.asarray(row.get('robot_xy_offset_m',[0,0]))
        orientation=(Rotation.from_euler('z',row.get('robot_yaw_offset_rad',0))*Rotation.from_quat(orientation[[1,2,3,0]])).as_quat()[[3,0,1,2]]
        robot.set_world_pose(position,orientation);robot.set_linear_velocity(np.zeros(3));robot.set_angular_velocity(np.zeros(3))
        carton_position=np.array(supply['source_center'])+np.asarray(row.get('carton_offset_m',[0,0,0]))
        carton_q=(Rotation.from_euler('z',row.get('carton_yaw_offset_rad',0))*source_rotation).as_quat()[[3,0,1,2]]
        product.set_world_pose(carton_position,carton_q)
        product.set_linear_velocity(np.zeros(3));product.set_angular_velocity(np.zeros(3))
        contacts.reset_trial(str(product.prim_path));controller=Homie(robot,e.event)
        e.event('study_trial_start',trial=trial,mode=a.mode,variant=a.variant,recipe=row,initial_position=position.tolist(),initial_quaternion=orientation.tolist())
        if a.mode=='policy':
            request=urllib.request.Request(a.policy_url+'/reset',json.dumps({'seed':row['seed']}).encode(),{'Content-Type':'application/json'})
            with urllib.request.urlopen(request,timeout=30) as response:reset=json.load(response)
            if reset.get('seed')!=row['seed']:raise RuntimeError('Policy server needs audited seed reset')
        trial_started=time.monotonic();policy_calls=0;policy_wall_s=0.;policy_compute_s=0.;error=None
        first=frame;chunk=[];states=[];actions=[];anchors=[];stable=0;success=False;reason='action budget exhausted';correction=None;correction_start=None
        try:
            for _ in range(50):advance()
            for _ in range(4):world.render()
            # The recorded successful source stops at its own stability gate.
            # Keep its last joint/whole-body target for one extra second during
            # offline collection so a later physical release can be measured.
            # This is labelled teacher settling, never learned inference.
            budget=len(teacher)+(int(row.get('lower_seconds',5)*50)+300 if a.mode=='corrective-teacher' else 50) if teacher is not None else a.max_actions
            for step in range(budget):
                state=np.asarray(robot.get_joint_positions()).copy()
                if a.mode=='corrective-teacher' and step>=len(teacher):
                    if correction is None:
                        correction_delta=product.get_world_pose()[0]-np.asarray(supply['receiver'])
                        if not (-.32<correction_delta[0]<.22 and abs(correction_delta[1])<.35):
                            raise RuntimeError('Offline correction prefix did not carry carton above receiver')
                        from factory.g1_offline_release_teacher import ReleaseTeacher
                        correction=ReleaseTeacher(stage,robot,product,controller,teacher[-1],supply['receiver'],source_rotation,a.variant,e.event,row)
                        correction_start=step
                    action=correction.action_at(step-correction_start)
                elif teacher is not None:action=teacher[min(step,len(teacher)-1)]
                else:
                    if not chunk:
                        # Flush rendering without advancing physics. Both horizons
                        # must receive a camera frame from the current robot state.
                        for _ in range(4):world.render()
                        buffer=io.BytesIO();Image.fromarray(np.asarray(head.get_rgba())[...,:3].astype(np.uint8)).save(buffer,format='PNG',compress_level=1)
                        request=urllib.request.Request(a.policy_url,json.dumps({'image':base64.b64encode(buffer.getvalue()).decode(),'joint_positions':state.tolist(),'instruction':INSTRUCTION}).encode(),{'Content-Type':'application/json'})
                        name=f'rgb_{step:05d}.png'
                        (folder/name).write_bytes(buffer.getvalue())
                        captured={'step':step,'image':name,'image_sha256':hashlib.sha256(buffer.getvalue()).hexdigest(),
                                  'image_capture_time_s':float(head.get_current_frame()['rendering_time']),
                                  'simulation_time_s':float(world.current_time),'video_frame':frame-1}
                        captured['image_age_s']=captured['simulation_time_s']-captured['image_capture_time_s']
                        if not -.001<=captured['image_age_s']<=.025:
                            raise RuntimeError('Policy camera was not synchronized to the current state')
                        started=time.monotonic()
                        with urllib.request.urlopen(request,timeout=180) as response:answer=json.load(response)
                        request_wall_s=time.monotonic()-started
                        chunk=action_prefix(answer['actions'],a.execution_horizon)
                        policy_calls+=1;policy_wall_s+=request_wall_s;policy_compute_s+=answer['latency_s']
                        anchors.append(dict(captured,predicted_actions=len(answer['actions']),
                                            execution_horizon=a.execution_horizon,request_wall_s=request_wall_s,
                                            compute_latency_s=answer['latency_s']))
                        e.event('groot_chunk',trial=trial,step=step,request_wall_s=request_wall_s,
                                execution_horizon=a.execution_horizon,observation=captured,**answer)
                    action=np.asarray(chunk.pop(0))
                if action.shape!=(50,) or not np.isfinite(action).all():raise ValueError('Invalid action')
                states.append(state);actions.append(action.copy())
                controller.target[15:]=action[:43][controller.indices][15:]
                controller.command=action[43:46];controller.height=float(action[46]);controller.rpy=action[47:50]
                advance()
                pos,quat=product.get_world_pose();speed=float(np.linalg.norm(product.get_linear_velocity()))
                contact=contacts.measure(str(product.prim_path));delta=pos-np.array(supply['receiver'])
                rotation=Rotation.from_quat(quat[[1,2,3,0]])
                if a.variant=='open_cut_top':rotation=rotation*source_rotation.inv()
                bottom=float((rotation.apply(nominal_corners)+pos)[:,2].min())
                near=-.32<delta[0]<.22 and abs(delta[1])<.35 and abs(bottom-supply['receiver'][2])<.02
                supported='/World/SharedInfeed/Floor' in contact['active_environment_colliders']
                passed=near and supported and contact['released_after_observed_contact'] and speed<.05
                stable=stable+1 if passed else 0
                upright=float((Rotation.from_quat(quat[[1,2,3,0]])*source_rotation.inv()).apply([0,0,1])[2])
                if step%5==0:e.event('study_physical_gate',trial=trial,step=step,position=pos.tolist(),quaternion_wxyz=quat.tolist(),upright_cosine=upright,speed=speed,contact=contact,near=bool(near),stable_steps=stable,nominal_oriented_bottom_z_m=bottom,gate_version='oriented_bottom_contact_v2',authority='independent evaluation truth; not production sensor handoff')
                if stable>=25:success=True;reason='physical release, receiver floor support and 0.5 s stable';break
                if pos[2]<supply['platform_height_m']+.15:reason='carton below work height';break
                root=robot.get_world_pose()[0]
                if not (-6.6<root[0]<-2.5 and -3.1<root[1]<-.25):reason='workspace guard';break
        except Exception as exc:
            reason=repr(exc)
            if str(exc)!='G1 fell':error=exc
        np.savez_compressed(folder/'trajectory.npz',states=np.asarray(states),actions=np.asarray(actions))
        (folder/'anchors.json').write_text(json.dumps(anchors,indent=2))
        result={'trial':trial,'success':bool(success),'reason':reason,'mode':a.mode,'variant':a.variant,'recipe':row,'actions':len(actions),'source_actions':len(teacher) if teacher is not None else None,'terminal_teacher_hold_actions':max(0,len(actions)-len(teacher)) if teacher is not None else 0,'first_frame':first,'end_frame_exclusive':frame,'final_position':product.get_world_pose()[0].tolist()}
        result.update(execution_horizon=a.execution_horizon,control_hz=50,policy_calls=policy_calls,
                      policy_wall_s=policy_wall_s,policy_compute_s=policy_compute_s,
                      trial_wall_s=time.monotonic()-trial_started,simulation_action_time_s=len(actions)/50,
                      infrastructure_error=repr(error) if error else None)
        final_q=product.get_world_pose()[1]
        result.update(correction_start=correction_start,correction_actions=len(actions)-correction_start if correction_start is not None else 0,
                      autonomous_policy_success=bool(success and a.mode=='policy'))
        if a.mode=='corrective-teacher':result['terminal_teacher_hold_actions']=0
        result.update(final_quaternion_wxyz=final_q.tolist(),final_upright_cosine=float((Rotation.from_quat(final_q[[1,2,3,0]])*source_rotation.inv()).apply([0,0,1])[2]),upright_required_for_this_supply_gate=False)
        results.append(result);(folder/'result.json').write_text(json.dumps(result,indent=2))
        (out/'trials.json').write_text(json.dumps(results,indent=2));e.event('study_trial_end',**result)
        print('TRIAL',json.dumps(result),flush=True)
        if error:raise RuntimeError('Infrastructure error; do not count as policy failure') from error
    recorded_frames=recorder.count;recording_write_s=recorder.wait_seconds
    recorder.close();recorder=None
    e.finish('stopped' if (out/'STOP').exists() else 'completed',successes=sum(r['success'] for r in results),trials=results,video_fps=20,
             recorded_frames=recorded_frames,recording_write_s=recording_write_s,execution_horizon=a.execution_horizon,
             camera_sync_render_passes=4,max_allowed_image_age_s=.025,
             actual_policy_execution=a.mode=='policy',offline_teacher_only=a.mode!='policy',
             production_sensor_handoff_validated=False,object_pose_commands_during_trial=False)
except Exception as exc:
    e.finish('failed',error=repr(exc));raise
finally:
    if recorder:recorder.close()
    app.close()
