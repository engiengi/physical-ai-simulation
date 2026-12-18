"""Actual GR00T then offline correction: late failure or explicit early carry mode.

Success uses simulator pose ONLY as evaluation truth plus real contact release.
This is not production RGB-D acceptance. No object writes occur within a trial.
"""
import argparse, base64, hashlib, io, json, sys, time, urllib.request
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument('--output', required=True)
p.add_argument('--recipe', required=True)
p.add_argument('--mode', choices=['policy-correction'], required=True)
p.add_argument('--variant', choices=['normal', 'open_cut_top'], required=True)
p.add_argument('--policy-url', default='http://127.0.0.1:18769')
p.add_argument('--max-actions', type=int, default=2500)
early=p.add_mutually_exclusive_group()
early.add_argument('--early-carry-action',type=int,help='OFFLINE collection only: interrupt actual policy at this step, before its autonomous outcome is known')
early.add_argument('--early-release-action',type=int,help='OFFLINE collection only: interrupt at this step if bilateral upright receiver approach is verified; never a deployed fallback')
early.add_argument('--release-window',type=int,nargs=2,metavar=('START','END'),help='OFFLINE collection only: first 10 consecutive admitted states inside a bounded action window')
early.add_argument('--carry-window',type=int,nargs=2,metavar=('START','END'),help='OFFLINE collection only: first five verified lifted grasp states; contact-aware carry teacher')
p.add_argument('--carry-correction-budget',type=int,default=1200)
p.add_argument('--support-release',action='store_true',help='Offline release correction: lower onto measured floor support before opening hands')
p.add_argument('--verify-static-contacts',action='store_true',help='Offline sensor audit: discard only spatially impossible cached static contacts; retain raw reports')
p.add_argument('--production-inspection-environment',action='store_true',
               help='Use the same active-inspection background as the student evaluation')
a = p.parse_args()
if a.support_release and not (a.release_window or a.early_release_action is not None):
    raise ValueError('Support release requires an explicit offline release intervention')
early_action=(a.carry_window[0] if a.carry_window else a.release_window[0] if a.release_window else
              a.early_carry_action if a.early_carry_action is not None else a.early_release_action)
if early_action is not None and not 50<=early_action<a.max_actions:
    raise ValueError('Early intervention must be inside the original policy budget')
if (a.release_window or a.carry_window) and (a.release_window or a.carry_window)[1]>=a.max_actions:
    raise ValueError('Collection window must end before the original action budget')
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from factory.evidence import Evidence, FrameRecorder
from factory.camera_capture import capture_current_rgb
from factory.demo_quality import release_intervention_admitted,carry_intervention_admitted,carry_transport_workspace,ReleaseInterventionWindow
if a.release_window:ReleaseInterventionWindow(*a.release_window)
if a.carry_window:ReleaseInterventionWindow(*a.carry_window,stable_steps=5)
out = Path(a.output)
if out.exists(): raise RuntimeError('Choose a new output directory')
recipe = json.loads(Path(a.recipe).read_text())
e = Evidence(out, 'actual learned policy followed by offline early intervention; autonomous outcome unobserved'
             if early_action is not None else 'actual learned-policy failure followed by offline correction data collection')
(out/'recipe.json').write_text(json.dumps(recipe, indent=2))
if a.mode=='policy-correction':
    with urllib.request.urlopen(a.policy_url,timeout=10) as response:identity=json.load(response)
    if identity.get('seed_control')!='torch_numpy_python_per_trial':raise RuntimeError('Audited seeded policy server required')
    (out/'model_identity.json').write_text(json.dumps(identity,indent=2))
from isaacsim import SimulationApp
app = SimulationApp({'headless': True, 'renderer': 'RaytracedLighting', 'anti_aliasing': 0})
import shutil
helper=Path('/factory/experiments/g1_constrained_release_teacher.py')
shutil.copy2(helper,out/'source_snapshot/experiments'/helper.name)
source_manifest=json.loads((out/'source_manifest.json').read_text());source_manifest['sha256']['experiments/'+helper.name]=hashlib.sha256(helper.read_bytes()).hexdigest()
(out/'source_manifest.json').write_text(json.dumps(source_manifest,indent=2))
if a.early_carry_action is not None:
    helper=Path('/factory/experiments/g1_carry_correction_teacher.py')
    shutil.copy2(helper,out/'source_snapshot/experiments'/helper.name)
    source_manifest['sha256']['experiments/'+helper.name]=hashlib.sha256(helper.read_bytes()).hexdigest()
    (out/'source_manifest.json').write_text(json.dumps(source_manifest,indent=2))
if a.carry_window:
    for name in ['g1_contact_carry_teacher.py','g1_carry_correction_teacher.py','g1_support_release_teacher.py',
                 'g1_carry_navigation.py']:
        helper=Path('/factory/experiments')/name
        shutil.copy2(helper,out/'source_snapshot/experiments'/name)
        source_manifest['sha256']['experiments/'+name]=hashlib.sha256(helper.read_bytes()).hexdigest()
    (out/'source_manifest.json').write_text(json.dumps(source_manifest,indent=2))
if a.support_release:
    helper=Path('/factory/experiments/g1_support_release_teacher.py')
    shutil.copy2(helper,out/'source_snapshot/experiments'/helper.name)
    source_manifest['sha256']['experiments/'+helper.name]=hashlib.sha256(helper.read_bytes()).hexdigest()
    (out/'source_manifest.json').write_text(json.dumps(source_manifest,indent=2))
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
    from factory.production_fixtures import install
    from factory.reject_station import torn_carton, build_reject_station
    from factory.g1_homie import Homie
    from factory.supply_contacts import SupplyContacts
    if a.verify_static_contacts:
        from factory.supply_contacts import GeometryCheckedSupplyContacts as SupplyContacts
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
        config['reject_station']=build_arm_reject_station(stage,config['source_position'][2]-.004)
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
    config['observation_timing']={'camera_latency':'zero',
        'physics_paused_during_capture':True,'flush_passes':4,'max_image_age_s':.025}
    config['static_contact_verification']={'enabled':a.verify_static_contacts,'margin_m':.03,
        'raw_reports_preserved':True,'hand_contact_unchanged':True,'new_contacts_invented':False}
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
    if a.verify_static_contacts:contacts.bind(product)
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
    recorder=FrameRecorder(); tick=0; frame=0; results=[]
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
    for trial,row in enumerate(recipe['trials']):
        if (out/'STOP').exists():
            e.event('collection_stopped_between_trials',completed_trials=len(results));break
        folder=out/f'trial_{trial:03d}';folder.mkdir()
        teacher,initial=None,None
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
        if a.mode=='policy-correction':
            request=urllib.request.Request(a.policy_url+'/reset',json.dumps({'seed':row['seed']}).encode(),{'Content-Type':'application/json'})
            with urllib.request.urlopen(request,timeout=30) as response:reset=json.load(response)
            if reset.get('seed')!=row['seed']:raise RuntimeError('Policy server needs audited seed reset')
        first=frame;chunk=[];states=[];actions=[];anchors=[];stable=0;success=False;reason='action budget exhausted';correction=None;correction_start=None;handoff=None
        window=(ReleaseInterventionWindow(*a.carry_window,stable_steps=5) if a.carry_window else
                ReleaseInterventionWindow(*a.release_window) if a.release_window else None)
        def carry_workspace():
            root_q=robot.get_world_pose()[1]
            yaw=float(Rotation.from_quat(root_q[[1,2,3,0]]).as_euler('xyz')[2])
            return carry_transport_workspace(product.get_world_pose()[0],carton_position,position,
                                             yaw,supply['receiver'])
        intervention_step=window.end if window else early_action if early_action is not None else a.max_actions
        try:
            for _ in range(50):advance()
            for _ in range(4):world.render()
            # Default: observed budget failure. Explicit early mode: interrupt
            # for collection and label the autonomous outcome as unobserved.
            budget=intervention_step+(a.carry_correction_budget if a.early_carry_action is not None or a.carry_window else 1100 if a.support_release else int(row.get('lower_seconds',5)*50)+300)
            for step in range(budget):
                state=np.asarray(robot.get_joint_positions()).copy()
                if step%5==0:
                    rgb,capture=capture_current_rgb(world,head)
                    name=f'rgb_{step:05d}.png';Image.fromarray(rgb).save(folder/name,compress_level=1)
                    anchors.append({'step':step,'image':name,**capture})
                if window and correction is None:
                    pos_now,q_now=product.get_world_pose()
                    upright_now=float((Rotation.from_quat(q_now[[1,2,3,0]])*source_rotation.inv()).apply([0,0,1])[2])
                    admitted=release_intervention_admitted(pos_now-np.asarray(supply['receiver']),upright_now,contacts.measure(str(product.prim_path)))
                    if a.carry_window:
                        admitted=carry_intervention_admitted(upright_now,float(np.linalg.norm(product.get_linear_velocity())),contacts.measure(str(product.prim_path)))
                        if row.get('carry_require_clear_workspace',False):
                            workspace=carry_workspace()
                            admitted=admitted and workspace['admitted']
                            if step%25==0:e.event('offline_carry_workspace_gate',trial=trial,step=step,**workspace)
                    if window.update(step,admitted):
                        intervention_step=step
                        e.event('offline_carry_window_ready' if a.carry_window else 'offline_release_window_ready',trial=trial,step=step,window=a.carry_window or a.release_window,consecutive_states=window.count)
                    elif step>=window.end:
                        e.event('offline_carry_window_exhausted' if a.carry_window else 'offline_release_window_exhausted',trial=trial,step=step,window=a.carry_window or a.release_window)
                        raise RuntimeError('No stable admitted release state inside collection window; no teacher applied')
                if step>=intervention_step:
                    if correction is None:
                        pos_before,q_before=product.get_world_pose();joints_before=state.copy()
                        handoff={'method':'actual GR00T ran to the unchanged action budget, then teacher handover in the same live simulation',
                            'source_model':identity,'source_trial':trial,'source_step':step,'source_recipe':row,
                            'parent_failure':row.get('parent_failure'),'original_policy_budget':a.max_actions,
                            'failed_reason':'learned policy exhausted its action budget without supply success',
                            'recorded_frame_at_handoff':frame,'video_fps':20,'training_label_start_step':step,
                            'prefix_is_not_success_label':True,'state_reset_between_policy_and_teacher':False,
                            'actual_carton_position':pos_before.tolist(),'actual_carton_quaternion_wxyz':q_before.tolist(),
                            'joint_state':state.tolist(),'offline_teacher_uses_simulator_truth':True}
                        delta=pos_before-np.asarray(supply['receiver'])
                        if a.carry_window:
                            active=contacts.measure(str(product.prim_path))
                            upright_before=float((Rotation.from_quat(q_before[[1,2,3,0]])*source_rotation.inv()).apply([0,0,1])[2])
                            if not carry_intervention_admitted(upright_before,float(np.linalg.norm(product.get_linear_velocity())),active):
                                raise RuntimeError('Carry window changed before teacher handover')
                            if row.get('carry_require_clear_workspace',False):
                                workspace=carry_workspace()
                                if not workspace['admitted']:raise RuntimeError('Carry workspace changed before teacher handover')
                                handoff['transport_workspace']=workspace
                            handoff.update(method='actual policy interrupted after five consecutive lifted grasp states; no state reset',
                                intervention_type='pre_failure_contact_carry',policy_failure_observed_before_intervention=False,
                                failed_reason=None,intervention_step=step,intervention_window=a.carry_window,
                                admission_contact=active,admission_upright=upright_before)
                            from experiments.g1_contact_carry_teacher import ContactCarryTeacher as Teacher
                        elif a.early_carry_action is not None:
                            handoff.update(method='actual GR00T interrupted at predeclared early carry step; same live state; autonomous outcome not observed',
                                intervention_type='pre_failure_carry',policy_failure_observed_before_intervention=False,
                                failed_reason=None,intervention_step=intervention_step)
                            active=contacts.measure(str(product.prim_path))
                            palms=active['active_robot_colliders']
                            held=all(any('/'+side+'_hand_' in name for name in palms) for side in ['left','right'])
                            upright_before=float((Rotation.from_quat(q_before[[1,2,3,0]])*source_rotation.inv()).apply([0,0,1])[2])
                            if not held or active['active_environment_colliders'] or upright_before<.7:
                                handoff['teacher_admission']='rejected: need bilateral hand contact, no environmental support, upright cosine >= .7'
                                (folder/'correction_handoff.json').write_text(json.dumps(handoff,indent=2))
                                e.event('early_carry_handoff_rejected',trial=trial,contact=active,upright=upright_before,**handoff)
                                raise RuntimeError('Early carry teacher requires an already lifted bilateral grasp')
                            from experiments.g1_carry_correction_teacher import CarryTeacher as Teacher
                        elif a.early_release_action is not None or window:
                            active=contacts.measure(str(product.prim_path))
                            upright_before=float((Rotation.from_quat(q_before[[1,2,3,0]])*source_rotation.inv()).apply([0,0,1])[2])
                            handoff.update(method='actual GR00T interrupted at predeclared receiver-release step; autonomous outcome not observed',
                                intervention_type='pre_failure_release',policy_failure_observed_before_intervention=False,
                                failed_reason=None,intervention_step=intervention_step,
                                admission_contact=active,admission_upright=upright_before,receiver_delta=delta.tolist())
                            if window:handoff.update(method='actual GR00T interrupted after 10 consecutive admitted receiver states in a predeclared window',
                                                    intervention_window=a.release_window,consecutive_admitted_states=window.count)
                            if not release_intervention_admitted(delta,upright_before,active):
                                handoff['teacher_admission']='rejected: require upright bilateral grasp, no environmental support, and receiver workspace'
                                (folder/'correction_handoff.json').write_text(json.dumps(handoff,indent=2))
                                e.event('early_release_handoff_rejected',trial=trial,**handoff)
                                raise RuntimeError('Early release teacher admission failed; no correction applied')
                            if a.support_release:
                                from experiments.g1_support_release_teacher import SupportReleaseTeacher as Teacher
                                handoff['release_controller']='actual support-gated lowering and separation'
                            else:
                                from experiments import g1_constrained_release_teacher
                                Teacher=g1_constrained_release_teacher.ReleaseTeacher
                        elif not (-.32<delta[0]<.22 and abs(delta[1])<.35):
                            handoff['teacher_admission']='rejected: carton not above receiver; transport failure remains unresolved'
                            (folder/'correction_handoff.json').write_text(json.dumps(handoff,indent=2));e.event('online_failure_handoff_rejected',trial=trial,**handoff)
                            raise RuntimeError('Actual policy transport failure; release-only teacher not applicable')
                        else:
                            from experiments.g1_constrained_release_teacher import ReleaseTeacher as Teacher
                        correction=Teacher(stage,robot,product,controller,actions[-1],supply['receiver'],source_rotation,a.variant,e.event,row,
                                           **({'contacts':contacts} if a.carry_window or a.support_release else {}))
                        pos_after,q_after=product.get_world_pose()
                        continuity=bool(np.array_equal(pos_before,pos_after) and np.array_equal(q_before,q_after) and np.array_equal(joints_before,robot.get_joint_positions()))
                        handoff.update(state_continuity_verified=continuity,teacher_admission='same live state; no writes or simulation steps during handover')
                        (folder/'correction_handoff.json').write_text(json.dumps(handoff,indent=2));e.event('online_failure_correction_handoff',trial=trial,**handoff)
                        if not continuity:raise RuntimeError('State changed while constructing offline teacher')
                        correction_start=step;reason='offline correction budget exhausted'
                    action=correction.action_at(step-correction_start)
                elif teacher is not None:action=teacher[min(step,len(teacher)-1)]
                else:
                    if not chunk:
                        policy_rgb,policy_capture=capture_current_rgb(world,head)
                        e.event('policy_camera_alignment',trial=trial,step=step,**policy_capture)
                        buffer=io.BytesIO();Image.fromarray(policy_rgb).save(buffer,format='PNG',compress_level=1)
                        request=urllib.request.Request(a.policy_url,json.dumps({'image':base64.b64encode(buffer.getvalue()).decode(),'joint_positions':state.tolist(),'instruction':INSTRUCTION}).encode(),{'Content-Type':'application/json'})
                        with urllib.request.urlopen(request,timeout=180) as response:answer=json.load(response)
                        chunk=answer['actions'];e.event('groot_chunk',trial=trial,step=step,**answer)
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
        except Exception as exc:reason=repr(exc)
        np.savez_compressed(folder/'trajectory.npz',states=np.asarray(states),actions=np.asarray(actions))
        (folder/'anchors.json').write_text(json.dumps(anchors,indent=2))
        result={'trial':trial,'success':bool(success),'reason':reason,'mode':a.mode,'variant':a.variant,'recipe':row,'actions':len(actions),'source_actions':len(teacher) if teacher is not None else None,'terminal_teacher_hold_actions':max(0,len(actions)-len(teacher)) if teacher is not None else 0,'first_frame':first,'end_frame_exclusive':frame,'final_position':product.get_world_pose()[0].tolist()}
        final_q=product.get_world_pose()[1]
        result.update(correction_start=correction_start,correction_actions=len(actions)-correction_start if correction_start is not None else 0,
                      autonomous_policy_success=bool(success and correction_start is None))
        if a.mode=='corrective-teacher':result['terminal_teacher_hold_actions']=0
        result.update(original_action_bounds_enforced=True,failure_correction=correction_start is not None,
                      policy_attempt_success=bool(success and correction_start is None),policy_attempt_actions=min(len(actions),a.max_actions),
                      training_start_step=correction_start if correction_start is not None else 0,
                      correction_handoff=handoff,collection_control='actual policy then offline correction only after observed failure')
        result.update(final_quaternion_wxyz=final_q.tolist(),final_upright_cosine=float((Rotation.from_quat(final_q[[1,2,3,0]])*source_rotation.inv()).apply([0,0,1])[2]),upright_required_for_this_supply_gate=False)
        if early_action is not None:
            release_step=(correction_start+correction.release_start
                          if correction_start is not None and correction.release_start is not None else None)
            observed=bool(correction_start is None and actions and
                          (success or reason in ['carton below work height','workspace guard'] or 'G1 fell' in reason))
            intervention_type='pre_failure_contact_carry' if a.carry_window else 'pre_failure_carry' if a.early_carry_action is not None else 'pre_failure_release'
            result.update(intervention_type=intervention_type,policy_attempt_actions=min(len(actions),intervention_step),
                policy_failure_observed_before_intervention=bool(observed and not success),
                autonomous_outcome_observed=observed,
                collection_control='actual policy then OFFLINE early intervention; interrupted prefix is not a failed autonomous trial',
                carry_release_start_step=release_step,
                quality_admitted=bool(success and result['final_upright_cosine']>=.9 and release_step is not None))
            result['policy_attempt_success']=bool(success) if observed else None
        results.append(result);(folder/'result.json').write_text(json.dumps(result,indent=2))
        (out/'trials.json').write_text(json.dumps(results,indent=2));e.event('study_trial_end',**result)
        print('TRIAL',json.dumps(result),flush=True)
    recorder.close();recorder=None
    e.finish('stopped' if (out/'STOP').exists() else 'completed',successes=sum(r['success'] for r in results),trials=results,video_fps=20,
             actual_policy_execution=True,offline_teacher_only=False,
             autonomous_policy_successes=sum(r['autonomous_policy_success'] for r in results),
             corrective_successes=sum(r['success'] and r['failure_correction'] for r in results),
             production_sensor_handoff_validated=False,object_pose_commands_during_trial=False)
except Exception as exc:
    e.finish('failed',error=repr(exc));raise
finally:
    if recorder:recorder.close()
    app.close()
