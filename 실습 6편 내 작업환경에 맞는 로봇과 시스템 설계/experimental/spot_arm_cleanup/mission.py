"""Bounded physical tool executor. ER2 selects tools and pixels, never joint commands."""
import json,math,time,textwrap,hashlib
from pathlib import Path
import numpy as np
from kinematics import solve,rot,TCP
from protocol import unproject,floor_target_allowed,pickup_alignment_needed,approach_pose,snapshot_pose_valid,vertical_grasp_clearance,cargo_surface_grasp
from layout import navigation_command,scaled_manual_command
from student_commands import relative_goal,scalar,next_command
from motion_profile import PhaseGate,trajectory_duration
from perception import surface_inventory,empty_grasp,departure_error
from factory.camera_capture import capture_current_rgb

# Official finger joint range is [-pi/2, 0]. Leave clearance at release.
OPEN=-1.50

def write(path,data):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(data,indent=2,ensure_ascii=False));tmp.replace(path)

def run_mission(h,a,out,status,began):
    import torch,imageio.v2 as imageio
    from PIL import Image,ImageDraw,ImageFont
    from isaacsim.core.utils.types import ArticulationAction
    from isaacsim.core.utils.viewports import set_camera_view
    robot=h['robot'];body=h['body'];obj=h['obj'];world=h['world'];camera=h['camera']
    task_camera=h['task_camera'];cargo_camera=h['cargo_camera'];base=h['base'];tcp=h['tcp']
    arms=h['arms'];legs=h['legs'];grip=h['grip'];defaults=h['defaults'];stow=h['stow'];q=h['q'].copy()
    tray=h['tray_center'];origin=h['origin'];bin_center=h['bin_center'];policy=h['policy']
    phase='settle';phase_start=0.;targetq=stow.copy();motion_start=stow.copy();duration=3.;gripper=OPEN
    target_world=None;target_local=None;orientation_world=None;last=np.zeros(12);legtargets=defaults.copy();command=np.zeros(3)
    kp=np.full(len(q),300.);kd=np.full(len(q),15.);kp[legs]=60;kd[legs]=1.5;kp[grip]=35;kd[grip]=1
    if a.motion_profile in ('responsive','adaptive'):kp[arms]=600.;kd[arms]=30.
    hold=origin[:2].copy();standing_q=None;standing_at=0.;nav_goal=None;plan=[];index=0
    events=[];trace=[];turn=0;pending=None;observation={};feedback={'status':'ready'};finish=None
    collect_count=0;injected=False;api_text='';last_tool='';stage='settle';snapshots={};scripted_stage=0
    ready_at=6.;next_dock=None;current_area='A';visited={'A'}
    if a.cargo_probe:current_area='bin';visited={'bin'}
    tool_audits=[];before_tool=None;nav_started=0.;reserved_slots={};nav_route=[]
    visual_approach=None
    selected_grasp_yaw=None;tool_failure=None
    inventories={};cleared_areas={}
    active_instruction=None;command_id=None;seen_commands=set();command_start_turn=0;speed_scale=1.
    manual_goal=None;command_results=[];command_failure=None
    workshop=getattr(a,'workshop',False)
    workshop_queue=[];workshop_decision={};workshop_speed=.5;workshop_failure=None;nav_measure=None
    selected_shelf='A'
    phase_gate=PhaseGate(a.motion_profile)
    try:
        font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',17)
        title_font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',20)
    except OSError:font=title_font=ImageFont.load_default()
    if workshop:
        from workshop_video import VideoWriter
        writer=VideoWriter(out/'rollout.mp4') if a.record_video else None
        panel=VideoWriter(out/'synchronized.mp4') if a.record_video else None
    else:
        writer=imageio.get_writer(out/'rollout.mp4',fps=25,codec='libx264',quality=8,macro_block_size=16) if a.record_video else None
        panel=imageio.get_writer(out/'synchronized.mp4',fps=25,codec='libx264',quality=8,macro_block_size=16) if a.record_video else None
    write(out/'conditions.json',dict(reasoner=a.reasoner,model='gemini-robotics-er-2-preview' if a.reasoner=='er2' else None,
        interactive=a.interactive,workshop=workshop,command_interpreter='bounded Korean rules; no API or replay' if workshop else a.reasoner,condition=a.condition,material=a.material,items=a.items,scene=a.factory_scene,layout=a.layout,background=a.background,
        placement=a.placement,placement_seed=a.placement_seed,
        placement_sha256=hashlib.sha256(json.dumps(h['layout']['materials']).encode()).hexdigest(),
        scene_style=a.scene_style,motion_profile=a.motion_profile,physics_hz=500,policy_hz=50,
        carrier_style=a.carrier_style,
        original_scene_unchanged=True,other_production_robots='parked; no production-model execution in this run',
        arm_control='IK + gravity compensation',walking='official Spot policy',stationary_control='joint-space support posture',
        tool_center_wrist_m=TCP.tolist(),
        camera_intrinsics={name:cam.get_intrinsics_matrix().tolist() for name,cam in [('front',task_camera),('cargo',cargo_camera)]},
        arm_drive_stiffness=kp[arms].tolist(),arm_drive_damping=kd[arms].tolist(),arm_force_limit_unchanged=True,
        perception='Simulator object pose; local rules, no vision-language inference' if workshop else 'RGB selected pixel + matching camera depth; robot pose and surveyed bin pose',
        object_pose_truth='evaluation only in er2 mode; scripted diagnostic reads it for targeting',
        base_localization='ideal simulated robot pose; no SLAM or localization-noise evaluation',
        infrastructure='surveyed service areas and bin; clear short approach corridor',
        cargo_probe=a.cargo_probe,preloaded_diagnostic=a.cargo_probe,
        self_collisions=False,object_attachment=False,object_teleport=False))
    def event(kind,t,**kw):events.append(dict(event=kind,sim_time=t,wall=time.time(),**kw));write(out/'events.json',events)
    def physical_regions():
        bp,br=base();regions={}
        for material in h['objects']:
            position=np.asarray(material.get_world_pose()[0]);local=br.T@(position-bp)
            in_tray=bool(abs(local[0]-tray[0])<.18 and abs(local[1]-tray[1])<.16 and .01<local[2]-tray[2]<.20)
            in_bin=bool(np.all(np.abs(position[:2]-bin_center[:2])<.16) and .28<position[2]<.43)
            regions[material.name]='bin' if in_bin else 'tray' if in_tray else 'floor'
        return regions
    def start_step(step,t):
        nonlocal phase,phase_start,motion_start,targetq,gripper,duration,target_world,target_local,orientation_world
        phase=step['phase'];phase_start=t;duration=step.get('duration',2.)
        phase_gate.reset()
        motion_start=robot.get_joint_positions()[arms].copy();target_world=None;target_local=None;orientation_world=None
        if 'grip' in step:gripper=step['grip']
        bp,br=base()
        if 'local' in step:target_local=np.array(step['local']);target_world=bp+br@target_local
        elif 'point' in step:target_world=np.array(step['point'])
        elif 'lift' in step:target_world=tcp()+[0,0,step['lift']]
        if target_world is not None:
            g=br.T@(target_world-bp);yaw=math.atan2(g[1],g[0]-.292)
            cargo=phase in ('approach_cargo','descend_cargo')
            orientation=rot('z',yaw)@rot('y',math.pi/2)
            if 'lift' in step:
                # Preserve measured jaw orientation during extraction. Switching
                # back to radial yaw here twists a PCA-aligned grasp in contact.
                orientation_world=h['rotation'](h['wrist'].get_world_pose()[1])
                orientation=br.T@orientation_world
            if step.get('grasp_yaw_world') is not None:
                desired=step['grasp_yaw_world'];base_yaw=math.atan2(br[1,0],br[0,0])
                # Either sign of a principal axis describes the same jaw line.
                desired=min((desired,desired+math.pi),key=lambda v:abs((v-base_yaw-yaw+math.pi)%(2*math.pi)-math.pi))
                orientation_world=rot('z',desired)@rot('y',math.pi/2)
                orientation=br.T@orientation_world
            targetq,err,ang=solve(g,orientation,motion_start,orientation_weight=.08 if cargo else .20)
            if err>.025 or ang>(.5 if cargo else .25):raise RuntimeError(f'IK rejected {phase}: position={err:.3f} angle={ang:.3f}')
        elif step.get('stow'):targetq=stow.copy()
        nominal=duration
        duration=trajectory_duration(a.motion_profile,phase,nominal,motion_start,targetq)
        event('motor_phase',t,phase=phase,nominal_duration_s=nominal,trajectory_duration_s=duration,
              start_joints=motion_start.tolist(),target_joints=targetq.tolist(),
              target_source='Simulator object pose / calibrated shelf and tray / measured TCP' if workshop else 'RGB-D / calibrated tray or bin / measured current TCP')
    def start_plan(steps,t):
        nonlocal plan,index,stage
        plan=steps;index=0;stage='manipulate';start_step(plan[0],t)
    def grounded(arguments,camera_name):
        nonlocal selected_grasp_yaw
        selected_grasp_yaw=None
        if arguments.get('observation_id')!=observation.get('observation_id'):raise ValueError('Stale observation; request a fresh image')
        snap=snapshots[camera_name]
        # Snapshots are captured while parked. Pose drift invalidates rather than silently retargeting.
        bp,br=base()
        if not snapshot_pose_valid(bp,br,snap['base'],snap['base_rotation']):raise ValueError('Robot moved since observation; reobserve')
        g,(y,x),z=unproject(arguments.get('point'),snap['depth'],snap['intrinsics'],snap['position'],snap['rotation'])
        if not np.isfinite(g).all():raise ValueError('Invalid projection')
        event('rgbd_target',world.current_time,observation_id=observation['observation_id'],
              view=camera_name,pixel=[y,x],depth=z,target=np.asarray(g).tolist())
        support_z=0. if camera_name=='front' else float((bp+br@(tray+[0,0,.006]))[2])
        height=float(g[2]-support_z)
        if not .012<height<.18:raise ValueError('Selected point is not above the pickup support surface')
        if camera_name in ('front','cargo'):
            workspace=(snap['base']+snap['base_rotation']@tray,snap['base_rotation'],[.15,.13]) if camera_name=='cargo' else None
            surface=cargo_surface_grasp(arguments['point'],snap['depth'],snap['intrinsics'],snap['position'],snap['rotation'],support_z,workspace=workspace)
            event('cargo_surface_grasp' if camera_name=='cargo' else 'floor_surface_grasp',world.current_time,observation_id=observation['observation_id'],**surface)
            g=np.asarray(surface['target']);selected_grasp_yaw=surface['yaw_world']
        if camera_name=='front':
            clearance=vertical_grasp_clearance(g,snap['depth'],snap['intrinsics'],snap['position'],snap['rotation'])
            event('grasp_clearance',world.current_time,**clearance)
            if not clearance['clear']:
                raise ValueError('RGB-D shows an obstructed or unobserved vertical grasp corridor; do not collect this point')
        # Top-surface depth -> approximate grasp center, including a spool lying on its side.
        return np.asarray(g)-[0,0,min(.04,max(.005,height/2-.01))]
    def request(t):
        nonlocal turn,pending,observation,snapshots,api_text,inventories
        turn+=1
        if turn>160 or turn-command_start_turn>28:raise RuntimeError('ER2 turn budget reached')
        oid=f'{turn:03d}';images={};snapshots={};bp,br=base()
        # RGB, depth and calibration must describe the same parked pose.
        # The render pipeline can still contain frames from the preceding move.
        camera_pose()
        for name,cam in [('front',task_camera),('cargo',cargo_camera)]:
            rgb,capture=capture_current_rgb(world,cam,flush_passes=4 if name=='front' else 1)
            depth=cam.get_current_frame().get('distance_to_image_plane')
            if depth is None or np.asarray(depth).shape!=rgb.shape[:2]:raise RuntimeError('Matched RGB/depth not ready')
            path=out/'observations'/f'{oid}_{name}.png';Image.fromarray(rgb).save(path)
            np.save(path.with_suffix('.depth.npy'),depth)
            pos,quat=cam.get_world_pose(camera_axes='ros');matrix=h['rotation'](quat);intrinsics=cam.get_intrinsics_matrix()
            images[name]=str(path.relative_to(out));snapshots[name]={'depth':np.asarray(depth).copy(),'base':bp.copy(),'base_rotation':br.copy(),
                'position':np.asarray(pos),'rotation':matrix,'intrinsics':intrinsics,'rgb':rgb.copy()}
            write(path.with_suffix('.camera.json'),{'position':np.asarray(pos).tolist(),'rotation':matrix.tolist(),'intrinsics':intrinsics.tolist(),'depth_kind':'distance_to_image_plane',
                  'base_position':bp.tolist(),'base_rotation':br.tolist(),**capture})
            event('camera_alignment',t,observation_id=oid,view=name,**capture)
        inventories={}
        yaw=math.atan2(br[1,0],br[0,0]);floor_rotation=rot('z',yaw)
        floor_origin=bp.copy();floor_origin[2]=0.
        for name,view,pos,rotation_,bounds in [
            ('floor','front',floor_origin,floor_rotation,((.5,1.4),(-.45,.45))),
            ('cargo','cargo',bp+br@(tray+[0,0,.006]),br,((-.15,.15),(-.13,.13))),
            ('bin','front',bin_center+[0,0,.01],np.eye(3),((-.16,.16),(-.16,.16)))]:
            if name=='bin' and current_area!='bin':continue
            snap=snapshots[view]
            inventories[name]=surface_inventory(snap['depth'],snap['intrinsics'],snap['position'],snap['rotation'],pos,rotation_,bounds)
        if current_area in ('A','B'):
            if inventories['floor']['empty_observed']:cleared_areas[current_area]=oid
            else:cleared_areas.pop(current_area,None)
        write(out/'observations'/f'{oid}_inventory.json',inventories)
        event('sensor_inventory',t,observation_id=oid,area=current_area,inventory=inventories)
        observation={'observation_id':oid,'images':images,'sim_time':t}
        api_text=f'Awaiting ER2 response for observation {oid}'
        payload=observation|{'student_instruction':active_instruction,'command_id':command_id,'speed_scale':speed_scale,'feedback':feedback,'gripper_joint_rad':float(robot.get_joint_positions()[grip]),'last_tool':last_tool,
            'current_area':current_area,'available_areas':['A','B'] if a.items==2 else ['A'],'visited_areas':sorted(visited),
            'reserved_slots_from_commands':reserved_slots,'reservation_note':'Command bookkeeping only; inspect images to verify actual contents.',
            'depth_inventory':inventories,'floor_clear_observations':cleared_areas.copy()}
        write(out/'requests'/f'{oid}.json',payload);pending=oid;event('model_request',t,observation_id=oid)
    def handle(name,args,t):
        nonlocal last_tool,stage,pending,nav_goal,hold,standing_q,collect_count,injected,finish,feedback,next_dock,before_tool,visual_approach,tool_failure,speed_scale,manual_goal,active_instruction
        last_tool=name;pending=None;event('tool_call',t,name=name,arguments=args)
        tool_failure=None
        if name=='observe':stage='ready';return
        if name=='set_speed':
            if not a.interactive:raise ValueError('Use interactive mode for movement practice')
            speed_scale=scalar(args.get('scale'),.25,1)
            feedback={'status':'speed_set','scale':speed_scale};stage='ready';return
        if name=='move_base':
            if not a.interactive or current_area not in ('A','B'):raise ValueError('Relative movement is limited to service areas in interactive mode')
            bp,br=base()
            if workshop:
                from workshop_commands import movement_goal
                manual_goal=movement_goal(bp,math.atan2(br[1,0],br[0,0]),origin,args.get('direction'),args.get('distance_m',.2))
            else:
                manual_goal=relative_goal(bp,math.atan2(br[1,0],br[0,0]),h['layout']['docks_xy_yaw'][current_area],args.get('direction'),args.get('distance_m',.2),args.get('angle_deg',15))
            next_dock=current_area
            start_plan([dict(phase='stow_for_manual_move',stow=True,duration=3)],t);return
        if name=='finish':
            if a.interactive:
                command_results.append(dict(command_id=command_id,instruction=active_instruction,model_report=None if workshop else args,
                    interpreter='local_rules' if workshop else 'er2',decision=workshop_decision if workshop else None,
                    failure=workshop_failure if workshop else command_failure,sim_time=t,physical_regions=physical_regions()))
                write(out/'command_results.json',command_results)
                active_instruction=None;stage='awaiting_command';phase='awaiting_command'
                feedback={'status':'awaiting_command'};return
            if args.get('success') and a.reasoner=='er2':
                required={'A','B'} if a.items==2 else {'A'}
                if required-set(cleared_areas):raise ValueError('Completion requires observed floor clearance in every area, not just visiting: '+str(sorted(required-set(cleared_areas))))
                if current_area!='bin' or not inventories['cargo']['empty_observed'] or not inventories.get('bin',{}).get('candidates'):
                    raise ValueError('Completion requires a fresh empty-cargo observation and deposited objects visible in the bin.')
            finish=args;stage='finished';return
        if name=='collect':
            target=grounded(args,'front') if a.reasoner=='er2' else np.asarray(obj.get_world_pose()[0])+[0,0,.04 if workshop and obj.name=='screwdriver' else .01]
            bp,br=base();local=br.T@(target-bp)
            if a.reasoner=='er2' and pickup_alignment_needed(local):
                raise ValueError('Approach the selected scrap using approach_scrap, then select it again in a fresh image')
            if not floor_target_allowed(local,target[2]):raise ValueError('Target outside floor pickup workspace; do not touch workstation parts')
            before_tool=physical_regions()
            if collect_count>=6:raise ValueError('Six pickup attempts exhausted; report a bounded failure.')
            collect_count+=1;miss=a.condition=='grasp_miss' and not injected
            if miss:injected=True;event('injected_gripper_miss',t,mechanism='first close command held open; no object movement')
            close=OPEN if miss else 0.
            slot=args.get('slot','front')
            if slot not in ('front','rear'):raise ValueError('Unknown tray slot')
            if slot in reserved_slots and reserved_slots[slot]!=current_area:
                raise ValueError('This slot is reserved for the other area; use the other slot to keep materials separate')
            reserved_slots[slot]=current_area
            storage=tray+(np.array([.07 if slot=='front' else -.09,0,0]) if a.items==2 else 0)
            steps=[dict(phase='approach_ground',point=target+[0,0,.20],duration=3,grip=OPEN,grasp_yaw_world=selected_grasp_yaw),dict(phase='descend',point=target,duration=2,grasp_yaw_world=selected_grasp_yaw),
                   dict(phase='grasp',grip=close,duration=1.4),dict(phase='lift',lift=.25,duration=2.5),
                   dict(phase='over_back',local=storage+[0,0,.30],duration=4),dict(phase='lower_into_tray',local=storage+[0,0,.10],duration=2),
                   dict(phase='release_tray',grip=OPEN,duration=1.4),dict(phase='clear_tray',local=storage+[0,0,.34],duration=2),dict(phase='stow',stow=True,duration=3)]
            start_plan(steps,t)
        elif name=='approach_scrap':
            if current_area not in ('A','B'):raise ValueError('Approach is allowed only in a service area')
            target=grounded(args,'front');bp,br=base()
            visual_approach=approach_pose(target,bp,br,h['layout']['docks_xy_yaw'][current_area])
            next_dock=current_area
            event('visual_approach_planned',t,source='selected pixel and matching depth',
                  target=target.tolist(),base_goal=visual_approach,observation_id=observation['observation_id'])
            start_plan([dict(phase='stow_for_visual_approach',stow=True,duration=3)],t)
        elif name in ('go_to_bin','move_to_area'):
            # Always stow before locomotion. The bin dock is surveyed infrastructure, not object truth.
            area=args.get('area')
            if name=='move_to_area' and (a.items!=2 or area not in ('A','B')):raise ValueError('Unavailable survey area')
            if a.reasoner=='er2' and not a.interactive and current_area in ('A','B'):
                error=departure_error(inventories['floor'])
                if error:raise ValueError(error)
            next_dock='bin' if name=='go_to_bin' else area
            start_plan([dict(phase='stow_for_travel',stow=True,duration=3)],t)
        elif name=='unload':
            if current_area!='bin':raise ValueError('Reach the bin dock before unloading')
            target=grounded(args,'cargo') if a.reasoner=='er2' else np.asarray(obj.get_world_pose()[0])+[0,0,.04 if workshop and obj.name=='screwdriver' else .01]
            bp,br=base();local=br.T@(target-bp)
            if abs(local[0]-tray[0])>.18 or abs(local[1]-tray[1])>.16:raise ValueError('Unload point must lie in the back tray')
            before_tool=physical_regions()
            start_plan([dict(phase='raise_for_cargo',local=[.45,0,.50],duration=2,grip=OPEN),
                dict(phase='over_cargo_high',local=tray+[0,0,.36],duration=3),
                dict(phase='approach_cargo',point=target+[0,0,.17],duration=2,grasp_yaw_world=selected_grasp_yaw),
                dict(phase='descend_cargo',point=target,duration=2,grasp_yaw_world=selected_grasp_yaw),
                dict(phase='grasp_cargo',grip=0,duration=1.4),dict(phase='lift_cargo',lift=.25,duration=2.5),
                dict(phase='over_bin',point=bin_center+[0,0,.28],duration=4),dict(phase='lower_bin',point=bin_center+[0,0,.12],duration=2),
                dict(phase='release_bin',grip=OPEN,duration=1.4),dict(phase='clear_bin',lift=.25,duration=2),dict(phase='stow',stow=True,duration=3)],t)
        else:raise ValueError('Unknown cleanup tool')
    def camera_pose():
        bp,br=base()
        # Follow along the short service corridor; keep the bin in the overview
        # even when the second pickup area is farther from the starting pose.
        set_camera_view(eye=bp+np.array([3.3,-3.2,2.3]),target=bp+np.array([.65,.7,-.03]),camera_prim_path=camera.prim_path)
        set_camera_view(eye=bp+br@np.array([.50,0,.23]),target=bp+br@np.array([.95,0,-.35]),camera_prim_path=task_camera.prim_path)
        set_camera_view(eye=bp+br@(tray+[-.10,.35,.70]),target=bp+br@tray,camera_prim_path=cargo_camera.prim_path)
    reason='time_limit'
    try:
        for tick in range(round(a.seconds*500)):
            t=tick/500;bp,br=base()
            if time.monotonic()-began>a.max_wall:reason='wall_limit';break
            if tick%10==0:
                if stage=='settle' and t>4:
                    stage='awaiting_command' if a.interactive else 'ready';phase=stage;standing_q=None
                if stage=='awaiting_command' and tick%100==0:
                    item=next_command(out/'commands',seen_commands)
                    if item:
                        command_id,active_instruction=item;seen_commands.add(command_id);command_start_turn=turn
                        collect_count=0;command_failure=None;stage='ready';phase='ready';ready_at=t
                        event('student_instruction',t,command_id=command_id,text=active_instruction)
                        if workshop:
                            from workshop_commands import parse_instruction
                            workshop_decision=parse_instruction(active_instruction);workshop_failure=None
                            event('command_interpretation',t,interpreter='local_rules',**workshop_decision)
                            workshop_queue=list(workshop_decision['actions'])
                            if workshop_decision['status']=='clarification_required':
                                command_results.append(dict(command_id=command_id,instruction=active_instruction,interpreter='local_rules',**workshop_decision,sim_time=t))
                                write(out/'command_results.json',command_results)
                                api_text=workshop_decision['question'];active_instruction=None;stage='awaiting_command';phase=stage
                                print(workshop_decision['question'],flush=True)

                if stage=='ready' and pending is None and tick%20==0 and t>=ready_at:
                    if workshop:
                        item=workshop_queue.pop(0) if workshop_queue else {'name':'finish','arguments':{}}
                        name=item['name'];args=item['arguments']
                        try:
                            if name=='stop':reason='student_finished';break
                            if name=='workshop_speed':
                                workshop_speed=args['speed_m_s'];event('speed_set',t,speed_m_s=workshop_speed)
                                api_text=f'Forward speed limit: {workshop_speed:.2f} m/s'
                                handle('finish',{},t)
                            elif name=='workshop_select':
                                from workshop_commands import OBJECTS
                                obj=h['objects'][OBJECTS[args['object']]['index']]
                                selected_shelf=args['shelf'];bin_center=h['workshop_shelves'][selected_shelf]
                                dock=np.asarray(h['layout']['docks_xy_yaw']['bin']).copy()
                                dock[1]=bin_center[1];h['layout']['docks_xy_yaw']['bin']=dock.tolist()
                                if physical_regions()[obj.name]!='floor' or float(obj.get_world_pose()[0][2])>.15:
                                    raise ValueError('선택한 물체가 바닥 수거 위치에 없습니다. 다른 물체를 선택하세요.')
                                if all(region!='tray' for region in physical_regions().values()):reserved_slots.clear()
                                api_text=f"{args['object']} -> shelf {selected_shelf}"
                            else:handle(name,args,t)
                        except (ValueError,RuntimeError) as exc:
                            workshop_failure=str(exc);workshop_queue=[]
                            event('command_rejected',t,error=str(exc));handle('finish',{},t)
                    elif a.reasoner=='er2':request(t);stage='waiting' 
                    else:
                        sequence=['unload','finish'] if a.cargo_probe else ['collect','go_to_bin','unload','finish']
                        action=sequence[min(scripted_stage,len(sequence)-1)];scripted_stage+=1
                        handle(action,{'success':True} if action=='finish' else {},t)
                if stage=='waiting':
                    answer=out/'responses'/f'{pending}.json'
                    if answer.exists():
                        resp=json.loads(answer.read_text());api_text=resp.get('text','')[:350]
                        if resp.get('error'):
                            if not a.interactive:raise RuntimeError(resp['error'])
                            command_failure=resp['error'];event('command_failed',t,error=command_failure)
                            handle('finish',{'success':False,'evidence':command_failure},t)
                            continue
                        calls=resp.get('calls',[])
                        try:
                            if len(calls)!=1:raise ValueError('Exactly one tool per turn is required')
                            handle(calls[0]['name'],calls[0].get('arguments',{}),t)
                        except (ValueError,RuntimeError) as exc:
                            feedback={'status':'rejected','error':str(exc)};stage='ready';pending=None;event('tool_rejected',t,error=str(exc))
                if stage=='finished':reason='model_finished';break
                phase_done=False
                if stage=='manipulate':
                    joint_error=float(np.max(np.abs(robot.get_joint_positions()[arms]-targetq)))
                    joint_speed=float(np.max(np.abs(robot.get_joint_velocities()[arms])))
                    tcp_goal=bp+br@target_local if target_local is not None else target_world
                    tcp_error=0. if tcp_goal is None else float(np.linalg.norm(tcp()-tcp_goal))
                    phase_done=phase_gate.ready(t-phase_start,duration,joint_error,joint_speed,tcp_error)
                if phase_done:
                    event('motor_phase_completed',t,phase=phase,elapsed_s=t-phase_start,
                          trajectory_s=duration,completion=phase_gate.completion,
                          joint_error_rad=joint_error,joint_speed_rad_s=joint_speed,tcp_error_m=tcp_error)
                    if phase in ('descend','descend_cargo') and tcp_error>.04:
                        tool_failure={'status':'failed','tool':last_tool,'error':'Descent did not reach the observed grasp target; gripper was not closed.',
                                      'tcp_error_m':tcp_error,'instruction':'Inspect a fresh image before deciding what to do next.'}
                        event('grasp_aborted_before_closure',t,**tool_failure)
                        start_plan([dict(phase='abort_lift',lift=.16,duration=2,grip=OPEN),dict(phase='abort_stow',stow=True,duration=3)],t)
                        phase_done=False
                    if phase in ('lift','lift_cargo') and empty_grasp(float(robot.get_joint_positions()[grip]),h['grasp_contacts'].get_net_contact_forces(dt=.002)):
                        tool_failure={'status':'failed','tool':last_tool,'error':'Lift ended with fully closed jaws and no contact: empty grasp.',
                                      'instruction':'Reobserve and select the material again. Do not count this motor motion as a transfer.'}
                        event('empty_grasp_detected',t,**tool_failure)
                        start_plan([dict(phase='abort_stow',stow=True,duration=3,grip=OPEN)],t)
                        phase_done=False
                if phase_done:
                    index+=1
                    if index<len(plan):
                        try:start_step(plan[index],t)
                        except RuntimeError as exc:
                            if not workshop:raise
                            tool_failure={'status':'failed','tool':last_tool,'error':str(exc)}
                            workshop_failure=str(exc)
                            event('unreachable_grasp_aborted',t,**tool_failure)
                            start_plan([dict(phase='abort_stow',stow=True,duration=3,grip=OPEN)],t)
                    elif last_tool in ('go_to_bin','move_to_area','approach_scrap','move_base'):
                        stage='navigate';phase='navigate'
                        nav_route=[]
                        if last_tool=='move_base':nav_route.append(manual_goal)
                        elif last_tool=='approach_scrap':
                            nav_route.append(visual_approach)
                        elif not workshop and next_dock=='bin' and h['layout'].get('bin_approach') is not None:
                            nav_route.append(h['layout']['bin_approach'])
                        if last_tool not in ('approach_scrap','move_base'):
                            if workshop:
                                from workshop_commands import transfer_route
                                nav_route=transfer_route(bp,h['layout']['docks_xy_yaw'][next_dock],origin[1])
                            else:nav_route.append(h['layout']['docks_xy_yaw'][next_dock])
                        nav_goal=nav_route.pop(0);nav_started=t
                        if workshop:nav_measure={'start':bp.copy(),'sim_time':t,'wall_time':time.monotonic(),'target':list(nav_goal),'speed_m_s':workshop_speed}
                        event('navigation_target',t,target=nav_goal,remaining_waypoints=nav_route)
                        standing_q=None;last[:]=0
                    else:
                        if last_tool in ('collect','unload') and before_tool is not None:
                            after=physical_regions();target_region='tray' if last_tool=='collect' else 'bin'
                            moved=[name for name,value in after.items() if value==target_region and before_tool[name]!=target_region]
                            dropped=[name for name,value in after.items() if before_tool[name] in ('tray','bin') and value=='floor']
                            audit=dict(tool=last_tool,sim_time=t,before=before_tool,after=after,newly_transferred=moved,
                                       dropped=dropped,success=len(moved)==1 and not dropped)
                            tool_audits.append(audit);write(out/'physical_tool_audit.json',tool_audits)
                            event('physical_tool_audit',t,**{k:v for k,v in audit.items() if k!='sim_time'})
                            if workshop and (not audit['success'] or moved!=[obj.name]):
                                workshop_failure=f'{last_tool}: selected object transfer was not confirmed'
                                workshop_queue=[{'name':'finish','arguments':{}}]
                            before_tool=None
                        if workshop and tool_failure:
                            workshop_failure=tool_failure['error'];workshop_queue=[{'name':'finish','arguments':{}}]
                        feedback=tool_failure or {'status':'motion_sequence_completed','tool':last_tool,'instruction':'Inspect images to determine whether the object moved.'}
                        stage='ready';phase='ready';ready_at=t+.5;event('tool_completed',t,name=last_tool)
                walking=stage=='navigate'
                desired=np.zeros(3);goal=origin[:2] if stage=='settle' else nav_goal
                if walking:
                    desired,arrived=navigation_command(bp,br,nav_goal,precision=last_tool=='approach_scrap' or (last_tool=='move_base' and not workshop))
                    desired=scaled_manual_command(desired,speed_scale) if last_tool=='move_base' and not workshop else desired*speed_scale
                    if workshop:
                        # Reuse the tested gait's reachable command range. Tiny
                        # lateral commands can leave this policy in a crouched stand.
                        desired[0]=np.clip(desired[0],-workshop_speed,workshop_speed)
                    if t-nav_started>35:
                        if not a.interactive:raise RuntimeError('Dock approach exceeded 35 simulation seconds')
                        command_failure='이동 제한시간 안에 목표 자세에 도달하지 못했습니다. 현재 위치에서 멈췄습니다.'
                        event('command_failed',t,error=command_failure,target=nav_goal,base=bp.tolist())
                        desired[:]=0.;command[:]=0.;walking=False;standing_q=None;nav_route=[];manual_goal=None
                        if workshop:workshop_failure=command_failure;workshop_queue=[]
                        handle('finish',{'success':False,'evidence':command_failure},t)
                        arrived=False
                    if arrived:
                        if nav_route:
                            nav_goal=nav_route.pop(0);nav_started=t
                            event('navigation_target',t,target=nav_goal,remaining_waypoints=nav_route)
                        else:
                            stage='ready';phase='ready';walking=False;standing_q=None;ready_at=t+1.5
                            current_area=next_dock;visited.add(next_dock)
                            feedback={'status':'arrived','tool':last_tool,'area':next_dock};event('tool_completed',t,name=last_tool)
                            if workshop and nav_measure:
                                event('measured_navigation',t,speed_limit_m_s=nav_measure['speed_m_s'],
                                    start=nav_measure['start'].tolist(),end=bp.tolist(),target=nav_measure['target'],
                                    displacement_m=float(np.linalg.norm(bp[:2]-nav_measure['start'][:2])),
                                    simulation_elapsed_s=t-nav_measure['sim_time'],wall_elapsed_s=time.monotonic()-nav_measure['wall_time'])
                                nav_measure=None

                command+=np.clip(desired-command,-np.array([.35,.3,.5])*.02,np.array([.35,.3,.5])*.02)
                obs=np.r_[br.T@body.get_linear_velocity(),br.T@body.get_angular_velocity(),br.T@np.array([0,0,-1]),command,
                    robot.get_joint_positions()[legs]-defaults,robot.get_joint_velocities()[legs],last].astype(np.float32)
                if walking:
                    with torch.inference_mode():last=policy(torch.from_numpy(obs)).numpy().reshape(12)
                    legtargets=defaults+.2*last;standing_q=None
                else:
                    if standing_q is None:standing_q=robot.get_joint_positions()[legs].copy();standing_at=t
                    blend=np.clip(t-standing_at,0,1);legtargets=standing_q*(1-blend)+defaults*blend
                gain=60. if walking else 240.;damp=1.5 if walking else 8.
                if kp[legs[0]]!=gain:kp[legs]=gain;kd[legs]=damp;robot.get_articulation_controller().set_gains(kp,kd)
                if stage=='manipulate':
                    alpha=np.clip((t-phase_start)/duration,0,1);alpha=alpha*alpha*(3-2*alpha)
                    if target_world is not None and alpha>.6 and tick%50==0:
                        g=target_local if target_local is not None else br.T@(target_world-bp)
                        cargo=phase in ('approach_cargo','descend_cargo')
                        orientation=br.T@orientation_world if orientation_world is not None else rot('z',math.atan2(g[1],g[0]-.292))@rot('y',math.pi/2)
                        sol,err,ang=solve(g,orientation,targetq,orientation_weight=.08 if cargo else .20)
                        if err<.025 and ang<(.5 if cargo else .25):targetq=sol
                    q[arms]=motion_start+alpha*(targetq-motion_start)
                q[legs]=legtargets;q[grip]=gripper
                tau=np.zeros(len(q));tau[arms]=robot._articulation_view.get_generalized_gravity_forces()[0,arms]
                robot.apply_action(ArticulationAction(joint_positions=q,joint_efforts=tau))
            if tick%20==0:camera_pose()
            if h.get('live'):h['live'].gate(world.render,'Phase: '+phase)
            world.step(render=tick%20==0)
            if tick%20==0:
                rgba=camera.get_rgba()
                if a.record_video and rgba is not None and rgba.size:
                    img=Image.fromarray(rgba[:,:,:3]);draw=ImageDraw.Draw(img);draw.rectangle((0,0,960,40),fill=(15,27,42))
                    draw.text((12,10),f'Spot+Arm | {"local rules" if workshop else a.reasoner} | {phase} | {t:.2f}s',fill='white',font=title_font);writer.append_data(np.asarray(img))
                    canvas=Image.new('RGB',(1600,720),(15,27,42));canvas.paste(img,(0,0))
                    for k,(view,cam) in enumerate((('front',task_camera),('cargo',cargo_camera))):
                        rgb=snapshots.get(view,{}).get('rgb')
                        if rgb is None:rgb=cam.get_rgba()
                        if rgb is not None and rgb.size:canvas.paste(Image.fromarray(rgb[:,:,:3]).resize((320,240)),(960+320*k,0))
                    draw=ImageDraw.Draw(canvas);draw.text((970,250),'FRONT CAMERA' if workshop else 'API INPUT: FRONT',fill='white',font=font)
                    draw.text((1290,250),'BACK TRAY CAMERA' if workshop else 'API INPUT: BACK TRAY',fill='white',font=font)
                    draw.text((970,280),f'Live simulation cameras / {t:.2f}s' if workshop else f'Observation {observation.get("observation_id","-")} / captured {observation.get("sim_time",0):.2f}s',fill='white',font=font)
                    draw.text((970,310),f'Local command | {last_tool}' if workshop else f'API turn: {turn} | last tool: {last_tool}',fill='#91e0c0',font=font)
                    draw.text((970,340),f'Motor phase: {phase}',fill='white',font=font)
                    message=api_text or 'Waiting for visual observation / physical tool'
                    draw.text((970,380),'LOCAL COMMAND' if workshop else 'API OUTPUT',fill='#91e0c0',font=font)
                    for i,line in enumerate(textwrap.wrap(message,width=59)[:7]):draw.text((970,410+i*24),line,fill='white',font=font)
                    draw.text((970,610),'ER2: tools / pixels. RL + IK: motion.' if a.reasoner=='er2' else 'LOCAL RULES: no LLM / no replay.' if workshop else 'SCRIPTED DIAGNOSTIC: no ER2 calls.',fill='white',font=font)
                    draw.text((970,640),'No attachment / teleport. Self collision off.',fill='white',font=font)
                    panel.append_data(np.asarray(canvas))
                    if tick%500==0:
                        canvas.save(out/'latest.tmp.png');(out/'latest.tmp.png').replace(out/'latest.png')
            if tick%100==0:
                contact_data={}
                if a.cargo_probe:
                    f,p,n,d,count,start=h['grasp_contacts'].get_contact_force_data(dt=.002)
                    used=sorted({i for c,s in zip(np.asarray(count).flat,np.asarray(start).flat) for i in range(int(s),int(s+c))})
                    contact_data={'forces':f[used].tolist(),'points':p[used].tolist(),
                                  'normals':n[used].tolist(),'counts':count.tolist()}
                trace.append(dict(sim_time=t,physics_time=float(world.current_time),physics_step=int(world.current_time_step_index),phase=phase,stage=stage,base=bp.tolist(),object=obj.get_world_pose()[0].tolist(),
                    base_rotation=br.tolist(),leg_measured=robot.get_joint_positions()[legs].tolist(),leg_command=legtargets.tolist(),
                    arm_measured=robot.get_joint_positions()[arms].tolist(),arm_command=q[arms].tolist(),
                    gripper_contact_forces=h['grasp_contacts'].get_net_contact_forces(dt=.002).tolist(),
                    object_contact_details=contact_data,
                    arm_applied_effort=robot.get_applied_joint_efforts()[arms].tolist(),
                    tcp_target=None if target_world is None else (bp+br@target_local if target_local is not None else target_world).tolist(),
                    objects={o.name:o.get_world_pose()[0].tolist() for o in h['objects']},tcp=tcp().tolist(),command=command.tolist(),gripper=float(robot.get_joint_positions()[grip])))
            if tick%500==0:
                status('running',phase=phase,stage_detail=stage,sim_time=t,turn=turn,base=bp.tolist(),command_id=command_id,speed_scale=speed_scale,workshop_speed_m_s=workshop_speed if workshop else None,question=workshop_decision.get('question') if workshop else None)
                write(out/'trace.json',trace)
            if t>3 and (bp[2]<.28 or br[2,2]<.65):reason='balance_failure';break
        if a.interactive and active_instruction:
            command_results.append(dict(command_id=command_id,instruction=active_instruction,
                interpreter='local_rules' if workshop else 'er2',status='stopped' if reason=='student_finished' else 'interrupted',
                failure=None if reason=='student_finished' else reason,sim_time=t,physical_regions=physical_regions()))
            write(out/'command_results.json',command_results)
        checks={}
        for material in h['objects']:
            op=np.asarray(material.get_world_pose()[0]);checks[material.name]=dict(position=op.tolist(),
                in_bin=bool(abs(op[0]-bin_center[0])<.16 and abs(op[1]-bin_center[1])<.16 and .28<op[2]<.43 and np.linalg.norm(material.get_linear_velocity())<.05))
        success=all(c['in_bin'] for c in checks.values())
        clean_demo=bool(success and a.condition=='normal' and collect_count==a.items and len(tool_audits)==2*a.items
                        and all(row['success'] for row in tool_audits) and not any(e['event']=='tool_rejected' for e in events))
        result=dict(success=success,interactive=a.interactive,command_results=command_results,success_scope='all cleanup objects physically in bin; see command_results for interactive requests',reason=reason,model_report=finish,sim_seconds=t,wall_seconds=time.monotonic()-began,collect_attempts=collect_count,
                    motion_profile=a.motion_profile,scene_style=a.scene_style,
                    physical_final_object=op.tolist(),objects=checks,visited_areas=sorted(visited),condition=a.condition,material=a.material,reasoner=a.reasoner,
                    normal_demo_automatic_check=clean_demo,physical_tool_audits=tool_audits,visual_review_required=True)
        if workshop:
            result.update(success=None,success_scope='Read per-command physical transfers and shelf placements; no blanket completion claim',
                interpreter='local_rules',llm_called=False,replay=False,
                shelf_placements={material.name:{key:bool(np.all(np.abs(np.asarray(material.get_world_pose()[0])[:2]-center[:2])<.16) and .28<float(material.get_world_pose()[0][2])<.43 and np.linalg.norm(material.get_linear_velocity())<.05) for key,center in h['workshop_shelves'].items()} for material in h['objects']})
        write(out/'result.json',result);status('completed',**result)
    finally:
        if writer:writer.close()
        if panel:panel.close()
        write(out/'trace.json',trace);write(out/'events.json',events)
        world.stage.GetRootLayer().Export(str(out/'scene.usda'))
