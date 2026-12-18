"""Easier warehouse G1 cell matched to the official GR00T geometry and instruction.

Only initial scene poses/box dimensions are changed. Actual GR00T supplies every
upper-body and navigation target; Homie supplies lower-body joint actions.
"""
import argparse,json,sys,time
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--output',required=True)
p.add_argument('--episodes',type=int,default=2);p.add_argument('--actions',type=int,default=1500)
p.add_argument('--box',choices=['official','shared_carton'],default='official')
p.add_argument('--official-fixtures',action='store_true',help='Reuse Arena shelf/table meshes at their training-relative poses')
p.add_argument('--stop-on-success',action='store_true')
p.add_argument('--local-arena-assets',action='store_true')
p.add_argument('--box-scale',type=float,nargs=3)
p.add_argument('--resolved-fixtures',action='store_true')
p.add_argument('--stabilize-seconds',type=float,default=1.)
p.add_argument('--presentation-riser',action='store_true')
p.add_argument('--gui',action='store_true');p.add_argument('--hold-gui',action='store_true');a=p.parse_args()
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from factory.evidence import Evidence,FrameRecorder,save_rgb
e=Evidence(a.output,'independent GR00T warehouse cell');out=Path(a.output)
from isaacsim import SimulationApp
app=SimulationApp({'headless':not a.gui,'renderer':'RaytracedLighting','anti_aliasing':0})
try:
    import numpy as np,omni.usd,carb
    from scipy.spatial.transform import Rotation
    from pxr import Usd,UsdGeom,UsdPhysics,PhysxSchema,Gf
    from isaacsim.core.api import World
    from isaacsim.core.prims import SingleArticulation,SingleRigidPrim
    from isaacsim.core.utils.stage import open_stage,add_reference_to_stage
    from isaacsim.core.utils.viewports import set_camera_view
    from isaacsim.sensors.camera import Camera
    from factory.layout_assets import Assets
    from factory.g1_homie import Homie
    from factory.g1_supply_policy import try_groot
    open_stage('/factory/scenes/factory_v2.usda');stage=omni.usd.get_context().get_stage()
    stage.RemovePrim('/World/Robots');stage.RemovePrim('/World/Products');stage.RemovePrim('/World/SupplyRack')
    root='https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.0/Isaac'
    add_reference_to_stage(root+'/Samples/Groot/Robots/g1_29dof_with_hand_rev_1_0.usd','/World/G1')
    for prim in list(stage.Traverse()):
        if str(prim.GetPath()).startswith('/World/G1'):
            if prim.IsInstanceable():prim.SetInstanceable(False)
            if prim.IsA(UsdPhysics.Joint):PhysxSchema.PhysxJointAPI.Apply(prim).CreateArmatureAttr(.03)
            if prim.HasAPI(UsdPhysics.ArticulationRootAPI):PhysxSchema.PhysxArticulationAPI.Apply(prim).CreateEnabledSelfCollisionsAttr(False)
    # Official task coordinates use a floor around -0.78 m. Map its relative
    # robot/box/bin arrangement into this warehouse (floor z=0, robot yaw=90).
    robot_pos=np.array([-3.85,-.22,.78]);robot_q=np.array([2**-.5,0,0,2**-.5])
    heading=Rotation.from_euler('z',90,degrees=True)
    source=robot_pos+heading.apply([.5785,0,.0707])
    target=robot_pos+heading.apply([-.245,-1.8072,-.2641])
    box_scale=a.box_scale or ((1.,1.,1.) if a.box=='official' else (.3,1.,.6))
    box_height=.2*box_scale[2]
    # Keep the top half of the grip target at the same height for the smaller carton.
    floor_of_box=source[2]-box_height/2
    box_q=(heading*Rotation.from_euler('xyz',[np.pi,0,np.pi])).as_quat()[[3,0,1,2]]
    def scale_reference(path,value):
        xf=UsdGeom.Xformable(stage.GetPrimAtPath(path))
        ops=[op for op in xf.GetOrderedXformOps() if op.GetOpType()==UsdGeom.XformOp.TypeScale]
        (ops[0] if ops else xf.AddScaleOp()).Set(Gf.Vec3f(*value))
    box_asset='/factory/assets/arena_supply/brown_box/brown_box.usd' if a.local_arena_assets else root+'/IsaacLab/Arena/assets/object_library/brown_box/brown_box.usd'
    add_reference_to_stage(box_asset,'/World/Box')
    scale_reference('/World/Box',box_scale)
    bin_asset='/factory/assets/arena_supply/blue_sorting_bin.usd' if a.local_arena_assets else root+'/IsaacLab/Mimic/exhaust_pipe_task/exhaust_pipe_assets/blue_sorting_bin.usd'
    add_reference_to_stage(bin_asset,'/World/Bin')
    scale_reference('/World/Bin',(4,2,1))
    # Official assets author their rigid body below RootNode. Promote it to
    # the referenced root used for tracking; preserve every collision shape.
    for prim in list(stage.Traverse()):
        if str(prim.GetPath()).startswith(('/World/Box/','/World/Bin/')) and prim.HasAPI(UsdPhysics.RigidBodyAPI):
            prim.RemoveAPI(UsdPhysics.RigidBodyAPI)
    art=Assets(stage);steel=art.material('IndependentShelf',(.2,.23,.25),.4,.5)
    if a.resolved_fixtures:
        from pxr import UsdShade
        blue=art.material('ResolvedSupplyBlue',(.025,.19,.48),0.,.65)
        UsdShade.MaterialBindingAPI.Apply(stage.GetPrimAtPath('/World/Bin')).Bind(blue,UsdShade.Tokens.strongerThanDescendants)
    art.box('/World/EasySupply/Shelf',[source[0],source[1],floor_of_box-.02],[.50,.34,.04],steel,True)
    for x in [source[0]-.23,source[0]+.23]:
        art.box('/World/EasySupply/Leg_'+str(x).replace('-','m').replace('.','_'),[x,source[1]+.1,floor_of_box/2],[.035,.035,floor_of_box],steel,True)
    carb.settings.get_settings().set_int('/persistent/physics/numThreads',4)
    world=World(stage_units_in_meters=1,physics_dt=.005,rendering_dt=.005);world.get_physics_context().enable_fabric(True)
    robot=world.scene.add(SingleArticulation('/World/G1',name='g1',position=robot_pos,orientation=robot_q))
    box=world.scene.add(SingleRigidPrim('/World/Box',name='box',position=source,orientation=box_q))
    bin_q=(heading*Rotation.from_euler('z',np.pi)).as_quat()[[3,0,1,2]]
    destination=world.scene.add(SingleRigidPrim('/World/Bin',name='bin',position=target,orientation=bin_q))
    UsdPhysics.RigidBodyAPI(stage.GetPrimAtPath('/World/Bin')).CreateKinematicEnabledAttr(True)
    bin_bounds=UsdGeom.BBoxCache(Usd.TimeCode.Default(),['default','render']).ComputeWorldBound(stage.GetPrimAtPath('/World/Bin')).ComputeAlignedRange()
    bin_bottom=float(bin_bounds.GetMin()[2]);bin_center=(bin_bounds.GetMin()+bin_bounds.GetMax())/2
    if not .05<bin_bottom<1.2:raise ValueError(f'Unexpected bin height: {bin_bottom}')
    art.box('/World/EasyDestination/Table',[bin_center[0],bin_center[1],bin_bottom-.025],[.85,.65,.04],steel,True)
    for dx in [-.36,.36]:
        art.box('/World/EasyDestination/Leg_'+str(dx).replace('-','m').replace('.','_'),
                [bin_center[0]+dx,bin_center[1],(bin_bottom-.045)/2],[.04,.5,bin_bottom-.045],steel,True)
    if a.official_fixtures:
        stage.RemovePrim('/World/EasySupply');stage.RemovePrim('/World/EasyDestination')
        fixture='/World/ArenaSupplyFixtures'
        fixture_asset='/factory/assets/arena_supply/galileo/supply_fixture.usda' if a.local_arena_assets else root+'/IsaacLab/Arena/assets/background_library/galileo_locomanip/galileo_locomanip.usd'
        if a.resolved_fixtures:fixture_asset='/factory/assets/arena_supply/galileo/supply_fixture_stock.usda'
        add_reference_to_stage(fixture_asset,fixture)
        lab=stage.GetPrimAtPath(fixture)
        for child in lab.GetChildren():
            if child.GetName() not in ['TaskAssets','Looks']+(['BackgroundAssets'] if a.local_arena_assets else []):child.SetActive(False)
        xf=UsdGeom.Xformable(lab);xf.ClearXformOpOrder()
        xf.AddTranslateOp().Set(Gf.Vec3d(*(robot_pos+heading.apply([4.420,1.408-.18,-.795]))))
        xf.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Quatd(*robot_q))
        if a.presentation_riser:
            rise=.1-box_height/2
            if rise>0:
                art.box('/World/CartonPresentationRiser',source-[0,0,box_height/2+rise/2],[.13,.04,rise],steel,True)
    head=Camera('/World/G1/head_link/PolicyCamera',resolution=(640,480))
    camera=Camera('/World/IndependentG1Record',resolution=(960,540))
    world.reset();head.initialize();camera.initialize()
    head.set_focal_length(1.5);head.set_horizontal_aperture(2.0955);head.set_clipping_range(.1,5.)
    head.set_local_pose(np.array([.04485,0,.35325]),np.array([.32651,-.62721,.62721,-.32651]),camera_axes='ros')
    camera.set_focal_length(2.4);camera.set_horizontal_aperture(2.8);camera.set_clipping_range(.01,100.)
    set_camera_view(np.array([-5.6,-3.5,2.7]),np.array([-3.,0.,.8]),camera_prim_path=camera.prim_path)
    for _ in range(12):world.render()
    if a.gui:set_camera_view(np.array([-5.6,-3.5,2.7]),np.array([-3.,0.,.8]))
    instruction='Pick up the brown box from the shelf, and place it into the blue bin on the table located at the right of the shelf.'
    config={'box':a.box,'box_scale':box_scale,'box_size_local_m':(np.array(box_scale)*.2).tolist(),
            'source_center':source.tolist(),'destination_root':target.tolist(),'shelf_top':floor_of_box,
            'robot_root':robot_pos.tolist(),'instruction':instruction,'camera_offset':[.04485,0,.35325],
            'traditional_fallback':False,'attachment':False,'episode_resets':True,
            'official_fixtures':a.official_fixtures,'stop_on_success':a.stop_on_success,'local_arena_assets':a.local_arena_assets,'resolved_fixtures':a.resolved_fixtures,
            'pre_policy_stabilize_seconds':a.stabilize_seconds,
            'presentation_riser':a.presentation_riser,
            'scope':'simplified warehouse station; not conveyor handoff or full factory'}
    (out/'condition.json').write_text(json.dumps(config,indent=2));e.event('independent_condition',**config)
    # Persist the easy station itself, independently from the original factory USD.
    stage.GetRootLayer().Export(str(out/'initial_scene.usda'))
    recorder=FrameRecorder();frame=0;tick=0;episode=0;results=[];policy=None
    def advance(seconds,phase):
        global tick,frame
        for _ in range(round(seconds/.005)):
            if not policy.update():raise RuntimeError('Physical G1 fall; learned episode failed')
            world.step(render=tick%10==9);tick+=1
            if tick%10==0:
                recorder.save(camera,out/'frames'/f'{frame:06d}.png');frame+=1
                e.event('independent_observation',episode=episode,phase=phase,video_frame=frame-1,
                        simulation_time_s=world.current_time,object_position=box.get_world_pose()[0].tolist(),
                        object_velocity=box.get_linear_velocity().tolist(),robot_position=robot.get_world_pose()[0].tolist())
    for episode in range(a.episodes):
        robot.set_world_pose(robot_pos,robot_q);robot.set_linear_velocity(np.zeros(3));robot.set_angular_velocity(np.zeros(3))
        box.set_world_pose(source,box_q);box.set_linear_velocity(np.zeros(3));box.set_angular_velocity(np.zeros(3))
        policy=Homie(robot,e.event);stable_steps=0
        e.event('episode_initialized',episode=episode,robot_reset=True,object_reset=True,continuous_factory_run=False)
        start=time.monotonic();first_frame=frame
        hand_ids=[i for i,n in enumerate(robot._articulation_view.body_names) if 'wrist_yaw_link' in n]
        if len(hand_ids)!=2:raise RuntimeError('Expected two measured wrist links')
        def success_gate():
            global stable_steps
            pos=box.get_world_pose()[0];dest=destination.get_world_pose()[0]
            local=heading.inv().apply(pos-dest)
            hands=np.asarray(robot._articulation_view._physics_view.get_link_transforms()[0])[hand_ids,:3]
            nearest=float(np.linalg.norm(hands-pos,axis=1).min());speed=float(np.linalg.norm(box.get_linear_velocity()))
            near=bool(np.all(np.abs(local)<[.26,.13,.15]));stable_steps=stable_steps+1 if near and nearest>.30 and speed<.05 else 0
            e.event('independent_placement_gate',episode=episode,object_position=pos.tolist(),destination_position=dest.tolist(),
                    nearest_wrist_m=nearest,object_speed_m_s=speed,near=near,stable_steps=stable_steps)
            return stable_steps>=25
        try:
            advance(a.stabilize_seconds,'stabilize')
            for _ in range(8):world.render()
            save_rgb(head,out/f'episode_{episode:02d}_policy_initial.png')
            success,reason=try_groot(policy,box,head,advance,e.event,a.actions,episode,out/'policy_inputs',
                instruction=instruction,success_gate=success_gate,workspace=(-5.3,-.8,-2.4,1.2))
        except Exception as exc:success=False;reason=repr(exc)
        save_rgb(camera,out/f'episode_{episode:02d}_final.png')
        row={'episode':episode,'success':success,'reason':reason,'wall_s':time.monotonic()-start,
             'first_frame':first_frame,'end_frame_exclusive':frame,'final_object_position':box.get_world_pose()[0].tolist()}
        results.append(row);e.event('episode_end',**row);(out/'episodes.json').write_text(json.dumps(results,indent=2))
        if success and a.stop_on_success:break
    recorder.flush();successes=sum(r['success'] for r in results)
    e.finish('succeeded' if successes else 'failed',episodes=len(results),successes=successes,success_rate=successes/len(results),
             policy_executed=True,groot_success=bool(successes),temporary_grasp_assist_used=False,traditional_fallback_used=False,
             video_frames=frame,video_fps=20,results=results,factory_production_completed=False,
             limitation='independent easier warehouse station; wrist separation is a release proxy')
    if a.gui and a.hold_gui:
        import omni.timeline
        omni.timeline.get_timeline_interface().pause()
        while app.is_running():app.update();time.sleep(1/60)
except Exception as exc:
    if 'recorder' in locals():recorder.flush()
    e.finish('failed',error=repr(exc),video_frames=locals().get('frame',0),video_fps=20);raise
finally:
    if 'recorder' in locals():recorder.close()
    app.close()
