"""Independent learned PI05 episodes; optionally simplify the cell, never the policy.

Historical capability/adapter experiment. The industrial factory scenario uses
industrial_loading_cell.py, with a parts carton and mandatory real AMR dispatch.

Each episode explicitly resets the robot/object. No scripted approach, attachment,
teleport during an episode, or classical Pick & Place fallback is allowed.
"""
import argparse,json,sys,time,urllib.request
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--output',required=True)
p.add_argument('--profile',choices=['factory','easy'],default='easy')
p.add_argument('--episodes',type=int,default=3);p.add_argument('--steps',type=int,default=400)
p.add_argument('--seed',type=int,default=42,help='Explicit PI05 sampling seed; increments per episode')
p.add_argument('--stop-on-success',action='store_true',help='Retry learned episodes up to the budget and stop at the first measured success')
p.add_argument('--reference-profile',choices=['spatial','object'],default='spatial',help='Use the measured frame/camera of the corresponding official task')
p.add_argument('--libero-assets',action='store_true',help='Use exported official packaged product and basket in the independent object-profile cell')
p.add_argument('--libero-uv-corrected',action='store_true',help='Use the separately exported USD UV convention matching MuJoCo texture upload')
p.add_argument('--official-initial-pose',action='store_true',help='Initialize from the measured successful LIBERO episode posture instead of the generic Panda reset posture')
p.add_argument('--gui',action='store_true');p.add_argument('--hold-gui',action='store_true');a=p.parse_args()
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from factory.evidence import Evidence,FrameRecorder,save_rgb
with urllib.request.urlopen('http://127.0.0.1:18765/health',timeout=5) as response:server_health=json.load(response)
if server_health.get('image_convention')!='isaac_top_left_to_libero_opengl_v1':
    raise RuntimeError('Use the current PI05 server with audited LIBERO image conversion')
if server_health.get('seed_control')!='per_episode_torch_numpy_v1':
    raise RuntimeError('Restart the PI05 server with per-episode seed recording before this trial')
e=Evidence(a.output,'independent learned PI05 carton placement');out=Path(a.output)
from isaacsim import SimulationApp
app=SimulationApp({'headless':not a.gui,'renderer':'RaytracedLighting','anti_aliasing':0})
try:
    import numpy as np,omni.usd,carb
    from pxr import UsdPhysics,UsdShade,PhysxSchema
    from isaacsim.core.api import World
    from isaacsim.core.prims import SingleRigidPrim
    from isaacsim.core.utils.stage import open_stage
    from isaacsim.core.utils.stage import add_reference_to_stage
    from isaacsim.core.utils.types import ArticulationAction
    from isaacsim.core.utils.viewports import set_camera_view
    from isaacsim.robot.manipulators.examples.franka import Franka
    from isaacsim.sensors.camera import Camera
    from factory.layout_assets import Assets
    from factory.pi05_frames import LiberoFrames
    from factory.vla_loading import try_pi05
    open_stage('/factory/scenes/factory_v2.usda');stage=omni.usd.get_context().get_stage()
    for name in ['G1','Go2','InspectionFranka']:
        stage.RemovePrim('/World/Robots/'+name)
    stage.RemovePrim('/World/Products')
    if a.profile=='easy':stage.RemovePrim('/World/Robots/ShippingAMR')
    for prim in list(stage.Traverse()):
        if '/LoadingFranka/' in str(prim.GetPath()) and prim.IsInstanceable():prim.SetInstanceable(False)
    carb.settings.get_settings().set_int('/persistent/physics/numThreads',4)
    world=World(stage_units_in_meters=1,physics_dt=.005,rendering_dt=.005)
    world.get_physics_context().enable_fabric(True)
    belt_z=json.loads(Path('/factory/configs/factory_v2.json').read_text())['conveyor']['surface_height_m']
    art=Assets(stage)
    size=(.06,.05,.06) if a.profile=='easy' else (.16,.07,.11)
    source=[1.96,-2.17,belt_z+.004] if a.profile=='easy' else [2.,-2.,belt_z+.004]
    target=[2.25,-2.17,belt_z+.045] if a.profile=='easy' else [2.45,-3.18,.2725]
    half=[.075,.055,.025] if a.profile=='easy' else [.10,.10,.035]
    if a.reference_profile=='object':
        if a.profile!='easy':raise ValueError('Object-profile adaptation is independent only')
        source=[2.102649,-2.073928,belt_z+.025]
        target=[1.732727,-2.128781,belt_z+.026]
        half=[.055,.055,.055]
    if a.libero_assets:
        if a.reference_profile!='object':raise ValueError('LIBERO assets require object profile')
        suffix='_uv' if a.libero_uv_corrected else ''
        add_reference_to_stage('/factory/assets/libero/cream_cheese'+suffix+'.usda','/World/Products/vla_carton')
        add_reference_to_stage('/factory/assets/libero/basket'+suffix+'.usda','/World/EasyBasket')
        from pxr import UsdGeom,Gf
        UsdGeom.XformCommonAPI(stage.GetPrimAtPath('/World/Products/vla_carton')).SetTranslate(Gf.Vec3d(*source))
        UsdGeom.XformCommonAPI(stage.GetPrimAtPath('/World/EasyBasket')).SetTranslate(Gf.Vec3d(target[0],target[1],belt_z))
        UsdGeom.XformCommonAPI(stage.GetPrimAtPath('/World/EasyBasket')).SetRotate(Gf.Vec3f(0,0,90))
    elif a.profile=='easy':
        mat=art.material('IndependentBlueBasket',(.03,.14,.55))
        art.box('/World/EasyBasket/Bottom',[target[0],target[1],target[2]-.02],[.22,.18,.04],mat,True)
        for axis in [0,1]:
            for sign in [-1,1]:
                pos=target.copy();pos[axis]+=sign*(.115 if axis==0 else .095);pos[2]+=.035
                dimensions=[.01,.20,.07] if axis==0 else [.24,.01,.07]
                art.box(f'/World/EasyBasket/Wall_{axis}_{"p" if sign>0 else "m"}',pos,dimensions,mat,True)
    if not a.libero_assets:art.carton('vla_carton',source,'normal',size=size)
    material=UsdShade.Material.Define(stage,'/World/Looks/IndependentGraspFriction')
    api=UsdPhysics.MaterialAPI.Apply(material.GetPrim());api.CreateStaticFrictionAttr(1.2);api.CreateDynamicFrictionAttr(1.)
    for prim in stage.Traverse():
        if any(s in str(prim.GetPath()) for s in ['/Products/vla_carton','/panda_leftfinger/','/panda_rightfinger/']) and prim.HasAPI(UsdPhysics.CollisionAPI):
            UsdShade.MaterialBindingAPI.Apply(prim).Bind(material,UsdShade.Tokens.weakerThanDescendants,'physics')
            shape=PhysxSchema.PhysxCollisionAPI.Apply(prim);shape.CreateContactOffsetAttr(.001);shape.CreateRestOffsetAttr(0.)
    arm=world.scene.add(Franka('/World/Robots/LoadingFranka',name='loading_franka'))
    if a.reference_profile=='object':
        base,orientation=arm.get_world_pose();old_height=float(base[2]);base[2]=belt_z
        arm.set_world_pose(base,orientation)
        pedestal=art.material('IndependentPedestal',(.25,.27,.29),.5,.5)
        art.box('/World/IndependentPedestalExtension',[base[0],base[1],(old_height+base[2])/2],
                [.20,.20,float(base[2]-old_height)],pedestal,True)
    product=world.scene.add(SingleRigidPrim('/World/Products/vla_carton',name='vla_carton'))
    record=Camera('/World/IndependentRecord',resolution=(960,540))
    external=Camera('/World/IndependentPolicyExternal',resolution=(256,256))
    wrist=Camera('/World/Robots/LoadingFranka/panda_hand/IndependentWrist',resolution=(256,256))
    world.reset()
    for cam in [record,external,wrist]:cam.initialize();cam.set_focal_length(2.4);cam.set_clipping_range(.01,100.)
    record.set_horizontal_aperture(2.8)
    set_camera_view(np.array([3.5,-3.7,2.]),np.array([2.15,-2.25,.85]),camera_prim_path=record.prim_path)
    mapping=LiberoFrames(*arm.get_world_pose(),profile=a.reference_profile);external.set_world_pose(*mapping.external_camera_pose(),camera_axes='usd')
    external.set_horizontal_aperture(2*2.4*np.tan(np.deg2rad(45/2)))
    wrist.set_horizontal_aperture(2*2.4*np.tan(np.deg2rad(75/2)))
    wrist.set_local_pose(np.array([.05,0,0]),np.array([0,2**-.5,2**-.5,0]),camera_axes='usd')
    for _ in range(12):world.render()
    if a.gui:set_camera_view(np.array([3.5,-3.7,2.]),np.array([2.15,-2.25,.85]))
    initial_q=np.array([0,np.pi/16,0,-np.pi/2-np.pi/3,0,np.pi-.2,np.pi/4,.04,.04])
    if a.official_initial_pose:
        if a.reference_profile!='object':raise ValueError('Measured initial pose belongs to the object task')
        initial=json.loads(Path('/factory/configs/pi05_libero_object_initial.json').read_text())
        initial_q=np.array(initial['arm_q']+np.abs(initial['gripper_qpos']).tolist())
    instruction='Pick up the small brown cardboard box and place it in the blue basket.' if a.profile=='easy' else 'Pick up the small cardboard box from the conveyor and place it on the mobile robot cargo tray.'
    if a.libero_assets:instruction='pick up the cream cheese and place it in the basket'
    config={'profile':a.profile,'source_position':source,'target_position':target,'carton_size':None if a.libero_assets else size,
            'product_asset':('assets/libero/cream_cheese'+('_uv' if a.libero_uv_corrected else '')+'.usda') if a.libero_assets else 'procedural cardboard carton',
            'texture_uv_corrected':a.libero_uv_corrected,
            'server':server_health,'robot_base_world':arm.get_world_pose()[0].tolist(),
            'reference_profile':a.reference_profile,'libero_assets':a.libero_assets,
            'official_initial_pose':a.official_initial_pose,
            'initial_joints':initial_q.tolist(),'instruction':instruction,'episode_resets':True,
            'state_action_contract':'LIBERO rigid frame mapping / actual Panda hand','traditional_task_fallback':False,
            'policy_rng':'torch/numpy explicit per-episode seed; action queue reset per episode',
            'first_seed':a.seed,'stop_on_success':a.stop_on_success,
            'easy_condition':('official packaged product/basket, measured object-task mount/camera, belt-level base' if a.libero_assets else 'smaller carton, closer source, adjacent same-height basket') if a.profile=='easy' else None}
    (out/'condition.json').write_text(json.dumps(config,indent=2));e.event('independent_condition',**config)
    stage.GetRootLayer().Export(str(out/'initial_scene.usda'))
    recorder=FrameRecorder();frame=0;tick=0;episode=0;results=[]
    def advance(seconds,phase):
        global tick,frame
        for _ in range(round(seconds/.005)):
            world.step(render=tick%10==9);tick+=1
            if tick%10==0:
                recorder.save(record,out/'frames'/f'{frame:06d}.png');frame+=1
                e.event('independent_observation',episode=episode,phase=phase,video_frame=frame-1,
                        simulation_time_s=world.current_time,object_position=product.get_world_pose()[0].tolist(),
                        object_velocity=product.get_linear_velocity().tolist(),joints=arm.get_joint_positions().tolist())
    for episode in range(a.episodes):
        # Episode initialization is explicit; no resets are performed by try_pi05.
        arm.set_joint_positions(initial_q);arm.set_joint_velocities(np.zeros(9));arm.apply_action(ArticulationAction(joint_positions=initial_q))
        object_q=np.array([2**-.5,0,0,2**-.5]) if a.libero_assets else np.array([1.,0,0,0])
        product.set_world_pose(np.array(source),object_q);product.set_linear_velocity(np.zeros(3));product.set_angular_velocity(np.zeros(3))
        start=time.monotonic();first_frame=frame
        e.event('episode_initialized',episode=episode,source=source,robot_reset=True,object_reset=True,continuous_factory_run=False)
        advance(1.,'episode_settle')
        for _ in range(8):world.render()
        save_rgb(external,out/f'episode_{episode:02d}_policy_initial.png')
        try:
            success,reason=try_pi05(arm,product,{'image':external,'image2':wrist},advance,e.event,
                 a.steps,episode,out/'policy_inputs',cargo_center=target,cargo_half_extent=half,instruction=instruction,reference_profile=a.reference_profile,seed=a.seed+episode)
        except Exception as exc:success=False;reason=repr(exc)
        save_rgb(record,out/f'episode_{episode:02d}_final.png')
        result={'episode':episode,'seed':a.seed+episode,'success':success,'reason':reason,'wall_s':time.monotonic()-start,
                'first_frame':first_frame,'end_frame_exclusive':frame,'final_object_position':product.get_world_pose()[0].tolist()}
        results.append(result);e.event('episode_end',**result)
        (out/'episodes.json').write_text(json.dumps(results,indent=2))
        if success and a.stop_on_success:break
    recorder.flush()
    successes=sum(r['success'] for r in results)
    e.finish('succeeded' if successes else 'failed',policy='actual PI05 LIBERO',profile=a.profile,
             episodes=len(results),successes=successes,success_rate=successes/len(results),results=results,
             policy_executed=True,traditional_fallback_used=False,object_attached=False,
             episode_initialization_resets=True,factory_production_completed=False,
             stop_on_success=a.stop_on_success,maximum_episodes=a.episodes,
             sampling_design='bounded retries until first success; not a success-rate benchmark' if a.stop_on_success else 'fixed episode budget',
             video_frames=frame,video_fps=20)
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
