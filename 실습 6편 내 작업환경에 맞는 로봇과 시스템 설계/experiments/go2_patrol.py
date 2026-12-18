"""Deploy the official Isaac Lab Go2 RL checkpoint in the warehouse.

Local planner uses simulator localization, explicitly not SLAM. Learned actions drive
12 joints through the official 25/.5 PD gains and a saturated DC motor model.
"""
import argparse,sys,time,json,base64,io,urllib.request
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--steps',type=int,default=1500)
p.add_argument('--restricted-zone',action='store_true')
p.add_argument('--speed',type=float,default=1.6,help='Straight cruise command in m/s; corners slow down')
p.add_argument('--gui',action='store_true',help='Show the local Isaac Sim window')
a=p.parse_args();sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from factory.evidence import Evidence,save_rgb
e=Evidence(a.output,'go2_rl_patrol')
from isaacsim import SimulationApp
app=SimulationApp({'headless':not a.gui,'renderer':'RaytracedLighting'})
try:
    import numpy as np, torch
    from scipy.spatial.transform import Rotation
    from isaacsim.core.api import World
    from isaacsim.core.prims import SingleArticulation
    from isaacsim.core.utils.stage import add_reference_to_stage
    from isaacsim.core.utils.viewports import set_camera_view
    from isaacsim.core.utils.types import ArticulationAction
    from isaacsim.sensors.camera import Camera
    root='https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.0'
    w=World(stage_units_in_meters=1,physics_dt=.005,rendering_dt=.02)
    add_reference_to_stage(root+'/Isaac/Environments/Simple_Warehouse/warehouse.usd','/World/Warehouse')
    add_reference_to_stage(root+'/Isaac/IsaacLab/Robots/Unitree/Go2/go2.usd','/World/Go2')
    robot=w.scene.add(SingleArticulation('/World/Go2',name='go2',position=np.array([3.,0.,.4])))
    for prim in list(w.stage.Traverse()):
        if str(prim.GetPath()).startswith('/World/Go2/') and prim.IsInstanceable():prim.SetInstanceable(False)
    if a.restricted_zone:
        from pxr import UsdGeom,Gf
        from isaacsim.core.api.objects import VisualCuboid
        actor=add_reference_to_stage('https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/5.1/Isaac/People/Characters/F_Business_02/F_Business_02.usd','/World/Person')
        actor_xf=UsdGeom.Xformable(actor);actor_xf.ClearXformOpOrder()
        actor_move=actor_xf.AddTranslateOp();actor_move.Set(Gf.Vec3d(4.5,3.6,0))
        VisualCuboid('/World/RestrictedZone',position=np.array([4.5,2.8,.008]),scale=np.array([1,1,.016]),color=np.array([.6,.1,.05]))
        robot_camera=Camera('/World/Go2Camera',resolution=(512,512))
        alerted=False
    camera=Camera('/World/PatrolCamera',resolution=(960,540))
    w.reset();camera.initialize()
    set_camera_view(np.array([8,-5,4]),np.array([3,1,.3]),camera_prim_path=camera.prim_path)
    if a.gui:set_camera_view(np.array([8,-5,4]),np.array([3,1,.3]))
    if a.restricted_zone:
        robot_camera.initialize();robot_camera.set_focal_length(1.8);robot_camera.set_horizontal_aperture(3.6)
    for _ in range(30):w.render()
    from factory.go2_controller import Go2Patrol
    patrol=Go2Patrol(robot,e.event,cruise_speed=a.speed)
    waypoint=0;fallen=False;initial=robot.get_world_pose()[0].copy();lat=[]
    e.event('policy_loaded',checkpoint='official Isaac-Velocity-Flat-Unitree-Go2-v0',
            joints=robot.dof_names,localization_source='simulator ground truth',
            policy_dt=.02,physics_dt=.005,cruise_command_m_s=a.speed)
    for step in range(a.steps):
        control_start=w.current_time
        for sub in range(4):
            patrol.update();w.step(render=False)
        pos,quat=robot.get_world_pose();rotation=Rotation.from_quat(quat[[1,2,3,0]])
        waypoint=patrol.waypoint;command=patrol.command;last=patrol.last
        lat.append(patrol.inference_ms)
        w.render()
        measured_dt=w.current_time-control_start
        if abs(measured_dt-.02)>1e-6:raise RuntimeError(f'RL control dt mismatch: {measured_dt}')
        if a.restricted_zone:
            # Scripted actor supplies a known zone-entry event, not an AI decision.
            actor_move.Set(Gf.Vec3d(4.5,3.6-min(step/250,1)*.8,0))
            eye=pos+rotation.apply([.2,0,.25]);look=eye+rotation.apply([3,0,.35])
            set_camera_view(eye,look,camera_prim_path=robot_camera.prim_path)
            if step%25==0 and step>30:
                # Ray projection and RGB must use the same current camera pose.
                w.render()
                from PIL import Image
                rgb=robot_camera.get_rgba()[...,:3].astype(np.uint8)
                buf=io.BytesIO();Image.fromarray(rgb).save(buf,format='PNG')
                import hashlib
                image=Path(a.output)/'perception_inputs'/f'person_{step:06d}.png'
                image.parent.mkdir(parents=True,exist_ok=True);image.write_bytes(buf.getvalue())
                req=urllib.request.Request('http://127.0.0.1:18766',data=json.dumps({'image':base64.b64encode(buf.getvalue()).decode()}).encode(),headers={'Content-Type':'application/json'})
                with urllib.request.urlopen(req,timeout=20) as response:detection=json.load(response)
                e.event('person_detection',step=step,image=str(image),sha256=hashlib.sha256(buf.getvalue()).hexdigest(),**detection)
                for person in detection['persons']:
                    box=person['box'];pixel=np.array([[(box[0]+box[2])/2,box[3]]])
                    ray=robot_camera.get_world_points_from_image_coords(pixel,np.array([1.]))[0]-eye
                    if ray[2]>=-.01:continue
                    foot=eye+ray*(-eye[2]/ray[2])
                    inside=4<=foot[0]<=5 and 2.3<=foot[1]<=3.3
                    e.event('zone_observation',step=step,foot_world=foot.tolist(),inside=bool(inside),score=person['score'],localization='camera ray / ground plane + simulator robot pose')
                    if inside and not alerted:
                        shot=Path(a.output)/'alerts'/f'person_{step:06d}.png';save_rgb(robot_camera,shot)
                        alert={'type':'restricted_zone_entry','screenshot':str(shot),'step':step,'position':foot.tolist(),'confidence':person['score']}
                        (Path(a.output)/'alerts.json').write_text(json.dumps([alert],indent=2));e.event('restricted_zone_entry',**alert);alerted=True
        if step%5==0:
            save_rgb(camera,Path(a.output)/'frames'/f'{step//5:06d}.png')
            e.event('rl_control',step=step,sim_time=w.current_time,measured_control_dt=measured_dt,position=pos.tolist(),command=command.tolist(),policy_output=last.tolist(),
                    waypoint=waypoint,torque_source="go2_rl_control events",measured_world_velocity_m_s=robot.get_linear_velocity().tolist())
        fallen=bool(pos[2]<.15 or rotation.inv().apply([0,0,-1])[2]>-.3)
        if fallen or waypoint>=4:break
    e.finish('succeeded' if waypoint>=4 else 'failed',policy_executed=True,waypoints_reached=waypoint,
             fallen=fallen,steps=step+1,initial_position=initial.tolist(),final_position=pos.tolist(),
             inference_mean_ms=float(np.mean(lat)),localization='simulator ground truth; not SLAM',restricted_zone_alert=alerted if a.restricted_zone else None,video_fps=10)
except Exception as exc:
    e.finish('failed',error=repr(exc));raise
finally:app.close()
