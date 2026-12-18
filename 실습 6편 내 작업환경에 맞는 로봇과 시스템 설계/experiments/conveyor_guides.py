"""Validate physical alignment of off-center cartons before inspection."""
import argparse,sys,json
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--output',required=True);a=p.parse_args()
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from factory.evidence import Evidence,save_rgb
e=Evidence(a.output,'passive_conveyor_alignment')
from isaacsim import SimulationApp
app=SimulationApp({'headless':True,'renderer':'RaytracedLighting','anti_aliasing':0})
try:
    import numpy as np,omni.usd
    from pxr import UsdGeom,PhysxSchema,Gf
    from isaacsim.core.api import World
    from isaacsim.core.prims import SingleRigidPrim
    from isaacsim.core.utils.stage import open_stage
    from isaacsim.core.utils.viewports import set_camera_view
    from isaacsim.sensors.camera import Camera
    from factory.layout_assets import Assets
    from factory.conveyor_guides import add_guides
    open_stage('/factory/scenes/factory_v2.usda');stage=omni.usd.get_context().get_stage()
    config=json.loads(Path('/factory/configs/factory_v2.json').read_text());z=config['conveyor']['surface_height_m']
    add_guides(stage,z);stage.GetRootLayer().Export('/factory/scenes/factory_guided.usda')
    stage.RemovePrim('/World/Robots');stage.RemovePrim('/World/Products');art=Assets(stage)
    for name,x,y,yaw in [('offset_north',-2.65,-1.847,0.),('offset_south',-2.93,-2.16,8.)]:
        prim=art.carton(name,[x,y,z+.003],'normal');UsdGeom.Xformable(prim).AddRotateZOp().Set(yaw)
    world=World(stage_units_in_meters=1.,physics_dt=1/120,rendering_dt=1/120)
    objects=[world.scene.add(SingleRigidPrim('/World/Products/'+name,name=name)) for name in ['offset_north','offset_south']]
    camera=Camera('/World/GuideRecord',resolution=(1280,720));world.reset();camera.initialize()
    set_camera_view(np.array([-.8,-4.3,2.3]),np.array([-1.8,-2.,.8]),camera_prim_path=camera.prim_path)
    for _ in range(30):world.step(render=True)
    initial={o.name:o.get_world_pose()[0].tolist() for o in objects}
    surfaces=[PhysxSchema.PhysxSurfaceVelocityAPI(stage.GetPrimAtPath(path)) for path in config['conveyor']['contact_paths']]
    def belt(speed):
        for surface in surfaces:surface.GetSurfaceVelocityAttr().Set(Gf.Vec3f(speed,0,0))
    frame=0;belt(.15)
    for step in range(2400):
        world.step(render=step%4==3)
        if step%12==11:
            save_rgb(camera,Path(a.output)/'frames'/f'{frame:06d}.png');frame+=1
            e.event('guide_observation',sim_time=world.current_time,objects={o.name:o.get_world_pose()[0].tolist() for o in objects})
        if min(o.get_world_pose()[0][0] for o in objects)>-1.1:break
    belt(0.)
    for step in range(120):
        world.step(render=step%4==3)
        if step%12==11:save_rgb(camera,Path(a.output)/'frames'/f'{frame:06d}.png');frame+=1
    final={o.name:{'position':o.get_world_pose()[0].tolist(),'speed':float(np.linalg.norm(o.get_linear_velocity()))} for o in objects}
    success=all(r['position'][0]>-1.15 and abs(r['position'][1]+2)<.05 and abs(r['position'][2]-z)<.025 and r['speed']<.03 for r in final.values())
    e.finish('succeeded' if success else 'failed',initial=initial,final=final,video_frames=frame,video_fps=10,
             object_teleported=False,control='traditional belt friction + passive collision guides',learned_policy_executed=False)
except Exception as exc:e.finish('failed',error=repr(exc));raise
finally:app.close()
