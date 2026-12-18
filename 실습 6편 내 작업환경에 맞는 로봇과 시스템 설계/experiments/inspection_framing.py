"""Inspect actual optical occlusion before rerunning the learned production flow.

Restores an observed product pose for camera setup only. No policy execution or
production success is claimed. Source evidence is preserved.
"""
import argparse,json,sys
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--source',required=True);p.add_argument('--output',required=True);a=p.parse_args()
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
source=Path(a.source);out=Path(a.output)
if out.exists():raise RuntimeError('Preserve existing outputs')
out.mkdir(parents=True)
from isaacsim import SimulationApp
app=SimulationApp({'headless':True,'renderer':'RaytracedLighting','anti_aliasing':0})
try:
    import numpy as np,omni.usd
    from pxr import UsdGeom,Gf
    from isaacsim.core.api import World
    from isaacsim.core.utils.stage import open_stage
    from isaacsim.core.utils.viewports import set_camera_view
    from isaacsim.sensors.camera import Camera
    from factory.evidence import save_rgb
    events=[json.loads(x) for x in (source/'events.jsonl').read_text().splitlines()]
    obs=next(x for x in reversed(events) if x['event']=='industrial_observation')
    open_stage(str(source/'initial_scene.usda'));stage=omni.usd.get_context().get_stage()
    prim=stage.GetPrimAtPath('/World/Products/industrial_carton_000')
    for op in UsdGeom.Xformable(prim).GetOrderedXformOps():
        if op.GetOpType()==UsdGeom.XformOp.TypeTranslate:op.Set(Gf.Vec3d(*obs['object_position']))
        if op.GetOpType()==UsdGeom.XformOp.TypeOrient:op.Set(Gf.Quatd(*obs['object_quaternion']))
    camera=Camera('/World/InspectionFramingVerification',resolution=(1024,768))
    world=World(stage_units_in_meters=1);world.reset();camera.initialize()
    camera.set_focal_length(2.8);camera.set_horizontal_aperture(2.8);camera.set_clipping_range(.01,100.)
    centre=np.asarray(obs['object_position']);rows=[]
    for name,offset in [('side_front',[.4,-.5,.35]),('side_rear',[.4,.5,.35]),('front_low',[0,-.65,.35])]:
        eye=centre+offset;set_camera_view(eye,centre,camera_prim_path=camera.prim_path)
        for _ in range(12):world.render()
        save_rgb(camera,out/(name+'.png'));rows.append({'name':name,'eye':eye.tolist(),'look':centre.tolist()})
    (out/'framing.json').write_text(json.dumps({'source':a.source,'observed_pose_event':obs['event_sequence'],
        'purpose':'optical framing only; object pose explicitly restored from recorded observation',
        'policy_executed':False,'factory_production_completed':False,'views':rows},indent=2))
finally:app.close()
