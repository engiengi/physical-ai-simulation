"""Generate a map from actual factory USD collision geometry, explicitly not SLAM."""
import argparse,json,sys
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--output',required=True);a=p.parse_args()
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from factory.evidence import Evidence
e=Evidence(a.output,'factory_usd_occupancy_map')
from isaacsim import SimulationApp
app=SimulationApp({'headless':True})
try:
    import omni.usd,omni.physx,numpy as np
    from PIL import Image
    from isaacsim.core.utils.extensions import enable_extension
    from isaacsim.core.utils.stage import open_stage
    from isaacsim.core.api import World
    enable_extension('isaacsim.asset.gen.omap');app.update()
    from isaacsim.asset.gen.omap.bindings import _omap
    open_stage('/factory/scenes/factory_v2.usda');stage=omni.usd.get_context().get_stage()
    for name in ['G1','Go2','ShippingAMR']:stage.RemovePrim('/World/Robots/'+name)
    stage.RemovePrim('/World/Products')
    world=World(stage_units_in_meters=1.,physics_dt=1/120,rendering_dt=1/60);world.reset()
    for _ in range(3):world.step(render=True)
    gen=_omap.Generator(omni.physx.get_physx_interface(),omni.usd.get_context().get_stage_id())
    gen.update_settings(.05,1.,0.,.5)
    gen.set_transform((0.,-5.,.55),(-12.,-13.,0.),(12.,26.,0.));gen.generate2d()
    free=np.array(gen.get_free_positions());occupied=np.array(gen.get_occupied_positions())
    if len(free)<100 or len(occupied)<100:raise RuntimeError('Occupancy generation did not produce meaningful free and occupied cells')
    points=np.r_[free,occupied];r=.05;lo=points[:,:2].min(axis=0)-r/2;hi=points[:,:2].max(axis=0)+r/2
    size=np.rint((hi-lo)/r).astype(int);grid=np.full((size[1],size[0]),205,np.uint8)
    for pos,value in [(free,254),(occupied,0)]:
        ix=np.floor((pos[:,:2]-lo)/r).astype(int);grid[ix[:,1],ix[:,0]]=value
    target=Path('/factory/maps');target.mkdir(exist_ok=True)
    Image.fromarray(np.flipud(grid)).save(target/'factory_v2.png')
    (target/'factory_v2.yaml').write_text(f'image: factory_v2.png\nresolution: {r}\norigin: [{lo[0]}, {lo[1]}, 0.0]\nnegate: 0\noccupied_thresh: 0.65\nfree_thresh: 0.196\n')
    e.finish('succeeded',source='actual factory_v2 USD collision geometry using official omap generator',slam=False,
             excluded=['G1','Go2','ShippingAMR','movable cartons'],slice_height_m=.55,free_cells=len(free),occupied_cells=len(occupied),
             origin=lo.tolist(),size=size.tolist(),map='/factory/maps/factory_v2.yaml')
except Exception as exc:e.finish('failed',error=repr(exc));raise
finally:app.close()
