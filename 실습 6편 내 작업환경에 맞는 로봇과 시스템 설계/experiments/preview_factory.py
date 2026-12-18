"""Render the production cell without model servers; no task or training runs."""
import argparse
import json
import sys
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument('--output', required=True)
p.add_argument('--scene-style', choices=['baseline', 'industrial', 'industrial_detail'], default='industrial')
p.add_argument('--gui', action='store_true')
a = p.parse_args()
root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
out = Path(a.output)
out.mkdir(parents=True, exist_ok=False)
from isaacsim import SimulationApp
app = SimulationApp({'headless': not a.gui, 'renderer': 'RaytracedLighting', 'width': 1280, 'height': 720})
try:
    import omni.usd
    import numpy as np
    from PIL import Image
    from isaacsim.core.api import World
    from isaacsim.core.utils.stage import open_stage
    from isaacsim.core.utils.viewports import set_camera_view
    from isaacsim.sensors.camera import Camera
    from factory.industrial_cell import build_cell, enlarge_loading_tote, raise_loading_mount, extend_loading_jaws
    from factory.full_supply import align_loading_to_line, clear_loading_dock
    from factory.scene_dressing import install, physics_signature
    open_stage(str(root/'scenes/factory_v2.usda'))
    stage = omni.usd.get_context().get_stage()
    config = build_cell(stage, (.2, .2, .2))
    enlarge_loading_tote(stage, config)
    raise_loading_mount(stage, config, .12)
    extend_loading_jaws(stage)
    align_loading_to_line(stage, config)
    clear_loading_dock(stage, config)
    before = physics_signature(stage)
    decor = install(stage, a.scene_style)
    after = physics_signature(stage)
    if before != after:
        raise RuntimeError('Task physics changed during scene dressing')
    world = World(physics_dt=.005, rendering_dt=.05)
    camera = Camera('/World/PreviewCamera', resolution=(1280, 720))
    world.reset()
    camera.initialize()
    camera.set_focal_length(2.4)
    camera.set_horizontal_aperture(3.6)
    views = {'overview': ([8., -10., 7.], [0., -1.8, .7]),
             'conveyor': ([2., -5.8, 2.8], [-.3, -1.6, .7])}
    for name, (eye, target) in views.items():
        set_camera_view(np.asarray(eye), np.asarray(target), camera_prim_path=camera.prim_path)
        for _ in range(24):
            world.render()
        rgba = camera.get_rgba()
        if rgba is None or not rgba.size:
            raise RuntimeError('Camera produced no image')
        Image.fromarray(rgba[..., :3]).save(out/(name+'.png'))
    stage.GetRootLayer().Export(str(out/'scene.usda'))
    (out/'summary.json').write_text(json.dumps({'scene_dressing': decor, 'physics_sha256_before': before,
        'physics_sha256_after': after, 'physics_unchanged': before == after, 'views': views}, indent=2))
    print('PREVIEW_COMPLETE', out, flush=True)
    if a.gui:
        while app.is_running():
            world.render()
finally:
    app.close()
