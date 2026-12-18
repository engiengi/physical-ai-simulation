"""Open the saved factory for interactive inspection; no learned policies are started."""
import argparse
import json
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument('--stage', default='/factory/scenes/factory_industrial_loading.usda')
a = p.parse_args()
from isaacsim import SimulationApp
app = SimulationApp({'headless': False, 'renderer': 'RaytracedLighting',
                     'width': 1280, 'height': 720})
try:
    import omni.usd
    import omni.timeline
    import numpy as np
    from isaacsim.core.utils.stage import open_stage, is_stage_loading
    from isaacsim.core.utils.viewports import set_camera_view
    if not open_stage(a.stage):
        raise RuntimeError(f'Could not open {a.stage}')
    while app.is_running() and is_stage_loading():
        app.update()
    omni.timeline.get_timeline_interface().stop()
    if Path(a.stage).name=='factory_industrial_loading.usda':
        set_camera_view(np.array([7.,-7.8,4.4]),np.array([1.,-1.5,.65]))
    elif Path(a.stage).name=='factory_v2.usda':
        set_camera_view(np.array([7.6,-10.4,5.6]),np.array([-.8,-1.2,.6]))
    else:
        set_camera_view(np.array([8., -11., 6.]), np.array([0., -2., .7]))
    for _ in range(30):
        app.update()
    stage = omni.usd.get_context().get_stage()
    result = {'status': 'gui_stage_loaded', 'stage': a.stage,
              'prim_count': sum(1 for _ in stage.Traverse()),
              'policies_running': False, 'timeline_initially_paused': True}
    out = Path('/factory/outputs/gui');out.mkdir(parents=True, exist_ok=True)
    (out/'viewer_status.json').write_text(json.dumps(result, indent=2))
    print(json.dumps(result), flush=True)
    while app.is_running():
        app.update()
finally:
    app.close()
