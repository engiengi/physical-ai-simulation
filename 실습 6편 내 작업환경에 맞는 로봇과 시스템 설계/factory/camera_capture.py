"""Capture a current RGB frame without advancing the simulation state."""
import math
import numpy as np


def capture_current_rgb(world, camera, *, flush_passes=4, max_age_s=.025):
    if flush_passes < 1 or not 0 < max_age_s <= .1:
        raise ValueError('Invalid synchronized capture settings')
    before=float(world.current_time)
    for _ in range(flush_passes):
        world.render()
    now=float(world.current_time)
    if abs(now-before)>1e-8:
        raise RuntimeError('Capture advanced physics; state/action alignment is invalid')
    captured=float(camera.get_current_frame()['rendering_time'])
    age=now-captured
    if not math.isfinite(age) or not -.001 <= age <= max_age_s:
        raise RuntimeError(f'Stale camera: image age {age:.6f}s exceeds {max_age_s}s')
    rgba=np.asarray(camera.get_rgba())
    if rgba.ndim!=3 or rgba.shape[2] not in (3,4) or rgba.dtype!=np.uint8:
        raise RuntimeError('Expected uint8 RGB/RGBA camera frame')
    return rgba[...,:3].copy(),dict(image_capture_time_s=captured,simulation_time_s=now,
                                  image_age_s=age,render_flush_passes=flush_passes)
