"""Fixed camera mounts derived from station calibration, never object truth."""
import math


def picking_nest_views(source_position):
    if len(source_position) != 3 or not all(math.isfinite(float(v)) for v in source_position):
        raise ValueError('Expected a finite calibrated station position')
    x, y, z = map(float, source_position)
    # Cover the nest and its surrounding clearance. A target outside this ROI
    # remains unobserved; the commanded spawn/rigid-body pose is not substituted.
    roi = (x-.40, x+.40, y-.32, y+.32)
    return [dict(name='PickingNestRGBD', eye=[x-.25, y-.15, z+2.2],
                 target=[x, y, z+.1], resolution=(640, 480), roi_xy=roi),
            dict(name='PickingNestAuxRGBD', eye=[x-.65, y+.45, z+1.9],
                 target=[x, y, z+.1], resolution=(640, 480), roi_xy=roi)]
