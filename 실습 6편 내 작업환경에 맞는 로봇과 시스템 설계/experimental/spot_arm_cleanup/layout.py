"""Surveyed service docks; scrap coordinates are scene setup, never model input."""
import math
import numpy as np


def cleanup_layout(name, items, placement='varied', seed=0):
    if name == 'scattered':
        docks = {'A': [-2.3, -4.05, .25], 'B': [-.25, -4.55, -.35],
                 'bin': [1.10, -4.45, .42]}
    elif name == 'straight':
        docks = {'A': [-2., -4.05, 0.], 'B': [-.4, -4.05, 0.],
                 'bin': [1.15 if items == 2 else -.65, -4.05, 0.]}
    else:
        raise ValueError(name)
    def ahead(dock, distance, z):
        x, y, yaw = docks[dock]
        return [x + distance * math.cos(yaw), y + distance * math.sin(yaw), z]
    rng = np.random.default_rng(seed)
    materials = []
    # The keep-part workstation is fixed infrastructure. Do not spawn rigid
    # scrap inside it or inside the vertical gripper clearance around it.
    stand=np.asarray(docks['A'][:2])+[.9,.52]
    rejected=0
    for area in ['A', 'B'][:items]:
        if placement == 'fixed':
            forward, lateral = .86, 0.
        elif placement == 'varied':
            for _ in range(100):
                forward, lateral = rng.uniform(.70, 1.12), rng.uniform(-.23, .23)
                yaw=docks[area][2]
                xy=np.asarray(ahead(area,forward,.052)[:2])+[-lateral*math.sin(yaw),lateral*math.cos(yaw)]
                if np.any(np.abs(xy-stand)>np.array([.15,.125])+.13):break
                rejected+=1
            else:raise ValueError('No non-overlapping floor placement')
        else:
            raise ValueError(placement)
        point = np.asarray(ahead(area, forward, .052))
        yaw = docks[area][2]
        point += [-lateral*math.sin(yaw), lateral*math.cos(yaw), 0.]
        materials.append(point.tolist())
    return {'name': name, 'placement': placement, 'placement_seed': seed,
            'placement_scope': 'floor in surveyed service areas; visibility must be checked from cameras',
            'docks_xy_yaw': docks, 'materials': materials,
            'spawn_overlap_rejections':rejected,
            'bin_center': ahead('bin', .985 if name=='scattered' else .75, .27),
            'bin_approach': [0.,-4.50,0.] if name=='scattered' else None,
            'traffic': 'production and AMR parked during cleanup'}


def navigation_command(position, rotation, dock, precision=False):
    """Surveyed heading and bounded planar speed for the official walking policy."""
    delta = np.asarray(dock[:2]) - position[:2]
    distance = float(np.linalg.norm(delta))
    yaw = math.atan2(rotation[1, 0], rotation[0, 0])
    wrap = lambda angle: math.atan2(math.sin(angle), math.cos(angle))
    dock_error = wrap(dock[2] - yaw)
    # At 0.78 m reach, 0.08 rad heading error contributes another 6 cm
    # lateral error. Combined with 8 cm translation tolerance this exceeded
    # the +/-12 cm pickup corridor and repeated the same approach forever.
    if distance < (.045 if precision else .12) and abs(dock_error) < (.035 if precision else .10):
        return np.zeros(3), True
    heading = dock[2]
    body_delta = rotation.T @ np.r_[delta, 0.]
    velocity = np.clip(1.5 * body_delta[:2], [-.5, -.35], [.50, .35])
    if precision:
        velocity = np.clip(1.5*body_delta[:2], -.35, .35)
    for axis in range(2):
        # This loaded policy can remain in a crouched stand at 0.20 m/s.
        # Use its established walking command; stopping still uses measured
        # distance/heading and the caller's acceleration limiter.
        minimum = .35
        if abs(body_delta[axis]) > (.025 if precision else .07) and abs(velocity[axis]) < minimum:
            velocity[axis] = math.copysign(minimum, body_delta[axis])
    if distance < (.025 if precision else .07):
        velocity[:] = 0.
    return np.r_[velocity, np.clip(1.5 * wrap(heading - yaw), -.35, .35)], False


def scaled_manual_command(desired, scale):
    """Keep nonzero manual gait commands above the loaded policy deadband."""
    result = np.asarray(desired, dtype=float) * scale
    for axis, minimum in enumerate((.35, .35, .20)):
        if 0 < abs(result[axis]) < minimum:
            result[axis] = math.copysign(minimum, result[axis])
    return result
