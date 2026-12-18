"""Depth-based inventory in calibrated service surfaces, without object truth.

Connected components are proposals, not semantic labels. ER2 still chooses the
object and its pixel. Unknown/occluded coverage cannot certify an empty surface.
"""
import cv2
import numpy as np


def surface_inventory(depth, intrinsics, camera_position, camera_rotation,
                      surface_position, surface_rotation, bounds, min_pixels=20):
    depth = np.asarray(depth)
    k = np.asarray(intrinsics)
    yy, xx = np.indices(depth.shape)
    valid = np.isfinite(depth) & (depth > .05) & (depth < 3.)
    z = np.where(valid, depth, 0.)
    rays = np.stack([(xx-k[0, 2])*z/k[0, 0], (yy-k[1, 2])*z/k[1, 1], z], axis=-1)
    world = rays @ np.asarray(camera_rotation).T + camera_position
    local = (world-surface_position) @ np.asarray(surface_rotation)
    (xmin, xmax), (ymin, ymax) = bounds
    inside = valid & (local[..., 0] > xmin) & (local[..., 0] < xmax)
    inside &= (local[..., 1] > ymin) & (local[..., 1] < ymax)
    # Segment the whole raised silhouette before height filtering. Clipping at
    # .18 first turns table legs or the robot's arm into spurious small scraps.
    mask = inside & (local[..., 2] > .018)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    candidates = []
    for label in range(1, count):
        x, y, w, h, area = stats[label]
        if area < min_pixels:
            continue
        rows, cols = np.where(labels == label)
        points = local[rows, cols]
        if np.percentile(points[:, 2], 95) > .18:
            continue
        size = np.percentile(points, 95, axis=0)-np.percentile(points, 5, axis=0)
        if max(size[:2]) > .25 or max(size[:2]) < .012:
            continue
        # Select an actual top-surface pixel, never a bbox's empty center.
        top = points[:, 2] >= np.percentile(points[:, 2], 80)
        center = np.median(points[top, :2], axis=0)
        score = np.linalg.norm(points[:, :2]-center, axis=1)
        score[~top] = np.inf
        idx = int(np.argmin(score)); py, px = int(rows[idx]), int(cols[idx])
        candidates.append(dict(point_yx=[round(py/(depth.shape[0]-1)*1000, 2),
                                         round(px/(depth.shape[1]-1)*1000, 2)],
                               bbox_xywh=[int(x), int(y), int(w), int(h)], pixels=int(area),
                               height_m=float(np.percentile(points[:, 2], 95))))
    # Coverage: calibrated 8x6 interior grid. A ray must hit the surface or a
    # low object. High occluders, outside-view pixels and absent depth are unknown.
    gx, gy = np.meshgrid(np.linspace(xmin+.01, xmax-.01, 8),
                         np.linspace(ymin+.01, ymax-.01, 6))
    grid = np.stack([gx, gy, np.zeros_like(gx)], axis=-1).reshape(-1, 3)
    grid_world = grid @ np.asarray(surface_rotation).T + surface_position
    grid_cam = (grid_world-camera_position) @ np.asarray(camera_rotation)
    front = grid_cam[:, 2] > .05
    uv = grid_cam[:, :2]/np.maximum(grid_cam[:, 2:3], .001)
    uv = np.rint(uv * [k[0, 0], k[1, 1]] + [k[0, 2], k[1, 2]]).astype(int)
    visible = front & (uv[:, 0] >= 0) & (uv[:, 0] < depth.shape[1])
    visible &= (uv[:, 1] >= 0) & (uv[:, 1] < depth.shape[0])
    known = np.zeros(len(grid), dtype=bool)
    ids = np.flatnonzero(visible)
    px, py = uv[ids, 0], uv[ids, 1]
    known[ids] = valid[py, px] & (local[py, px, 2] > -.025) & (local[py, px, 2] < .18)
    coverage = float(known.mean())
    return dict(source='current RGB-D above calibrated support surface',
                candidates=candidates, coverage=coverage,
                empty_observed=bool(not candidates and coverage >= .70))


def empty_grasp(joint_rad, contact_forces):
    """Only a fully closed jaw with no contact proves an empty lift.

    Partially closed jaws can still be holding a thin/soft object. Contacts on
    the tray alone cannot prove a successful grasp; use this after lifting.
    """
    forces = np.asarray(contact_forces, dtype=float)
    return bool(np.isfinite(joint_rad) and joint_rad > -.08
                and np.isfinite(forces).all() and np.linalg.norm(forces) < 1.)


def departure_error(inventory):
    if inventory['candidates']:
        return 'RGB-D still shows raised objects in this floor area. Inspect the candidates and collect remaining scrap before leaving.'
    if not inventory['empty_observed']:
        return 'Floor clearance is unverified because the current depth view is incomplete. Reobserve before leaving.'
    return None
