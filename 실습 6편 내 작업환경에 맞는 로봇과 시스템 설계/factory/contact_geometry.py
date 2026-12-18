"""Conservative rejection of spatially impossible cached static contacts.

This does not detect contact or grant a grasp/support. It can only remove a
reported static-environment pair whose bounds are separated in current physics
space. Raw PhysX reports remain available, including sleeping contacts.
"""
import itertools
import numpy as np


def bounds_separation(first, second):
    """Minimum AABB distance; overlapping/touching boxes return zero."""
    a, b = np.asarray(first, dtype=float), np.asarray(second, dtype=float)
    if (a.shape != (2, 3) or b.shape != (2, 3) or not np.isfinite([a, b]).all()
            or np.any(a[0] > a[1]) or np.any(b[0] > b[1])):
        raise ValueError('Invalid collider bounds; cannot rule out contact')
    return float(np.linalg.norm(np.maximum(0., np.maximum(a[0]-b[1], b[0]-a[1]))))


class StaticContactVerifier:
    """Use live rigid-body pose, not a potentially stale USD dynamic transform."""
    def __init__(self, stage, path, emit, margin_m=.03):
        from pxr import Gf, Usd, UsdGeom, UsdPhysics
        self.stage, self.path, self.emit = stage, path, emit
        self.Gf, self.Usd, self.UsdGeom, self.UsdPhysics = Gf, Usd, UsdGeom, UsdPhysics
        self.margin_m = margin_m
        self.body = None
        self.previous = set()
        self.cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(),
                                     [UsdGeom.Tokens.default_, UsdGeom.Tokens.render, UsdGeom.Tokens.proxy])
        root = stage.GetPrimAtPath(path)
        inverse = UsdGeom.Xformable(root).ComputeLocalToWorldTransform(Usd.TimeCode.Default()).GetInverse()
        points = []
        for prim in Usd.PrimRange(root):
            if not prim.HasAPI(UsdPhysics.CollisionAPI):
                continue
            box = self.cache.ComputeWorldBound(prim).ComputeAlignedRange()
            if box.IsEmpty():
                continue
            for xyz in itertools.product(*zip(box.GetMin(), box.GetMax())):
                points.append(list(inverse.Transform(Gf.Vec3d(*xyz))))
        if not points:
            raise ValueError('Cannot verify contacts without product collision geometry')
        # Initial aligned bounds are conservative (possibly larger), never a
        # smaller approximation of the hollow carton shell.
        self.local_points = np.asarray(points)

    def bind(self, body):
        if str(body.prim_path) != self.path:
            raise ValueError('Contact verifier bound to wrong physical body')
        self.body = body

    def static_bounds(self, path):
        prim = self.stage.GetPrimAtPath(path)
        if not prim.IsValid():
            return None
        parent = prim
        while parent.IsValid() and not parent.IsPseudoRoot():
            if parent.HasAPI(self.UsdPhysics.RigidBodyAPI):
                # Dynamic/kinematic body USD poses may lag physics. Leave its
                # original report untouched, rather than guessing its pose.
                return None
            parent = parent.GetParent()
        box = self.cache.ComputeWorldBound(prim).ComputeAlignedRange()
        return None if box.IsEmpty() else [list(box.GetMin()), list(box.GetMax())]

    def check(self, reported):
        if self.body is None:
            raise RuntimeError('Bind live physics body before checking contacts')
        from scipy.spatial.transform import Rotation
        position, quaternion = self.body.get_world_pose()
        points = Rotation.from_quat(np.asarray(quaternion)[[1, 2, 3, 0]]).apply(self.local_points) + position
        current = [points.min(axis=0).tolist(), points.max(axis=0).tolist()]
        self.cache.Clear()
        rejected = []
        for other in reported:
            box = self.static_bounds(other)
            if box is None:
                continue
            gap = bounds_separation(current, box)
            if gap > self.margin_m:
                rejected.append(dict(other=other, separation_m=gap, product_bounds=current,
                                     static_bounds=box, margin_m=self.margin_m))
        keys = {r['other'] for r in rejected}
        for row in rejected:
            if row['other'] not in self.previous:
                self.emit('physx_cached_static_contact_spatially_rejected', object_path=self.path, **row)
        self.previous = keys
        return rejected
