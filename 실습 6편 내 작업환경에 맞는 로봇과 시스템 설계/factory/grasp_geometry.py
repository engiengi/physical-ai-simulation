"""Measured visible hand vertices against the carton OBB, in metres.

This is a geometric proximity upper bound, not a contact-force measurement.
Unlike world AABB overlap it cannot report zero across an empty rotated corner.
"""
import numpy as np
from scipy.spatial.transform import Rotation
from pxr import Usd, UsdGeom

class HandGeometry:
    def __init__(self, stage, robot):
        self.view=robot._articulation_view; self.shapes=[]
        cache=UsdGeom.XformCache(Usd.TimeCode.Default())
        for index,name in enumerate(self.view.body_names):
            if '_hand_' not in name: continue
            root=stage.GetPrimAtPath('/World/FactoryG1/'+name)
            for prim in Usd.PrimRange(root):
                if not prim.IsA(UsdGeom.Mesh): continue
                mesh=UsdGeom.Mesh(prim)
                if mesh.ComputeVisibility()==UsdGeom.Tokens.invisible: continue
                if mesh.ComputePurpose() not in ('default','render'): continue
                points=np.asarray(mesh.GetPointsAttr().Get(),dtype=float)
                if not len(points): continue
                matrix=np.array(cache.ComputeRelativeTransform(prim,root)[0])
                local=points@matrix[:3,:3]+matrix[3,:3]
                self.shapes.append((index,name,local))
        if not self.shapes: raise RuntimeError('No visible hand vertices; cannot validate grasp gap')

    def measure(self, product):
        pos,q=product.get_world_pose(); boxrot=Rotation.from_quat(q[[1,2,3,0]])
        states=self.view._physics_view.get_link_transforms()[0]; result={}
        for side in ('left','right'):
            candidates=[]
            for index,name,local in self.shapes:
                if not name.startswith(side+'_'):continue
                state=states[index];world=state[:3]+Rotation.from_quat(state[3:]).apply(local)
                boxlocal=boxrot.inv().apply(world-pos)
                closest=np.clip(boxlocal,[-.08,-.035,0],[.08,.035,.11])
                distances=np.linalg.norm(boxlocal-closest,axis=1);j=int(np.argmin(distances))
                candidates.append((float(distances[j]),name,world[j],pos+boxrot.apply(closest[j])))
            gap,name,point,target=min(candidates,key=lambda row:row[0])
            result[side]={'gap_m':gap,'link':name,'hand_point':point.tolist(),'box_point':target.tolist()}
            result[side]['palm_gap_m']=min((r[0] for r in candidates if r[1].endswith('palm_link')),default=None)
        return result
