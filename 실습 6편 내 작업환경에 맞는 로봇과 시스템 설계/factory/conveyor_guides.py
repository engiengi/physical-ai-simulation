"""Passive carton alignment hardware; actual collision/friction, never pose commands."""
import math
import numpy as np
from pxr import UsdGeom,UsdPhysics,UsdShade,PhysxSchema
from scipy.spatial.transform import Rotation
from factory.layout_assets import Assets

FEED_CENTER=(-2.55,-2.,.771307)
# 0.315m belt half-width - 0.0874m carton XY circumradius - 0.02m margin > 0.20m.
FEED_HALF_EXTENT=(.30,.20,.025)

def add_guides(stage,belt_z):
    if stage.GetPrimAtPath('/World/ConveyorGuides'):return
    UsdGeom.Xform.Define(stage,'/World/ConveyorGuides');art=Assets(stage)
    visual=art.material('GuidePolymer',(.42,.46,.49),roughness=.55)
    physics=UsdShade.Material.Define(stage,'/World/Looks/GuideFriction')
    material=UsdPhysics.MaterialAPI.Apply(physics.GetPrim());material.CreateStaticFrictionAttr(.15);material.CreateDynamicFrictionAttr(.10)
    for side in [-1,1]:
        y0=-2.+side*.30;y1=-2.+side*.08;x0=-2.25;x1=-1.43
        for name,xa,xb,ya,yb in [('Funnel',x0,x1,y0,y1),('Straight',x1,-.95,y1,y1)]:
            length=math.hypot(xb-xa,yb-ya);angle=math.degrees(math.atan2(yb-ya,xb-xa))
            prim=art.box(f'/World/ConveyorGuides/{name}_{"North" if side>0 else "South"}',
                [(xa+xb)/2,(ya+yb)/2,belt_z+.02],[length,.01,.04],visual,True,rotation=(0,0,angle))
            UsdShade.MaterialBindingAPI.Apply(prim).Bind(physics,UsdShade.Tokens.weakerThanDescendants,'physics')
            shape=PhysxSchema.PhysxCollisionAPI.Apply(prim);shape.CreateContactOffsetAttr(.001);shape.CreateRestOffsetAttr(0.)

def feed_geometry(product):
    import itertools
    position,q=product.get_world_pose()
    corners=np.array(list(itertools.product([-.08,.08],[-.035,.035],[0,.11])))
    points=position+Rotation.from_quat(q[[1,2,3,0]]).apply(corners)
    return bool(points[:,1].min()>-2.295 and points[:,1].max()<-1.705)
