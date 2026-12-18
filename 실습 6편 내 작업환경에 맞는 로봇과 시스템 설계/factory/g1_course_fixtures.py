"""Optional physical production fixtures; never emit robot policy actions.

A larger rear receiver margin prevents cartons resting on its rim. Low-friction
rails and a retracting stop locate the carton before PI05 observes it. There are
no object transform writes, attachments or grasp/placement task trajectories.
"""
import numpy as np
from pxr import UsdGeom,UsdPhysics,UsdShade,Gf
from factory.layout_assets import Assets


def install(stage,config):
    receiver=np.asarray(config['supply']['receiver']);height=config['source_position'][2]
    def resize(path,position,size):
        for op in UsdGeom.Xformable(stage.GetPrimAtPath(path)).GetOrderedXformOps():
            value=op.Get()
            if op.GetOpType()==UsdGeom.XformOp.TypeTranslate:op.Set(type(value)(*position))
            elif op.GetOpType()==UsdGeom.XformOp.TypeScale:op.Set(type(value)(*size))
    # Front outlet and GR00T target stay fixed. Extend only the rear margin.
    resize('/World/SharedInfeed/Floor',receiver+[-.05,0,-.004],[.60,.80,.008])
    for suffix,sign in [('p1',1),('m1',-1)]:
        resize('/World/SharedInfeed/Side_'+suffix,receiver+[-.05,sign*.395,.025],[.60,.01,.05])
    resize('/World/SharedInfeed/Back',receiver+[-.345,0,.025],[.01,.80,.05])
    art=Assets(stage);blue=art.material('ProductionAlignmentBlue',(.025,.19,.48))
    orange=art.material('ProductionStopOrange',(.9,.38,.02))
    y=-1.992371;half=.108
    material=UsdShade.Material(stage.GetPrimAtPath('/World/Looks/LowFrictionLineGuides'))
    for sign in [-1,1]:
        start=np.array([2.40,-2+sign*.115]);end=np.array([3.08,y+sign*half])
        d=end-start;centre=(start+end)/2
        prim=art.box('/World/ProductionAlignment/Guide_'+('p' if sign>0 else 'm'),
            [*centre,height+.035],[np.linalg.norm(d),.008,.07],blue,True,rotation=(0,0,np.degrees(np.arctan2(d[1],d[0]))))
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(material,UsdShade.Tokens.strongerThanDescendants,'physics')
    stop=[3.36,y,height+.04]
    prim=art.box('/World/ProductionAlignment/Stop',stop,[.02,.27,.08],orange,True)
    UsdPhysics.RigidBodyAPI.Apply(prim).CreateKinematicEnabledAttr(True)
    result={'receiver_rear_extension_m':.10,'target_xy':[3.25,y],'guide_inner_gap_m':.208,
            'receiver_center_x_bounds_m':[-.32,.22],
            'receiver_gate_scope':'centre 3 cm inside floor edge; stable floor contact required, not full-carton containment',
            'stop_position':stop,'stop_stroke_m':.12,'path':str(prim.GetPath()),
            'method':'physical contact rails + PLC retracting stop; unchanged learned policies',
            'object_transform_commands':False,'status':'requires actual experimental verification'}
    config['production_fixtures']=result
    return result
