"""Presentation-only standing pose for the official warehouse scenario actor.

No detector inputs or person locations are fabricated. This binds a static
UsdSkel animation to the official mesh instead of displaying its T-pose.
"""
from pxr import Usd, UsdGeom, UsdSkel, Gf


def standing_pose(actor):
    stage=actor.GetStage()
    skeletons=[UsdSkel.Skeleton(p) for p in Usd.PrimRange(actor) if p.IsA(UsdSkel.Skeleton)]
    if len(skeletons)!=1:raise RuntimeError('Expected one official person skeleton')
    sk=skeletons[0];joints=sk.GetJointsAttr().Get();local=sk.GetRestTransformsAttr().Get()
    topology=UsdSkel.Topology(joints);parents=topology.GetParentIndices()
    original=UsdSkel.ConcatJointTransforms(topology,local)
    world=UsdGeom.XformCache().GetLocalToWorldTransform(sk.GetPrim())
    for suffix,angle in [('L_Upperarm',75.),('R_Upperarm',-75.)]:
        i=next(i for i,j in enumerate(joints) if j.split('/')[-1]==suffix)
        current=original[i]*world;pivot=current.ExtractTranslation()
        rotation=Gf.Matrix4d().SetRotate(Gf.Rotation(Gf.Vec3d(0,1,0),angle))
        target=current*Gf.Matrix4d().SetTranslate(-pivot)*rotation*Gf.Matrix4d().SetTranslate(pivot)
        local[i]=target*(original[parents[i]]*world).GetInverse()
    translation,rotation,scale=UsdSkel.DecomposeTransforms(local)
    animation=UsdSkel.Animation.Define(stage,str(actor.GetPath())+'/FactoryStandingPose')
    animation.CreateJointsAttr(joints);animation.CreateTranslationsAttr(translation)
    animation.CreateRotationsAttr(rotation);animation.CreateScalesAttr(scale)
    UsdSkel.BindingAPI.Apply(sk.GetPrim()).CreateAnimationSourceRel().SetTargets([animation.GetPath()])
    return {'method':'official skeleton with static arms-down scenario animation',
            'animation_path':str(animation.GetPath()),'detector_override':False}
