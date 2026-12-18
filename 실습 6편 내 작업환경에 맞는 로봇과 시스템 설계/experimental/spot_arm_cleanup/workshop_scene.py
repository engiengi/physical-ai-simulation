"""Workshop scene dressing and rigid objects, sharing the cleanup robot/controller."""
import numpy as np


def install(stage, world, layout, box, signs):
    from pxr import UsdGeom, UsdPhysics, Gf
    from isaacsim.core.prims import SingleRigidPrim
    objects = []
    for index, (path, name, color) in enumerate([
        ("/World/Material", "hammer", [.85, .12, .08]),
        ("/World/MaterialB", "screwdriver", [.08, .3, .85]),
    ]):
        stage.RemovePrim(path)
        prim = UsdGeom.Xform.Define(stage, path).GetPrim()
        UsdGeom.Xformable(prim).AddTranslateOp().Set(Gf.Vec3d(*layout["materials"][index]))
        UsdPhysics.RigidBodyAPI.Apply(prim)
        UsdPhysics.MassAPI.Apply(prim).CreateMassAttr(.06)
        # Upright practice tools: the 38 mm handle is the accessible grasp region.
        box(path + "/Handle", [0, 0, 0], [.038, .04, .10], color)
        if name == "hammer":
            # Rest the heavy head on the floor and leave the handle clear
            # for a top-down grasp; the head must not block the open jaws.
            box(path + "/Head", [0, 0, -.055], [.11, .045, .025], [.3, .32, .35])
        else:
            box(path + "/Shaft", [0, 0, .06], [.014, .014, .04], [.7, .72, .75])
        objects.append(world.scene.add(SingleRigidPrim(path, name=name)))
        pos = np.asarray(layout["materials"][index])
        signs.label("/World/Signs/Tool" + str(index), name.upper(), pos + [0, -.18, .035], .34, .07)
    centers = {"A": np.asarray(layout["bin_center"]), "B": np.asarray(layout["bin_center"]) + [0, -.9, 0]}
    for name in ("Base", "Front", "Rear", "Left", "Right", "Stand"):
        stage.RemovePrim("/World/Bin" + name)
    stage.RemovePrim("/World/Signs/CleanupBin")
    for key, center in centers.items():
        box("/World/Shelf" + key + "Top", center, [.36, .36, .02], [.2, .45, .7] if key == "A" else [.7, .48, .2])
        box("/World/Shelf" + key + "Stand", center + [0, 0, -.14], [.30, .30, .26], [.25, .27, .3])
        signs.label("/World/Signs/Shelf" + key, "SHELF " + key, center + [0, -.192, -.04], .34, .10)
    return objects, centers
