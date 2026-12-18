"""Stage 2: official warehouse, five robot assets, real conveyor asset and cameras.

This is layout authoring, not policy evaluation. Five physics updates synchronize the initial scene; no policies are executed.
"""
import argparse
import json
import sys
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("--output", required=True)
args = p.parse_args()
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from factory.evidence import Evidence, save_rgb
evidence = Evidence(args.output, "five_robot_factory_layout")
from isaacsim import SimulationApp
app = SimulationApp({"headless": True, "renderer": "RaytracedLighting", "width": 1280, "height": 720})
try:
    import numpy as np
    from pxr import Usd, UsdGeom, Gf
    from isaacsim.core.api import World
    from isaacsim.core.api.objects import FixedCuboid, VisualCuboid
    from isaacsim.core.prims import SingleArticulation
    from isaacsim.core.utils.stage import add_reference_to_stage
    from isaacsim.core.utils.viewports import set_camera_view
    from isaacsim.robot.manipulators.examples.franka import Franka
    from isaacsim.sensors.camera import Camera

    root = "https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.0"
    world = World(stage_units_in_meters=1.0)
    assets = {}
    add_reference_to_stage(root + "/Isaac/Environments/Simple_Warehouse/warehouse.usd", "/World/Warehouse")

    def asset(name, relative, position):
        url = root + relative
        prim = add_reference_to_stage(url, "/World/" + name)
        xf = UsdGeom.Xformable(prim)
        xf.ClearXformOpOrder()
        xf.AddTranslateOp().Set(Gf.Vec3d(*position))
        # These official robot assets use meters; record actual composed dimensions.
        bb = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"]).ComputeWorldBound(prim).ComputeAlignedRange()
        assets[name] = dict(url=url, prim_path=str(prim.GetPath()), position_m=position,
                            bounds_min=list(bb.GetMin()), bounds_max=list(bb.GetMax()), control_status="not_executed")
        evidence.event("asset_loaded", name=name, **assets[name])
        return prim

    # Only functional stations are added; the warehouse remains an external official reference.
    asset("Conveyor", "/Isaac/Props/Conveyors/ConveyorBelt_A06.usd", [0, -3, 0])
    for name, position, scale, color in [
        ("SupplyTable", [-3, -3, .4], [1.4, .8, .8], [.16, .32, .6]),
        ("InspectionPedestal", [-.3, -4.1, .4], [.55, .55, .8], [.3, .32, .35]),
        ("LoadingPedestal", [2, -4.1, .4], [.55, .55, .8], [.3, .32, .35]),
        ("LoadingTable", [3, -3, .4], [1, .8, .8], [.12, .4, .2]),
    ]:
        world.scene.add(FixedCuboid("/World/Stations/" + name, name=name, position=np.array(position),
                                  scale=np.array(scale), color=np.array(color)))
    robots = {}
    for name, position in [("InspectionFranka", [-.3, -4.1, .8]), ("LoadingFranka", [2, -4.1, .8])]:
        robots[name] = world.scene.add(Franka("/World/" + name, name=name, usd_path=root + "/Isaac/Robots/FrankaRobotics/FrankaPanda/franka.usd", position=np.array(position)))
        assets[name] = dict(prim_path="/World/" + name, model="Franka Panda official Isaac Sim asset", control_status="not_executed")
    for name, path, position in [
        ("G1", "/Isaac/Robots/Unitree/G1/g1.usd", [-4.5, -3, .85]),
        ("Go2", "/Isaac/IsaacLab/Robots/Unitree/Go2/go2.usd", [4, 0, .4]),
        ("NovaCarter", "/Isaac/Robots/NVIDIA/NovaCarter/nova_carter.usd", [4.8, -3, .15]),
    ]:
        asset(name, path, position)
        robots[name] = world.scene.add(SingleArticulation("/World/" + name, name=name))
    for name, pos, color in [("Shipping", [6, 2, .01], [.1, .35, .6]), ("Restricted", [-5, 2, .01], [.65, .1, .05])]:
        world.scene.add(VisualCuboid("/World/Zones/" + name, name=name, position=np.array(pos),
                                    scale=np.array([2, 2, .02]), color=np.array(color)))
    cameras = {}
    for name, eye, target, resolution in [
        ("Overview", [8, -11, 6], [0, -2, .7], (1280, 720)),
        ("InspectionCamera", [0, -3, 2], [0, -3, .8], (512, 512)),
        ("LoadingCamera", [3.2, -5.2, 2], [2.5, -3, .8], (512, 512)),
    ]:
        cam = Camera("/World/Cameras/" + name, resolution=resolution)
        cameras[name] = (cam, eye, target)
    # dev2 renderer misplaces instance prototypes in current production robot assets.
    # Author non-instanceable overrides in our layer, preserving source USDs.
    for prim in list(world.stage.Traverse()):
        if any(str(prim.GetPath()).startswith("/World/" + name + "/") for name in robots):
            if prim.IsInstanceable():
                prim.SetInstanceable(False)
    world.reset()
    for name, robot in robots.items():
        assets[name]["joint_names"] = robot.dof_names
        assets[name]["dof_count"] = robot.num_dof
        if name == "Go2":
            q = np.array([(.1 if "L_hip" in j else -.1) if "hip" in j else
                          (.8 if j.startswith("F") else 1.) if "thigh" in j else -1.5 for j in robot.dof_names])
            robot.set_joint_positions(q)
            robot.set_joints_default_state(positions=q)
    for cam, eye, target in cameras.values():
        cam.initialize()
        cam.set_focal_length(1.8)
        cam.set_horizontal_aperture(2.4)
        cam.set_clipping_range(.01, 100)
        set_camera_view(np.array(eye), np.array(target), camera_prim_path=cam.prim_path)
    set_camera_view(np.array([8, -11, 6]), np.array([0, -2, .7]))
    world.stage.SetDefaultPrim(world.stage.GetPrimAtPath("/World"))
    scene_path = Path("/factory/scenes/factory_robots.usda")
    world.stage.GetRootLayer().Export(str(scene_path))
    for _ in range(5):
        world.step(render=True)
    for _ in range(40):
        world.render()
    for name, (camera, _, _) in cameras.items():
        save_rgb(camera, Path(args.output) / (name + ".png"))
    errors = [str(e) for e in world.stage.GetCompositionErrors()]
    if errors:
        raise RuntimeError(errors)
    (Path(args.output) / "assets.json").write_text(json.dumps(assets, indent=2))
    evidence.finish("passed", scene=str(scene_path), robot_count=len(robots), assets=assets,
                    policies_executed=False, explicit_physics_steps_after_reset=5)
except Exception as exc:
    evidence.finish("failed", error=repr(exc), policies_executed=False)
    raise
finally:
    app.close()
