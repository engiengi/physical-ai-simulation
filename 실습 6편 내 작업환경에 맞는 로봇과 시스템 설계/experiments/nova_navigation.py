"""Run the official ROS2 warehouse scenario unchanged, recording physical poses."""
import argparse, sys, time, json
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--seconds',type=float,default=180);p.add_argument('--asset-version',default='6.0')
p.add_argument('--mapping-2d',action='store_true')
p.add_argument('--gui',action='store_true',help='Show the local Isaac Sim window')
a=p.parse_args();sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from factory.evidence import Evidence, save_rgb
e=Evidence(a.output,'nova_official_navigation_scene')
from isaacsim import SimulationApp
app=SimulationApp({'headless':not a.gui,'renderer':'RaytracedLighting'})
try:
    import numpy as np
    import omni.usd
    from pxr import UsdGeom
    from isaacsim.core.api import World
    from isaacsim.core.utils.extensions import enable_extension
    from isaacsim.core.utils.stage import is_stage_loading
    from isaacsim.core.utils.viewports import set_camera_view
    from isaacsim.sensors.camera import Camera
    enable_extension('isaacsim.ros2.bridge');app.update()
    url=f'https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/{a.asset_version}/Isaac/Samples/ROS2/Scenario/carter_warehouse_navigation.usd'
    omni.usd.get_context().open_stage(url);app.update();app.update()
    while is_stage_loading():app.update()
    stage=omni.usd.get_context().get_stage()
    for prim in list(stage.Traverse()):
        # Same validated workaround as the factory layout, without editing source assets.
        if prim.IsInstanceable() and ('carter' in str(prim.GetPath()).lower()):prim.SetInstanceable(False)
    # Current 6.0 assets contain ComputeTransformTree nodes absent from dev2.
    # Keep the current RTX sensor profile, use the compatible official 5.1 odometry graph.
    if a.asset_version=='6.0':
        stage.GetPrimAtPath('/World/Nova_Carter_ROS/transform_tree_odometry').SetActive(False)
        stage.DefinePrim('/World/Nova_Carter_ROS/compatible_odometry').GetReferences().AddReference(
            'https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/5.1/Isaac/Samples/ROS2/Scenario/carter_warehouse_navigation.usd',
            '/World/Nova_Carter_ROS/transform_tree_odometry')
        from pxr import Sdf
        graph='/World/Nova_Carter_ROS/compatible_odometry/'
        stage.GetPrimAtPath(graph+'isaac_compute_odometry_node').CreateRelationship('inputs:chassisPrim').SetTargets([Sdf.Path('/World/Nova_Carter_ROS/chassis_link')])
        for name in ['tf_tree_base_link_to_chassis','tf_tree_base_link_to_sensors','tf_tree_base_link_to_wheel_base']:
            stage.GetPrimAtPath(graph+name).SetActive(False)
    if a.mapping_2d:
        stage.GetPrimAtPath('/World/Nova_Carter_ROS/ros_lidars/publish_front_3d_lidar_scan').GetAttribute('inputs:fullScan').Set(True)
        stage.GetPrimAtPath('/World/Nova_Carter_ROS/ros_lidars/front_2d_lidar_render_product').GetAttribute('inputs:enabled').Set(True)
    nodes=[]
    for prim in stage.Traverse():
        node_type=prim.GetAttribute('node:type').Get()
        if node_type:
            inputs={str(x.GetName()):str(x.Get()) for x in prim.GetAttributes() if str(x.GetName()).startswith('inputs:')}
            nodes.append({'path':str(prim.GetPath()),'type':node_type,'inputs':inputs})
        if 'ROS2Context' in str(node_type):
            prim.GetAttribute('inputs:useDomainIDEnvVar').Set(True)
            prim.GetAttribute('inputs:domain_id').Set(87)
    (Path(a.output)/'graph_config.json').write_text(json.dumps(nodes,indent=2))
    w=World(stage_units_in_meters=1,physics_dt=1/60,rendering_dt=1/30)
    camera=Camera('/World/FactoryRecordingCamera',resolution=(960,540))
    w.reset();camera.initialize()
    set_camera_view(np.array([-1,-8,6]),np.array([-6,-1,0]),camera_prim_path=camera.prim_path)
    if a.gui:set_camera_view(np.array([-1,-8,6]),np.array([-6,-1,0]))
    # Explicit sensor extrinsics from composed USD; no fabricated localization.
    import rclpy
    from geometry_msgs.msg import TransformStamped
    from tf2_ros import StaticTransformBroadcaster
    rclpy.init();ros_node=rclpy.create_node('factory_sensor_extrinsics')
    broadcaster=StaticTransformBroadcaster(ros_node)
    cache=UsdGeom.XformCache()
    chassis=stage.GetPrimAtPath('/World/Nova_Carter_ROS/chassis_link')
    lidar_name='front_2d_lidar' if a.mapping_2d else 'front_3d_lidar'
    render_node=stage.GetPrimAtPath('/World/Nova_Carter_ROS/ros_lidars/'+lidar_name+'_render_product')
    lidar_paths=render_node.GetRelationship('inputs:cameraPrim').GetTargets()
    candidates=[stage.GetPrimAtPath(path) for path in lidar_paths]
    if not candidates:
        candidates=[prim for prim in stage.Traverse() if 'lidar' in prim.GetName().lower() and prim.IsA(UsdGeom.Camera)]
    (Path(a.output)/'lidar_prims.json').write_text(json.dumps([str(prim.GetPath()) for prim in stage.Traverse() if 'lidar' in str(prim.GetPath()).lower()],indent=2))
    if len(candidates)!=1:raise RuntimeError(f'Lidar frame candidates: {candidates}')
    matrix=cache.GetLocalToWorldTransform(candidates[0])*cache.GetLocalToWorldTransform(chassis).GetInverse()
    t=matrix.ExtractTranslation();q=matrix.ExtractRotationQuat();v=q.GetImaginary()
    tf=TransformStamped();tf.header.frame_id='base_link';tf.child_frame_id=lidar_name
    tf.transform.translation.x=float(t[0]);tf.transform.translation.y=float(t[1]);tf.transform.translation.z=float(t[2])
    tf.transform.rotation.x=float(v[0]);tf.transform.rotation.y=float(v[1]);tf.transform.rotation.z=float(v[2]);tf.transform.rotation.w=float(q.GetReal())
    broadcaster.sendTransform(tf)
    e.event('sensor_extrinsics',translation=list(t),rotation=[*v,q.GetReal()])
    for _ in range(30):w.render()
    prims=[str(x.GetPath()) for x in stage.Traverse() if x.GetAttribute('physics:rigidBodyEnabled').Get()]
    e.event('scene_started',url=url,rigid_bodies=prims,ros_domain=87,
            scope='official prebuilt map navigation; payload integration not yet applied')
    (Path(a.output)/'READY').write_text('scene playing')
    start=time.monotonic();frame=0
    while time.monotonic()-start<a.seconds and not (Path(a.output)/'STOP').exists():
        w.step(render=True)
        rclpy.spin_once(ros_node,timeout_sec=0)
        if frame%6==0:
            save_rgb(camera,Path(a.output)/'frames'/f'{frame//6:06d}.png')
        frame+=1
    e.finish('scene_execution_completed',frames=frame,nav2_success_evaluated_by='nav2_client.py',
             task_success=False,video_fps=5)
except Exception as exc:
    e.finish('failed',error=repr(exc));raise
finally:app.close()
