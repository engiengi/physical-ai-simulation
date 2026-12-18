"""Upstream RF2O laser odometry and Nav2 AMCL; separate Go2 frames/topics."""
import json,math,yaml,os
from pathlib import Path
from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description():
    root=Path('/factory')
    config=json.loads(Path(os.environ.get('FACTORY_PATROL_PROFILE','/factory/configs/patrol_calm.json')).read_text())
    calibration_path=os.environ.get('FACTORY_MAP_CALIBRATION','/factory/configs/warehouse_map_calibration.json')
    calibration=json.loads(Path(calibration_path).read_text()) if calibration_path else {}
    import sys
    sys.path.insert(0,str(root))
    from factory.map_frames import world_to_map
    x,y=world_to_map(config['initial_position'],calibration)
    w,qx,qy,qz=config['initial_quaternion_wxyz']
    yaw=math.atan2(2*(w*qz+qx*qy),1-2*(qy*qy+qz*qz))-calibration.get('map_to_world_yaw_rad',0.)
    amcl=yaml.safe_load((root/'configs/nav2_iwhub_long.yaml').read_text())['amcl']['ros__parameters']
    amcl.update(base_frame_id='go2_base_link',odom_frame_id='go2_odom',global_frame_id='map',
                scan_topic='/go2/scan',map_topic='/map',update_min_d=.03,update_min_a=.03,
                alpha1=.05,alpha2=.05,alpha3=.05,alpha4=.05,
                initial_pose={'x':x,'y':y,'z':0.,'yaw':yaw})
    return LaunchDescription([
        Node(package='tf2_ros',executable='static_transform_publisher',name='go2_lidar_mount',
             arguments=['--x','0','--y','0','--z','.6','--roll','0','--pitch','0','--yaw','0',
                        '--frame-id','go2_base_link','--child-frame-id','go2_lidar'],parameters=[{'use_sim_time':True}]),
        Node(package='rf2o_laser_odometry',executable='rf2o_laser_odometry_node',namespace='go2',
             parameters=[{'use_sim_time':True,'laser_scan_topic':'/go2/scan','odom_topic':'/go2/odom',
                          'publish_tf':True,'base_frame_id':'go2_base_link','odom_frame_id':'go2_odom',
                          'init_pose_from_topic':'','freq':30.}],output='screen'),
        Node(package='nav2_amcl',executable='amcl',namespace='go2',name='amcl',parameters=[amcl],
             remappings=[('map','/map'),('/tf','/tf'),('/tf_static','/tf_static')],output='screen'),
        Node(package='nav2_lifecycle_manager',executable='lifecycle_manager',namespace='go2',
             name='localization_manager',parameters=[{'use_sim_time':True,'autostart':True,'node_names':['amcl']}]),
    ])
