"""Official slam_toolbox lifecycle launch, with separate survey output topics."""
from launch import LaunchDescription
from launch.actions import GroupAction, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch_ros.actions import SetRemap
from ament_index_python.packages import get_package_share_directory


def generate_launch_description():
    official = get_package_share_directory('slam_toolbox') + '/launch/online_async_launch.py'
    return LaunchDescription([GroupAction([
        SetRemap(src='/map', dst='/survey/map'),
        SetRemap(src='/map_metadata', dst='/survey/map_metadata'),
        IncludeLaunchDescription(PythonLaunchDescriptionSource(official), launch_arguments={
            'slam_params_file': '/factory/configs/slam_warehouse_survey.yaml',
            'use_sim_time': 'true',
        }.items()),
    ])])
