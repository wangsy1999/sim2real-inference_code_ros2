from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    package = 'hightorque_rl_inference'
    default = Path(get_package_share_directory(package)) / 'policy/mini_pi_rk3588.rknn'
    return LaunchDescription([
        DeclareLaunchArgument('model_path', default_value=str(default)),
        DeclareLaunchArgument('unnamed_order', default_value='reject'),
        DeclareLaunchArgument('cycle_time', default_value='0.4'),
        Node(package=package, executable='mini_pi.py', output='screen',
             parameters=[{key: LaunchConfiguration(key)
                          for key in ('model_path', 'unnamed_order', 'cycle_time')}]),
        Node(package=package, executable='monitor.py', output='screen',
             parameters=[{'mini_pi': True}]),
    ])
