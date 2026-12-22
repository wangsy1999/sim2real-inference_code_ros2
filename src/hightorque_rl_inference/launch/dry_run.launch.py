from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description():
    package = 'hightorque_rl_inference'
    return LaunchDescription([
        Node(package=package, executable='hightorque_rl_inference_node',
             output='screen', parameters=[{'dry_run': True}]),
        Node(package=package, executable='monitor.py', output='screen'),
    ])
