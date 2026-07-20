#!/usr/bin/env python3
"""
Launch file for the e2e_image_to_steering package.

Launches the e2e_steering inference node — subscribes to a compressed
camera topic and publishes steering commands as geometry_msgs/Twist.

Usage:
    ros2 launch e2e_image_to_steering e2e_steering.launch.py
    OR
    ros2 launch e2e_image_to_steering e2e_steering.launch.py \
        input_image_topic:=/my_camera/image_raw/compressed \
        output_twist_topic:=/my_robot/cmd_vel \
        model_path:=/path/to/my_model.keras
"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    pkg_share = FindPackageShare("e2e_image_to_steering")

    args = [
        DeclareLaunchArgument(
            "input_image_topic",
            default_value="/image_raw/compressed",
            description="Compressed image topic (sensor_msgs/CompressedImage)",
        ),
        DeclareLaunchArgument(
            "output_twist_topic", default_value="/cmd_vel", description="Steering command topic (geometry_msgs/Twist)"
        ),
        DeclareLaunchArgument(
            "model_path",
            default_value=PathJoinSubstitution([pkg_share, "models", "quarter-size.keras"]),
            description="Filesystem path to the .keras model file",
        ),
    ]

    e2e_steering_node = Node(
        package="e2e_image_to_steering",
        executable="e2e_steering",
        name="e2e_steering",
        output="screen",
        parameters=[
            {
                "input_image_topic": LaunchConfiguration("input_image_topic"),
                "output_twist_topic": LaunchConfiguration("output_twist_topic"),
                "model_path": LaunchConfiguration("model_path"),
            }
        ],
    )

    return LaunchDescription(args + [e2e_steering_node])
