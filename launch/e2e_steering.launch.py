#!/usr/bin/env python3
"""
Launch file for the e2e_image_to_steering package.

Launches the inference node (e2e_steering) and optionally the data
collection node.  Unlike the old ROS1 version there is no separate "real"
vs "sim" launch — a single file handles both via configurable arguments.

Usage:
    ros2 launch e2e_image_to_steering e2e_steering.launch.py
    ros2 launch e2e_image_to_steering e2e_steering.launch.py enable_data_collection:=true
"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    pkg_share = FindPackageShare("e2e_image_to_steering")

    args = [
        DeclareLaunchArgument("input_image_topic", default_value="/camera/image_raw"),
        DeclareLaunchArgument("output_twist_topic", default_value="/cmd_vel"),
        DeclareLaunchArgument("input_steering_topic", default_value="/cmd_vel"),
        DeclareLaunchArgument("input_odom_topic", default_value="/odom"),
        DeclareLaunchArgument("output_distance_topic", default_value="/distance_traveled"),
        DeclareLaunchArgument(
            "model_path",
            default_value=PathJoinSubstitution([pkg_share, "models", "quarter-size.keras"]),
        ),
        DeclareLaunchArgument("enable_data_collection", default_value="false"),
    ]

    # ── E2E Steering inference node ──────────────────────────────────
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

    # ── Data collection node (optional) ──────────────────────────────
    data_collection_node = Node(
        package="e2e_image_to_steering",
        executable="data_collection",
        name="data_collection",
        output="screen",
        condition=IfCondition(LaunchConfiguration("enable_data_collection")),
        parameters=[
            {
                "input_image_topic": LaunchConfiguration("input_image_topic"),
                "input_steering_topic": LaunchConfiguration("input_steering_topic"),
                "input_odom_topic": LaunchConfiguration("input_odom_topic"),
                "output_distance_topic": LaunchConfiguration("output_distance_topic"),
            }
        ],
    )

    return LaunchDescription(args + [e2e_steering_node, data_collection_node])
