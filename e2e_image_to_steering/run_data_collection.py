#!/usr/bin/env python3
"""
ROS2 Node: data_collection — Image + Steering Data Logger
==========================================================

Saves camera images to disk with the corresponding steering angle encoded
in the filename.  Creates a labelled dataset suitable for training
end-to-end steering models.

Output layout:
    ~/Collected_Data/run_<YYYYMMDD_HHMMSS>/
        <sec>_<nanosec>_<steering_deg>.jpg
        ...

Also tracks accumulated distance via odometry and publishes it as a
std_msgs/Float32.  A configurable time limit stops the node automatically
(default 60 min).
"""

import os
import time
from datetime import datetime

import cv2  # noqa: registers OpenCV flags for cv_bridge
import rclpy
from cv_bridge import CvBridge, CvBridgeError
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rcl_interfaces.msg import FloatingPointRange, ParameterDescriptor
from rclpy.node import Node
from sensor_msgs.msg import Image
from std_msgs.msg import Float32


class DataCollectionNode(Node):
    """
    ROS2 data-collection node.

    ----------------------
    Launch-time parameters (read_only — cannot be changed after launch)
    ----------------------
    * input_image_topic     — camera image topic (Image)
    * input_steering_topic  — steering command topic (Twist)
    * input_odom_topic      — odometry topic (Odometry)
    * output_distance_topic — topic to publish accumulated distance

    ----------------------
    Runtime-settable
    ----------------------
    * time_limit_minutes  (float)  — max collection duration,  range [1, 1440]
    """

    def __init__(self):
        super().__init__("data_collection")

        # ------------------------------------------------------------------
        # 1a. Launch-time parameters (read_only, set via launch file)
        # ------------------------------------------------------------------
        self.declare_parameter(
            "input_image_topic",
            "/camera/image_raw",
            ParameterDescriptor(description="Camera image topic to subscribe to", read_only=True),
        )
        self.declare_parameter(
            "input_steering_topic",
            "/cmd_vel",
            ParameterDescriptor(description="Steering command topic (Twist) to record", read_only=True),
        )
        self.declare_parameter(
            "input_odom_topic",
            "/odom",
            ParameterDescriptor(description="Odometry topic for distance tracking", read_only=True),
        )
        self.declare_parameter(
            "output_distance_topic",
            "/distance_traveled",
            ParameterDescriptor(description="Topic to publish accumulated distance", read_only=True),
        )
        # ------------------------------------------------------------------
        # 1b. Runtime-settable parameters
        # ------------------------------------------------------------------
        self.declare_parameter(
            "time_limit_minutes",
            60.0,
            ParameterDescriptor(
                description="Maximum collection duration in minutes",
                floating_point_range=[FloatingPointRange(from_value=1.0, to_value=1440.0)],
            ),
        )

        # ------------------------------------------------------------------
        # 2. Output directory  ~/Collected_Data/run_<timestamp>
        # ------------------------------------------------------------------
        home = os.path.expanduser("~")
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        self._save_dir = os.path.join(home, "Collected_Data", f"run_{ts}")
        os.makedirs(self._save_dir, exist_ok=True)
        self.get_logger().info(f"Saving collected data to: {self._save_dir}")

        # ------------------------------------------------------------------
        # 3. State
        # ------------------------------------------------------------------
        self._bridge = CvBridge()
        self._latest_steering = 0.0
        self._accumulated_distance = 0.0
        self._prev_odom = None
        self._timer_started = False
        self._start_time = None
        self._image_count = 0

        # ------------------------------------------------------------------
        # 4. ROS2 comms
        # ------------------------------------------------------------------
        self._dist_pub = self.create_publisher(Float32, self.get_parameter("output_distance_topic").value, 1)
        self.create_subscription(Image, self.get_parameter("input_image_topic").value, self._image_cb, 1)
        self.create_subscription(Twist, self.get_parameter("input_steering_topic").value, self._steering_cb, 1)
        self.create_subscription(Odometry, self.get_parameter("input_odom_topic").value, self._odom_cb, 1)

        self.get_logger().info("data_collection node initialised")

    # -----------------------------------------------------------------------
    def _steering_cb(self, msg):
        """Record latest steering command (angular.z in rad/s)."""
        self._latest_steering = msg.angular.z

    # -----------------------------------------------------------------------
    def _image_cb(self, ros_image):
        """
        Save the image with steering angle in the filename.
        Format:  <sec>_<nanosec>_<steering_deg>.jpg
        """
        try:
            cv_image = self._bridge.imgmsg_to_cv2(ros_image, "bgr8")
        except CvBridgeError as e:
            self.get_logger().error(f"CvBridge: {e}")
            return

        steering_deg = int(round(self._latest_steering * 180.0 / 3.14159))
        filename = f"{ros_image.header.stamp.sec}_{ros_image.header.stamp.nanosec:09d}_{steering_deg}.jpg"
        cv2.imwrite(os.path.join(self._save_dir, filename), cv_image)
        self._image_count += 1

        if self._image_count % 50 == 0:
            self.get_logger().info(f"{self._image_count} images saved — latest: {filename}")

    # -----------------------------------------------------------------------
    def _odom_cb(self, msg):
        """Track distance & enforce time limit."""
        if self._prev_odom is not None:
            dx = msg.pose.pose.position.x - self._prev_odom.pose.pose.position.x
            dy = msg.pose.pose.position.y - self._prev_odom.pose.pose.position.y
            dist = (dx * dx + dy * dy) ** 0.5

            if dist > 0.1 and not self._timer_started:
                self._timer_started = True
                self._start_time = time.time()
                self.get_logger().info("Timer started — robot moving")

            if self._timer_started and self._start_time is not None:
                elapsed = (time.time() - self._start_time) / 60.0
                limit = self.get_parameter("time_limit_minutes").value
                if elapsed >= limit:
                    self.get_logger().info(
                        f"Time limit ({limit} min) — {self._accumulated_distance:.1f} m, {self._image_count} images"
                    )
                    rclpy.shutdown()
                    return
                self._accumulated_distance += dist

            dist_msg = Float32(data=self._accumulated_distance)
            self._dist_pub.publish(dist_msg)

        self._prev_odom = msg


# ---------------------------------------------------------------------------
def main(args=None):
    rclpy.init(args=args)
    node = DataCollectionNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().info(
            f"Interrupted — {node._image_count} images, {node._accumulated_distance:.1f} m → {node._save_dir}"
        )
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
