#!/usr/bin/env python3
"""
ROS2 Node: e2e_steering — End-to-End Image to Steering Inference
=================================================================

Subscribes to a camera topic, runs inference with a pre-trained Keras3
model (PyTorch backend), and publishes the resulting steering command as
a geometry_msgs/Twist message.

Pipeline:
    1. Convert sensor_msgs/Image → OpenCV BGR (cv_bridge)
    2. Crop top 300 px (sky/horizon removal → 640×180 road-only view)
    3. Normalize pixels:  (pixel / 255) - 0.5   →  [-0.5, 0.5]
    4. Keras model prediction → raw steering angle
    5. Exponential Moving Average smoothing (α = 0.2)
    6. Scale by steering_gain, set linear_speed
    7. Publish geometry_msgs/Twist
"""

import collections

import cv2  # noqa: registers OpenCV flags for cv_bridge
import keras
import numpy as np
import rclpy
from cv_bridge import CvBridge, CvBridgeError
from geometry_msgs.msg import Twist
from rcl_interfaces.msg import ParameterDescriptor, SetParametersResult, FloatingPointRange
from rclpy.node import Node
from sensor_msgs.msg import Image


# ---------------------------------------------------------------------------
# Custom Keras layer — baked into the saved model; needed at load time
# ---------------------------------------------------------------------------
class NormalizationLayer(keras.layers.Layer):
    """Normalise [0,255] pixels to [-0.5, 0.5] — matches training."""

    def call(self, inputs):
        return inputs / 255 - 0.5


# ---------------------------------------------------------------------------
# Smoothing helpers — reduce prediction jitter between frames
# ---------------------------------------------------------------------------
class MovingAverage:
    """Simple windowed average.  Larger window → smoother but laggier."""

    def __init__(self, window_size=10):
        self.value = collections.deque(maxlen=window_size)

    def smooth(self, new_value):
        self.value.append(new_value)
        return sum(self.value) / len(self.value)


class ExponentialMovingAverage:
    """
    EMA:  α × new + (1 − α) × prev.
    α = 0.2 → 20 % new, 80 % history.
    Only stores one number (previous smoothed value).
    """

    def __init__(self, alpha=0.2):
        self.alpha = alpha
        self.value = None

    def smooth(self, new_value):
        if self.value is None:
            self.value = new_value
        else:
            self.value = self.alpha * new_value + (1.0 - self.alpha) * self.value
        return self.value


# ---------------------------------------------------------------------------
# Main ROS2 node
# ---------------------------------------------------------------------------
class E2ESteeringNode(Node):
    """
    End-to-end image-to-steering inference node.

    ----------------------
    Launch-time parameters (read_once=True — cannot change after launch)
    ----------------------
    * model_path          — path to .keras file
    * input_image_topic   — camera topic to subscribe to
    * output_twist_topic  — cmd_vel topic to publish on

    ----------------------
    Runtime-settable parameters (changed via ros2 param set / rqt)
    ----------------------
    * enable          (bool)   — master switch for velocity commands
    * linear_speed    (float)  — forward speed [m/s],       range [0, 5]
    * steering_gain   (float)  — multiplier on steering,    range [0, 2]
    """

    def __init__(self):
        super().__init__("e2e_steering")

        # ------------------------------------------------------------------
        # 1a. Launch-time-only parameters (read-only after init)
        # ------------------------------------------------------------------
        self.declare_parameter(
            "model_path",
            "",
            ParameterDescriptor(description="Filesystem path to the .keras model file", read_only=True),
        )
        self.declare_parameter(
            "input_image_topic",
            "/camera/image_raw",
            ParameterDescriptor(description="ROS topic for input camera images", read_only=True),
        )
        self.declare_parameter(
            "output_twist_topic",
            "/cmd_vel",
            ParameterDescriptor(description="ROS topic for output twist commands", read_only=True),
        )

        # ------------------------------------------------------------------
        # 1b. Runtime-settable parameters (can be changed live)
        # ------------------------------------------------------------------
        self.declare_parameter(
            "enable", False, ParameterDescriptor(description="Master switch: publish steering commands")
        )
        self.declare_parameter(
            "linear_speed",
            2.0,
            ParameterDescriptor(
                description="Forward linear speed [m/s]",
                floating_point_range=[FloatingPointRange(from_value=0.0, to_value=5.0)],
            ),
        )
        self.declare_parameter(
            "steering_gain",
            1.0,
            ParameterDescriptor(
                description="Multiplier applied to predicted steering angle",
                floating_point_range=[FloatingPointRange(from_value=0.0, to_value=2.0)],
            ),
        )

        # ------------------------------------------------------------------
        # 2. Register a callback that fires whenever a parameter changes
        # ------------------------------------------------------------------
        self.add_on_set_parameters_callback(self._on_param_change)

        # ------------------------------------------------------------------
        # 3. Load the trained Keras model
        # ------------------------------------------------------------------
        model_path = self.get_parameter("model_path").value
        if not model_path:
            self.get_logger().fatal("'model_path' parameter is empty — this is required.")
            raise RuntimeError("model_path parameter is required")

        self.get_logger().info(f"Loading model from: {model_path}")
        self._model = keras.models.load_model(
            model_path,
            custom_objects={"NormalizationLayer": NormalizationLayer},
        )
        self._model.summary()

        # ------------------------------------------------------------------
        # 4. Smoothing
        # ------------------------------------------------------------------
        self._smoother = ExponentialMovingAverage(alpha=0.2)
        self._bridge = CvBridge()

        # ------------------------------------------------------------------
        # 5. Publishers / Subscribers
        # ------------------------------------------------------------------
        self._twist_pub = self.create_publisher(Twist, self.get_parameter("output_twist_topic").value, 1)
        self.create_subscription(Image, self.get_parameter("input_image_topic").value, self._image_callback, 1)

        self.get_logger().info("e2e_steering node initialised — ready for images")

    # -----------------------------------------------------------------------
    def _on_param_change(self, params):
        """Accept all changes — logging is enough for an educational node."""
        for p in params:
            self.get_logger().info(f"Parameter changed:  {p.name} <- {p.value}")
        return SetParametersResult(successful=True)

    # -----------------------------------------------------------------------
    def _image_callback(self, ros_image):
        """
        Core pipeline: bridge → crop → normalise → predict → smooth → publish.
        """
        try:
            cv_image = self._bridge.imgmsg_to_cv2(ros_image, "bgr8")
        except CvBridgeError as e:
            self.get_logger().error(f"CvBridge error: {e}")
            return

        # Crop to road-only area (removes sky / horizon)
        cv_image = cv_image[300:480, 0:640]

        # Inference – the model was trained on the same crop size
        raw_steering = self._model.predict(np.expand_dims(cv_image, axis=0), verbose=0)[0][0]

        # Smooth then publish
        raw_steering = self._smoother.smooth(raw_steering)

        twist = Twist()
        if self.get_parameter("enable").value:
            twist.linear.x = self.get_parameter("linear_speed").value
            twist.angular.z = raw_steering * self.get_parameter("steering_gain").value
        self._twist_pub.publish(twist)


# ---------------------------------------------------------------------------
def main(args=None):
    rclpy.init(args=args)
    node = E2ESteeringNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().info("Interrupted — shutting down")
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
