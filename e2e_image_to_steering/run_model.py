#!/usr/bin/env python3
"""
ROS2 Node: e2e_steering — End-to-End Image to Steering Inference
=================================================================

Subscribes to a compressed camera image topic, runs inference with a
pre-trained Keras3 model (PyTorch backend), and publishes the resulting
steering command as a geometry_msgs/Twist message.

Pipeline:
    1. Receive compressed image (sensor_msgs/CompressedImage)
    2. Decode JPEG/PNG → OpenCV BGR
    3. Resize to 640×480 (handles mismatched camera resolutions)
    4. Crop to bottom 180 px (sky/horizon removal → 640×180 road view)
    5. Normalize pixels: (pixel / 255) - 0.5  →  [-0.5, 0.5]
    6. Keras model prediction → raw steering angle
    7. Exponential Moving Average smoothing (α = 0.2)
    8. Scale by steering_gain, set linear_speed
    9. Publish geometry_msgs/Twist

Image transport convention:
    The node subscribes to a compressed image topic.  The ROS2 ecosystem
    names these topics /<camera>/image_raw/compressed (or /<camera>/compressed).
    The launch file defaults to /image_raw/compressed.

QoS (Quality of Service):
    Uses SensorDataQoS (BEST_EFFORT reliability, KEEP_LAST depth=5).
    This matches the typical QoS profile of camera drivers and avoids
    blocking on dropped frames — exactly what you want for real-time
    control.
"""

import cv2  # noqa: registers OpenCV flags for cv_bridge
import keras
import numpy as np
import rclpy
from cv_bridge import CvBridge, CvBridgeError
from geometry_msgs.msg import Twist
from rcl_interfaces.msg import ParameterDescriptor, SetParametersResult, FloatingPointRange
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CompressedImage


# ---------------------------------------------------------------------------
# Custom Keras layer — baked into the saved model; needed at load time
# ---------------------------------------------------------------------------
class NormalizationLayer(keras.layers.Layer):
    """Normalise [0,255] pixels to [-0.5, 0.5] — matches training."""

    def call(self, inputs):
        return inputs / 255.0 - 0.5


# ---------------------------------------------------------------------------
# Smoothing helper — reduces prediction jitter between consecutive frames
# ---------------------------------------------------------------------------
class ExponentialMovingAverage:
    """
    EMA:  α × new + (1 − α) × prev.
    α = 0.2 → 20 % new, 80 % history.
    Only stores one number (previous smoothed value).

    Larger α  = less smoothing (responsive but jittery).
    Smaller α = more smoothing (smooth but laggy).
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
# Models are trained on a fixed input geometry:
#   height  = 480 px   (after resize)
#   width   = 640 px
#   crop    = bottom 180 rows  (rows 300 → 479, zero-indexed)
# These constants are baked into the model's learned weights and must not
# change without retraining.
# ---------------------------------------------------------------------------
RESIZE_H = 480
RESIZE_W = 640
CROP_TOP = 300  # first row to keep
CROP_BOT = RESIZE_H  # exclusive end row (Python slice convention)


# ---------------------------------------------------------------------------
# Main ROS2 node
# ---------------------------------------------------------------------------
class E2ESteeringNode(Node):
    """
    End-to-end image-to-steering inference node.

    ----------------------
    Launch-time parameters (read_only — cannot change after launch)
    ----------------------
    * model_path          — path to .keras file
    * input_image_topic   — compressed image topic to subscribe to
    * output_twist_topic  — cmd_vel topic to publish on

    ----------------------
    Runtime-settable parameters (changed via ros2 param set / rqt)
    ----------------------
    * enable          (bool)    — master switch for velocity commands
    * linear_speed    (double)  — forward speed [m/s],       range [0, 5]
    * steering_gain   (double)  — multiplier on steering,    range [0, 2]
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
            "/image_raw/compressed",
            ParameterDescriptor(description="Compressed image topic (sensor_msgs/CompressedImage)", read_only=True),
        )
        self.declare_parameter(
            "output_twist_topic",
            "/cmd_vel",
            ParameterDescriptor(description="Steering command topic (geometry_msgs/Twist)", read_only=True),
        )

        # ------------------------------------------------------------------
        # 1b. Runtime-settable parameters
        # ------------------------------------------------------------------
        self.declare_parameter(
            "enable", False, ParameterDescriptor(description="Master switch: publish steering commands")
        )
        self.declare_parameter(
            "linear_speed",
            1.0,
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
        # 4. Smoothing and CV bridge
        # ------------------------------------------------------------------
        self._smoother = ExponentialMovingAverage(alpha=0.2)
        self._bridge = CvBridge()

        # ------------------------------------------------------------------
        # 5. Publishers / Subscribers
        # ------------------------------------------------------------------
        # Fetch parameter values.  The `.value` property has type Any to
        # the static checker, but we know these are always str because of
        # declare_parameter above.  Wrapping in str() satisfies type
        # checkers (Pylance / pyright) at zero runtime cost since the
        # value is already a string.
        output_twist_topic = str(self.get_parameter("output_twist_topic").value)
        input_image_topic = str(self.get_parameter("input_image_topic").value)

        # Twist publisher (best-effort, shallow queue — latest cmd matters most)
        self._twist_pub = self.create_publisher(Twist, output_twist_topic, 1)

        # Compressed image subscriber using sensor-data QoS profile.
        # The SensorDataQoS profile uses:
        #   - BEST_EFFORT reliability   (won't stall waiting for retransmits)
        #   - KEEP_LAST 5               (only buffers recent frames)
        # This is appropriate for real-time control loops where stale
        # frames are worse than lost frames.
        self.create_subscription(
            CompressedImage,
            input_image_topic,
            self._image_callback,
            qos_profile_sensor_data,
        )

        self.get_logger().info("e2e_steering node initialised — ready for images")

    # -----------------------------------------------------------------------
    def _on_param_change(self, params):
        """Accept all live parameter changes — log them for transparency."""
        for p in params:
            self.get_logger().info(f"Parameter changed:  {p.name} <- {p.value}")
        return SetParametersResult(successful=True)

    # -----------------------------------------------------------------------
    def _image_callback(self, msg):
        """
        Core pipeline: decode → resize → crop → normalise → predict →
        smooth → publish.
        """
        try:
            # Decode JPEG/PNG bytes → OpenCV BGR image.
            cv_image = self._bridge.compressed_imgmsg_to_cv2(msg, "bgr8")
        except CvBridgeError as e:
            self.get_logger().error(f"CvBridge decode error: {e}")
            return

        # ── Step 1: Resize to the model's expected input dimensions ─────
        # The model was trained on 640×480 images, but the live camera might
        # provide a different resolution.  Resizing first guarantees that the
        # subsequent crop always produces exactly (180, 640) regardless of
        # the source resolution.
        #
        # If the image is already 640×480 we skip the resize to save CPU.
        # cv2.resize is a no-op on same-size inputs, but the shape check
        # avoids the function-call overhead entirely in the common case.
        if cv_image.shape[0] != RESIZE_H or cv_image.shape[1] != RESIZE_W:
            cv_image = cv2.resize(cv_image, (RESIZE_W, RESIZE_H), interpolation=cv2.INTER_LINEAR)

        # ── Step 2: Crop to road-only area (remove sky / horizon) ────────
        # The upper ~62 % of a typical vehicle-mounted camera shows sky,
        # trees, or distant scenery which is irrelevant for steering.
        # Keeping only the bottom 180 px cuts input size by 62 % and helps
        # the model focus on road geometry.
        cv_image = cv_image[CROP_TOP:CROP_BOT, :]  # (180, 640, 3)

        # ── Step 3: Inference ────────────────────────────────────────────
        # The model expects a 4-D batch:  (1, height, width, channels).
        raw_steering = self._model.predict(np.expand_dims(cv_image, axis=0), verbose=0)[0][0]

        # ── Step 4: EMA smoothing ────────────────────────────────────────
        raw_steering = self._smoother.smooth(raw_steering)

        # ── Step 5: Build and publish Twist ──────────────────────────────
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
