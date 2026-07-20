# e2e_image_to_steering — End-to-End Image to Steering (ROS2)

A ROS2 Jazzy package that performs **end-to-end image-to-steering** inference using a pre-trained Keras3 neural network with a PyTorch backend.  Subscribes to a **compressed** camera image stream and publishes `geometry_msgs/Twist` steering commands.

Designed for **educational use** — teaching ROS2, computer vision, and deep-learning approaches to lane keeping.

---

## Requirements

The models were trained with [Keras 3](https://keras.io/getting_started/) ([backend configuration](https://keras.io/getting_started/#configuring-your-backend)) using a **PyTorch backend** and **CUDA 12.x**.

- ROS2 Jazzy ([RoboStack](https://robostack.github.io/) or official binaries)
- [Keras 3](https://keras.io/getting_started/) (PyTorch backend)
- [PyTorch](https://pytorch.org/get-started/locally/) (>= 2.x, CUDA 12.x recommended)

---

## Package structure

```txt
e2e_image_to_steering/
├── package.xml                        # ROS2 manifest
├── setup.py / setup.cfg               # Build config
├── README.md
├── e2e_image_to_steering/
│   └── run_model.py                   # e2e_steering node
├── launch/
│   └── e2e_steering.launch.py         # Launch file
├── models/                            # Pre-trained .keras files
└── resource/
```

---

## Node: `e2e_steering`

Subscribes to a compressed camera topic, runs the model, and publishes `geometry_msgs/Twist`.

**Pipeline:**

1. Decode `sensor_msgs/CompressedImage` → OpenCV BGR
2. Resize to 640×480 (handles any camera resolution)
3. Crop to bottom 180 px — the upper ~62 % (sky/horizon) is irrelevant for steering
4. Normalise pixels: `(pixel / 255) - 0.5` → range `[-0.5, 0.5]`
5. Keras model inference → raw steering angle
6. Exponential Moving Average smoothing (α = 0.2) reduces frame-to-frame jitter
7. Scale by `steering_gain`, set `linear_speed`, publish Twist

**Topics:**

- Subscribes to: `input_image_topic` (`sensor_msgs/CompressedImage`) — default `/image_raw/compressed`
- Publishes on: `output_twist_topic` (`geometry_msgs/Twist`) — default `/cmd_vel`

The node uses `qos_profile_sensor_data` (BEST_EFFORT, KEEP_LAST depth=5) — the correct QoS for real-time camera streams where stale frames are worse than lost frames.

**Runtime parameters** (set via `ros2 param set` or `rqt_reconfigure`):

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `enable` | bool | `false` | Master switch for velocity commands |
| `linear_speed` | double | `1.0` | Forward speed [m/s] (range 0–5) |
| `steering_gain` | double | `1.0` | Multiplier on predicted steering (range 0–2) |

Topics (`input_image_topic`, `output_twist_topic`) and `model_path` are **launch-time only** (read_only after launch).

---

## Included models

All models have input shape `(180, 640, 3)` — cropped road-only view.
Trained via **Evolutionary Strategies** (see [arxiv:2606.29684](https://arxiv.org/abs/2606.29684)):

| File | Notes |
| --- | --- |
| `quarter-size.keras` | Smallest (~500 KB), default |
| `quarter_AVG.keras` | Averaged ES |
| `quarter_AVGm.keras` | Averaged ES + momentum |
| `quarter_FS1.keras` | ES variant 1 |
| `quarter_FS1m.keras` | ES variant 1 + momentum |
| `quarter_FS2.keras` | ES variant 2 |
| `quarter_FS2m.keras` | ES variant 2 + momentum |

---

## Educational notes (inline)

Rather than a separate walkthrough here, the code itself is heavily commented.  Key design decisions are explained at the point they appear:

- **Why resize then crop?**  The model expects exactly 640×480 input.  Resizing first guarantees the crop produces the correct 640×180 slice regardless of the camera's native resolution.
- **Why EMA smoothing (α = 0.2)?**  Raw predictions jitter frame-to-frame; smoothing trades a tiny amount of lag for much steadier steering.
- **Why compressed images?**  Lower bandwidth, less CPU on the transport side, and `cv_bridge` handles the decode cheaply.  The `sensor_msgs/CompressedImage` topic convention is standard in ROS2.
- **Why `read_only=True` on topics?**  ROS2 parameters that define *connections* shouldn't be changed after the node is running — that's what launch files are for.  Only *behavioural* knobs (enable, speed, gain) need live access.

---

## License

Apache License 2.0 — see [LICENSE](LICENSE).
