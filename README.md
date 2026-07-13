# e2e_image_to_steering — End-to-End Image to Steering (ROS2)

A ROS2 Jazzy package that performs **end-to-end image-to-steering** inference using a pre-trained Keras3 neural network with a PyTorch backend.  Also includes a **data collection node** for gathering labelled training data (images with steering angles).

Designed for **educational use** — teaching ROS2, computer vision, and deep-learning approaches to lane keeping.

---

## Requirements

The models were trained with [Keras 3](https://keras.io/getting_started/) ([backend configuration](https://keras.io/getting_started/#configuring-your-backend)) using a **PyTorch backend** and **CUDA 12.x**.

- ROS2 Jazzy ([RoboStack](https://robostack.github.io/) or official binaries)
- [Keras 3](https://keras.io/getting_started/) (PyTorch backend)
- [PyTorch](https://pytorch.org/get-started/locally/) (>= 2.x, CUDA 12.x recommended)

---

## Package structure

```
e2e_image_to_steering/
├── package.xml                        # ROS2 manifest
├── setup.py / setup.cfg               # Build config
├── README.md
├── e2e_image_to_steering/
│   ├── run_model.py                   # e2e_steering node
│   └── run_data_collection.py         # data_collection node
├── launch/
│   └── e2e_steering.launch.py         # Unified launch file
├── models/                            # Pre-trained .keras files
└── resource/
```

---

## Nodes

### `e2e_steering` — Image → Steering inference

Subscribes to a camera topic, runs the model, publishes `geometry_msgs/Twist`.

| Parameter | Type | Default | Description |
|---|---|---|---|
| `enable` | bool | `false` | Master switch for velocity commands |
| `linear_speed` | double | `2.0` | Forward speed [m/s] (range 0–5) |
| `steering_gain` | double | `1.0` | Multiplier on predicted steering (range 0–2) |

Topics (`input_image_topic`, `output_twist_topic`) and `model_path` are **launch-time only** (read-only after launch).

### `data_collection` — Data logger

Saves images + steering labels to `~/Collected_Data/run_<timestamp>/`.  
Filenames: `<sec>_<nanosec>_<steering_deg>.jpg`. Also tracks odometry distance and enforces a configurable time limit.

---

## Included models

All models have input shape `(180, 640, 3)` — cropped road-only view.  
Trained via **Evolutionary Strategies** (see [arxiv:2606.29684](https://arxiv.org/abs/2606.29684)):

| File | Notes |
|---|---|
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

- **Why crop 300:480?**  The sky/horizon is irrelevant for steering; removing it reduces input size by 62 % and lets the model focus on the road.
- **Why EMA smoothing (α = 0.2)?**  Raw predictions jitter frame-to-frame; smoothing trades a tiny amount of lag for much steadier steering.
- **Why filename-based labels?**  No CSV or database needed — iterate over the folder and parse the angle from the filename.  Simple and teaching-friendly.
- **Why `read_only=True` on topics?**  ROS2 parameters that define *connections* shouldn't be changed after the node is running — that's what launch files are for.  Only *behavioural* knobs (enable, speed, gain) need live access.

---

## License

Apache License 2.0 — see [LICENSE](LICENSE).
