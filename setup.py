from setuptools import find_packages, setup
import os
from glob import glob

package_name = "e2e_image_to_steering"

setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        (os.path.join("share", package_name), ["package.xml"]),
        (os.path.join("share", "ament_index", "resource_index", "packages"), ["resource/e2e_image_to_steering"]),
        (os.path.join("share", package_name, "launch"), glob("launch/*.launch.py")),
        (os.path.join("share", package_name, "models"), glob("models/*.keras")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="Devson Butani",
    maintainer_email="dbutani@ltu.edu",
    description=(
        "End-to-End Image to Steering package for ROS2 Jazzy. "
        "Uses a pre-trained Keras3 (PyTorch backend) neural network to predict "
        "steering angles directly from camera images."
    ),
    license="Apache License 2.0",
    entry_points={
        "console_scripts": [
            "e2e_steering = e2e_image_to_steering.run_model:main",
            "data_collection = e2e_image_to_steering.run_data_collection:main",
        ],
    },
)
