set -e

source /opt/ros/jazzy/setup.bash

unset ROS_LOCALHOST_ONLY

export ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
export ROS_DOMAIN_ID=42
export PYTHONPATH=/content/mmdetection3d:$PYTHONPATH

/usr/bin/python3.12 /content/ros_lidar_demo.py