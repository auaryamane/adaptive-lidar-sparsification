set -e

source /opt/ros/jazzy/setup.bash

export ROS_LOCALHOST_ONLY=1

echo "ROS Distribution: $ROS_DISTRO"

/usr/bin/python3.12 - <<'PY'
import rclpy
import numpy as np

from sensor_msgs.msg import PointCloud2
from std_msgs.msg import String

rclpy.init()

node = rclpy.create_node("lidar_test_node")

print("ROS 2 initialized successfully")
print("Node name:", node.get_name())
print("PointCloud2 imported successfully")
print("NumPy:", np.__version__)

node.destroy_node()
rclpy.shutdown()

print("ROS 2 verification completed!")
PY