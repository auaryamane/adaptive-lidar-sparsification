
import sys
import json
import time
import subprocess
import numpy as np
import rclpy

from rclpy.node import Node
from rclpy.executors import SingleThreadedExecutor
from sensor_msgs.msg import PointCloud2, PointField
from std_msgs.msg import String

sys.path.insert(0, "/content/mmdetection3d")

from optimized_sampling import optimized_keep_far

PYTHON = "/content/miniconda/envs/centerpoint/bin/python"


def create_cloud(points):

    points = np.ascontiguousarray(
        points, dtype=np.float32
    )

    msg = PointCloud2()

    msg.header.frame_id = "lidar"
    msg.height = 1
    msg.width = len(points)

    msg.fields = [
        PointField(
            name=name,
            offset=i * 4,
            datatype=PointField.FLOAT32,
            count=1
        )
        for i, name in enumerate([
            "x", "y", "z", "intensity", "time_lag"
        ])
    ]

    msg.is_bigendian = False
    msg.point_step = 20
    msg.row_step = len(points) * 20
    msg.is_dense = bool(np.isfinite(points).all())
    msg.data = points.tobytes()

    return msg


def read_cloud(msg):

    return np.frombuffer(
        msg.data, dtype="<f4"
    ).reshape(-1, 5).copy()


class LidarPublisher(Node):

    def __init__(self):

        super().__init__("lidar_publisher")

        self.publisher = self.create_publisher(
            PointCloud2, "/lidar/points", 10
        )

    def publish_frame(self):

        points = np.load(
            "/content/ros_lidar_frame.npy"
        )

        msg = create_cloud(points)
        msg.header.stamp = self.get_clock().now().to_msg()

        self.publisher.publish(msg)

        self.get_logger().info(
            f"Published {len(points)} LiDAR points"
        )


class SparsificationNode(Node):

    def __init__(self):

        super().__init__("lidar_sparsification")

        self.publisher = self.create_publisher(
            PointCloud2, "/lidar/filtered", 10
        )

        self.subscription = self.create_subscription(
            PointCloud2,
            "/lidar/points",
            self.callback,
            10
        )

    def callback(self, msg):

        points = read_cloud(msg)

        start = time.perf_counter()

        filtered = optimized_keep_far(
            points, 0.5, seed=42
        )

        elapsed = (time.perf_counter() - start) * 1000

        filtered_msg = create_cloud(filtered)
        filtered_msg.header = msg.header

        self.publisher.publish(filtered_msg)

        self.get_logger().info(
            f"Sparsification: {len(points)} -> "
            f"{len(filtered)} points; {elapsed:.2f} ms"
        )


class DetectionNode(Node):

    def __init__(self):

        super().__init__("centerpoint_detector")

        self.publisher = self.create_publisher(
            String, "/detections_3d", 10
        )

        self.subscription = self.create_subscription(
            PointCloud2,
            "/lidar/filtered",
            self.callback,
            10
        )

    def callback(self, msg):

        points = read_cloud(msg)

        np.save("/content/ros_filtered.npy", points)

        self.get_logger().info(
            "Invoking pretrained CenterPoint"
        )

        subprocess.run([
            PYTHON,
            "/content/ros_inference_bridge.py"
        ], check=True)

        with open("/content/ros_detections.json") as f:
            output = f.read()

        self.publisher.publish(String(data=output))

        self.get_logger().info(
            "Published 3D detection results"
        )


class DetectionSubscriber(Node):

    def __init__(self):

        super().__init__("detection_subscriber")

        self.completed = False

        self.subscription = self.create_subscription(
            String,
            "/detections_3d",
            self.callback,
            10
        )

    def callback(self, msg):

        result = json.loads(msg.data)

        print("\nROS 2 DEMONSTRATION RESULTS")
        print("Input points:", result["input_points"])
        print("Detected objects:", result["detection_count"])

        for detection in result["detections"][:10]:

            print(
                detection["class"],
                round(detection["confidence"], 3)
            )

        self.completed = True


rclpy.init()

publisher = LidarPublisher()
sampler = SparsificationNode()
detector = DetectionNode()
subscriber = DetectionSubscriber()

nodes = [publisher, sampler, detector, subscriber]

executor = SingleThreadedExecutor()

for node in nodes:
    executor.add_node(node)

try:

    deadline = time.monotonic() + 10

    while (
        publisher.publisher.get_subscription_count() == 0
        or sampler.publisher.get_subscription_count() == 0
        or detector.publisher.get_subscription_count() == 0
    ):
        if time.monotonic() > deadline:
            raise RuntimeError("ROS topic discovery timed out")

        executor.spin_once(timeout_sec=0.1)

    publisher.publish_frame()

    deadline = time.monotonic() + 120

    while not subscriber.completed:

        executor.spin_once(timeout_sec=0.5)

        if time.monotonic() > deadline:
            raise RuntimeError("Demonstration timed out")

    print("\nROS 2 PIPELINE COMPLETED SUCCESSFULLY")

finally:

    executor.shutdown()

    for node in nodes:
        node.destroy_node()

    rclpy.shutdown()