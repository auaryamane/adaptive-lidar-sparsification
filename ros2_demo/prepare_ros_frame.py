
import numpy as np

from mmengine.config import Config
from mmdet3d.registry import DATASETS
from mmdet3d.utils import register_all_modules

register_all_modules()

cfg = Config.fromfile(
    "/content/centerpoint_mini_baseline.py"
)

dataset = DATASETS.build(
    cfg.test_dataloader.dataset
)

data = dataset[40]

points = data["inputs"]["points"].cpu().numpy()

np.save("/content/ros_lidar_frame.npy", points)

print("ROS LiDAR frame prepared")
print("Point cloud shape:", points.shape)
print("Total points:", len(points))