
import numpy as np

from pathlib import Path
from nuscenes.nuscenes import NuScenes
from nuscenes.eval.detection.utils import (
    category_to_detection_name
)

nusc = NuScenes(
    version="v1.0-mini",
    dataroot="/content/data/nuscenes",
    verbose=False
)

target_file = (
    "n015-2018-07-24-11-22-45+0800__LIDAR_TOP__"
    "1532402927647951.pcd.bin"
)

record = next(
    r for r in nusc.sample_data
    if Path(r["filename"]).name == target_file
)

_, boxes, _ = nusc.get_sample_data(record["token"])

centers = []
categories = []

for box in boxes:

    category = category_to_detection_name(box.name)

    if category is None:
        continue

    annotation = nusc.get(
        "sample_annotation", box.token
    )

    # Evaluate objects with original LiDAR returns
    if annotation["num_lidar_pts"] == 0:
        continue

    distance = np.linalg.norm(box.center[:2])

    # Exploratory class-specific distance limits
    max_range = (
        30 if category in ["barrier", "traffic_cone"]
        else 40 if category in [
            "pedestrian", "bicycle", "motorcycle"
        ]
        else 50
    )

    if distance > max_range:
        continue

    centers.append(box.center)
    categories.append(category)

np.savez(
    "/content/gt_evaluation.npz",
    centers=np.array(centers),
    categories=np.array(categories)
)

print("Eligible ground-truth objects:", len(categories))