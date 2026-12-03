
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

lidar_record = next(
    record for record in nusc.sample_data
    if Path(record["filename"]).name == target_file
)

_, boxes, _ = nusc.get_sample_data(
    lidar_record["token"]
)

corners = []
categories = []

for box in boxes:

    category = category_to_detection_name(box.name)

    if category is None:
        continue

    corners.append(
        box.bottom_corners()[:2].T
    )

    categories.append(category)

np.savez(
    "/content/ground_truth.npz",
    corners=np.array(corners),
    categories=np.array(categories)
)

print("Ground-truth annotations:", len(categories))
print("Ground-truth data saved successfully!")