
import torch
import numpy as np
import time

from collections import Counter
from mmengine.config import Config
from mmdet3d.apis import init_model, inference_detector
from mmdet3d.utils import register_all_modules

register_all_modules()

CONFIG = (
    "/content/mmdetection3d/configs/centerpoint/"
    "centerpoint_pillar02_second_secfpn_"
    "head-circlenms_8xb4-cyclic-20e_nus-3d.py"
)

CHECKPOINT = "/content/checkpoints/centerpoint.pth"

LIDAR_FILE = (
    "/content/data/nuscenes/samples/LIDAR_TOP/"
    "n015-2018-07-24-11-22-45+0800__LIDAR_TOP__"
    "1532402927647951.pcd.bin"
)

# Configure single-frame inference
cfg = Config.fromfile(CONFIG)

cfg.test_dataloader.dataset.pipeline = [
    dict(
        type="LoadPointsFromFile",
        coord_type="LIDAR",
        load_dim=5,
        use_dim=[0, 1, 2, 3, 4]
    ),
    dict(
        type="PointsRangeFilter",
        point_cloud_range=cfg.point_cloud_range
    ),
    dict(
        type="Pack3DDetInputs",
        keys=["points"]
    )
]

# Prepare single-frame input.
# The fifth feature represents time lag for CenterPoint,
# rather than the original LiDAR ring index.
points = np.fromfile(
    LIDAR_FILE, dtype=np.float32
).reshape(-1, 5)

points[:, 4] = 0.0

input_file = "/content/single_frame.bin"
points.tofile(input_file)

# Load frozen pretrained model
model = init_model(
    cfg,
    CHECKPOINT,
    device="cuda:0"
)

model.eval()
model.requires_grad_(False)

print("Running CenterPoint inference...")

torch.cuda.synchronize()
start = time.perf_counter()

with torch.inference_mode():
    result, _ = inference_detector(model, input_file)

torch.cuda.synchronize()

elapsed_ms = (time.perf_counter() - start) * 1000

pred = result.pred_instances_3d

boxes = pred.bboxes_3d.tensor.cpu().numpy()
scores = pred.scores_3d.cpu().numpy()
labels = pred.labels_3d.cpu().numpy()

classes = model.dataset_meta["classes"]

# Filter predictions for initial inspection
threshold = 0.3
mask = scores >= threshold

print("\nInference completed successfully!")
print("Input points:", len(points))
print("Total predictions:", len(scores))
print("Predictions above threshold:", mask.sum())
print("Confidence threshold:", threshold)
print("First inference time (ms):", round(elapsed_ms, 2))

print("\nDetected objects:")

counts = Counter(
    classes[int(label)] for label in labels[mask]
)

for category, count in counts.items():
    print(f"{category}: {count}")

print("\nTop 10 predictions:")

for i in np.argsort(scores)[::-1][:10]:
    print(
        f"Class: {classes[int(labels[i])]:20s} "
        f"Confidence: {scores[i]:.3f} "
        f"Position: {boxes[i][:3].round(2)}"
    )

# Save predictions for visualization
np.savez(
    "/content/first_detection_results.npz",
    boxes=boxes,
    scores=scores,
    labels=labels,
    classes=np.array(classes)
)

print("\nDetection results saved!")