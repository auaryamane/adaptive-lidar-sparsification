
import json
import torch
import numpy as np

from mmengine.config import Config
from mmdet3d.apis import init_model, inference_detector
from mmdet3d.utils import register_all_modules

register_all_modules()

cfg = Config.fromfile(
    "/content/centerpoint_mini_baseline.py"
)

# Input is already aggregated and sparsified.
# Do not load historical sweeps again.
cfg.test_dataloader.dataset.pipeline = [
    dict(
        type="LoadPointsFromFile",
        coord_type="LIDAR",
        load_dim=5,
        use_dim=5
    ),
    dict(
        type="Pack3DDetInputs",
        keys=["points"]
    )
]

model = init_model(
    cfg,
    "/content/checkpoints/centerpoint.pth",
    device="cuda:0"
)

model.eval()
model.requires_grad_(False)

points = np.load(
    "/content/ros_filtered.npy"
).astype(np.float32)

points.tofile("/content/ros_filtered.bin")

with torch.inference_mode():

    result, _ = inference_detector(
        model,
        "/content/ros_filtered.bin"
    )

pred = result.pred_instances_3d

boxes = pred.bboxes_3d.tensor.cpu().numpy()
scores = pred.scores_3d.cpu().numpy()
labels = pred.labels_3d.cpu().numpy()

classes = model.dataset_meta["classes"]

detections = []

for box, score, label in zip(boxes, scores, labels):

    if score >= 0.3:

        detections.append({
            "class": classes[int(label)],
            "confidence": float(score),
            "bbox_3d": box.tolist()
        })

output = {
    "input_points": len(points),
    "detection_count": len(detections),
    "detections": detections
}

with open("/content/ros_detections.json", "w") as f:
    json.dump(output, f)

print("CenterPoint inference completed")
print("Input points:", len(points))
print("Detections:", len(detections))