
import torch
import numpy as np
import pandas as pd
import time
import warnings

from collections import Counter
from mmengine.config import Config
from mmdet3d.apis import init_model, inference_detector
from mmdet3d.utils import register_all_modules

warnings.filterwarnings(
    "ignore",
    message="To copy construct from a tensor"
)

register_all_modules()

CONFIG = (
    "/content/mmdetection3d/configs/centerpoint/"
    "centerpoint_pillar02_second_secfpn_"
    "head-circlenms_8xb4-cyclic-20e_nus-3d.py"
)

CHECKPOINT = "/content/checkpoints/centerpoint.pth"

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

model = init_model(cfg, CHECKPOINT, device="cuda:0")
model.eval()
model.requires_grad_(False)

classes = model.dataset_meta["classes"]

points = np.fromfile(
    "/content/single_frame.bin",
    dtype=np.float32
).reshape(-1, 5)


# Reuse sampling policies from Anaconda

def sample_points(points, strategy, retention=0.5, seed=42):

    if strategy == "E0":
        return points.copy()

    rng = np.random.default_rng(seed)

    d = np.linalg.norm(points[:, :2], axis=1)

    n_keep = round(len(points) * retention)

    if strategy == "E1":
        weights = None

    elif strategy == "E2A":
        weights = np.where(
            d < 10, 1.0,
            np.where(d < 30, 0.65, 0.25)
        )

    elif strategy == "E2B":
        weights = np.where(
            d < 10, 0.25,
            np.where(d < 30, 0.65, 1.0)
        )

    else:
        raise ValueError("Unknown sampling strategy")

    if weights is not None:
        weights = weights / weights.sum()

    indices = rng.choice(
        len(points),
        size=n_keep,
        replace=False,
        p=weights
    )

    return points[np.sort(indices)]


experiments = {
    "E0": "Baseline",
    "E1": "Random",
    "E2A": "Keep-Near",
    "E2B": "Keep-Far"
}

summary = []

for experiment, strategy in experiments.items():

    print("\nRunning:", experiment, strategy)

    sampled = sample_points(points, experiment)

    input_file = f"/content/{experiment}_input.bin"
    sampled.tofile(input_file)

    # Warm-up
    with torch.inference_mode():
        for _ in range(5):
            inference_detector(model, input_file)

    torch.cuda.synchronize()

    torch.cuda.reset_peak_memory_stats()

    timings = []

    # Repeated latency measurements
    with torch.inference_mode():

        for _ in range(20):

            torch.cuda.synchronize()

            start = time.perf_counter()

            result, _ = inference_detector(
                model, input_file
            )

            torch.cuda.synchronize()

            timings.append(
                (time.perf_counter() - start) * 1000
            )

    pred = result.pred_instances_3d

    boxes = pred.bboxes_3d.tensor.cpu().numpy()
    scores = pred.scores_3d.cpu().numpy()
    labels = pred.labels_3d.cpu().numpy()

    mask = scores >= 0.3

    counts = Counter(
        classes[int(label)]
        for label in labels[mask]
    )

    distances = np.linalg.norm(
        boxes[:, :2], axis=1
    )

    peak_memory = (
        torch.cuda.max_memory_allocated() / 1024**2
    )

    summary.append({
        "Experiment": experiment,
        "Strategy": strategy,
        "Input Points": len(sampled),
        "Predictions": int(mask.sum()),
        "Near Predictions": int(
            np.sum(mask & (distances < 10))
        ),
        "Mid Predictions": int(
            np.sum(mask & (distances >= 10) &
                   (distances < 30))
        ),
        "Far Predictions": int(
            np.sum(mask & (distances >= 30))
        ),
        "Mean Confidence": (
            float(scores[mask].mean())
            if mask.any() else np.nan
        ),
        "Mean Latency (ms)": np.mean(timings),
        "Median Latency (ms)": np.median(timings),
        "P95 Latency (ms)": np.percentile(timings, 95),
        "FPS": 1000 / np.mean(timings),
        "Peak GPU Memory (MB)": peak_memory
    })

    np.savez(
        f"/content/{experiment}_results.npz",
        boxes=boxes,
        scores=scores,
        labels=labels,
        classes=np.array(classes),
        points=sampled
    )

    print("Input points:", len(sampled))
    print("Predictions:", mask.sum())
    print("Detected classes:", dict(counts))
    print("Mean latency:", round(np.mean(timings), 2), "ms")


df = pd.DataFrame(summary)

df.to_csv(
    "/content/centerpoint_comparison.csv",
    index=False
)

print("\nFINAL EXPERIMENTAL RESULTS\n")

print(df.round(2).to_string(index=False))