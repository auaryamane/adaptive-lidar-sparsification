
import time
import torch
import numpy as np
import pandas as pd

from mmengine.config import Config
from mmdet3d.apis import init_model
from mmdet3d.registry import DATASETS
from mmdet3d.utils import register_all_modules
from mmengine.dataset import pseudo_collate

from lidar_sparsification import AdaptiveLidarSparsification
from optimized_lidar_transform import OptimizedLidarSparsification

register_all_modules()

CONFIG = "/content/centerpoint_mini_baseline.py"
CHECKPOINT = "/content/checkpoints/centerpoint.pth"

cfg = Config.fromfile(CONFIG)

model = init_model(cfg, CHECKPOINT, device="cuda:0")
model.eval()
model.requires_grad_(False)

dataset = DATASETS.build(cfg.test_dataloader.dataset)

experiments = {
    "E0 - Baseline": None,

    "E1 - Random": AdaptiveLidarSparsification(
        strategy="random", retention=0.5, seed=42
    ),

    "E2B - Keep-Far": AdaptiveLidarSparsification(
        strategy="keep_far", retention=0.5, seed=42
    ),

    "E2C - Optimized": OptimizedLidarSparsification(
        retention=0.5, seed=42
    )
}

frame_indices = np.linspace(
    0, len(dataset) - 1, 10, dtype=int
)

rows = []

def run_once(data, transform, frame_idx):

    points = data["inputs"]["points"]

    torch.cuda.synchronize()
    start = time.perf_counter()

    if transform is not None:

        from mmdet3d.structures.points import LiDARPoints

        sampled = transform({
            "points": LiDARPoints(
                points, points_dim=points.shape[1]
            ),
            "sample_idx": frame_idx
        })

        points = sampled["points"].tensor

    sampling_ms = (time.perf_counter() - start) * 1000

    batch = pseudo_collate([{
        "inputs": {"points": points},
        "data_samples": data["data_samples"]
    }])

    torch.cuda.synchronize()
    start = time.perf_counter()

    with torch.inference_mode():
        result = model.test_step(batch)

    torch.cuda.synchronize()

    inference_ms = (time.perf_counter() - start) * 1000

    del result

    return sampling_ms, inference_ms, len(points)


# Load the same multi-sweep frames for all configurations
frames = {
    int(i): dataset[int(i)]
    for i in frame_indices
}

for name, transform in experiments.items():

    print("\nRunning:", name, flush=True)

    first_idx = int(frame_indices[0])

    # Warm-up
    for _ in range(3):
        run_once(frames[first_idx], transform, first_idx)

    torch.cuda.reset_peak_memory_stats()

    for frame_idx, data in frames.items():

        for repeat in range(3):

            sampling, inference, retained = run_once(
                data, transform, frame_idx
            )

            rows.append({
                "Experiment": name,
                "Frame": frame_idx,
                "Repeat": repeat,
                "Input Points": retained,
                "Sampling (ms)": sampling,
                "Inference (ms)": inference,
                "Total (ms)": sampling + inference,
                "GPU Memory (MB)":
                    torch.cuda.max_memory_allocated() / 1024**2
            })

df = pd.DataFrame(rows)

df.to_csv(
    "/content/final_performance_raw.csv",
    index=False
)

summary = df.groupby("Experiment").agg(
    Input_Points=("Input Points", "mean"),
    Sampling_ms=("Sampling (ms)", "mean"),
    Inference_ms=("Inference (ms)", "mean"),
    Total_ms=("Total (ms)", "mean"),
    P95_ms=("Total (ms)", lambda x: np.percentile(x, 95)),
    GPU_Memory_MB=("GPU Memory (MB)", "max")
).reset_index()

summary["FPS"] = 1000 / summary["Total_ms"]

summary.to_csv(
    "/content/final_performance_summary.csv",
    index=False
)

print("\nFINAL PERFORMANCE RESULTS\n")
print(summary.round(3).to_string(index=False))