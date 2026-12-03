
import time
import numpy as np
import pandas as pd

from mmengine.config import Config
from mmdet3d.registry import DATASETS
from mmdet3d.utils import register_all_modules

register_all_modules()

cfg = Config.fromfile(
    "/content/centerpoint_mini_baseline.py"
)

# Keep only the point-loading transforms.
# This gives us real aggregated multi-sweep clouds.
cfg.test_dataloader.dataset.pipeline = [
    t for t in cfg.test_dataloader.dataset.pipeline
    if t["type"] in [
        "LoadPointsFromFile",
        "LoadPointsFromMultiSweeps"
    ]
]

dataset = DATASETS.build(
    cfg.test_dataloader.dataset
)

def sample_indices(points, strategy, budget, seed):

    rng = np.random.default_rng(seed)

    n = len(points)
    n_keep = round(n * budget)

    if strategy == "Random":

        weights = None

    else:

        distances = np.linalg.norm(
            points[:, :2], axis=1
        )

        if strategy == "Keep-Near":

            weights = np.where(
                distances < 10, 1.0,
                np.where(distances < 30, 0.65, 0.25)
            )

        else:

            weights = np.where(
                distances < 10, 0.25,
                np.where(distances < 30, 0.65, 1.0)
            )

        weights /= weights.sum()

    indices = rng.choice(
        n,
        size=n_keep,
        replace=False,
        p=weights
    )

    return points[np.sort(indices)]


rows = []

# Use 10 evenly distributed validation frames.
frame_indices = np.linspace(
    0, len(dataset) - 1, 10, dtype=int
)

for frame_idx in frame_indices:

    data = dataset[int(frame_idx)]
    points = data["points"].tensor.cpu().numpy()

    print(
        "Frame:", frame_idx,
        "Points:", len(points),
        flush=True
    )

    for budget in [0.25, 0.50, 0.75]:

        for strategy in [
            "Random",
            "Keep-Near",
            "Keep-Far"
        ]:

            # Warm-up
            sample_indices(
                points, strategy, budget, 42
            )

            for repeat in range(5):

                start = time.perf_counter()

                sampled = sample_indices(
                    points,
                    strategy,
                    budget,
                    42 + repeat
                )

                elapsed = (
                    time.perf_counter() - start
                ) * 1000

                assert len(sampled) == round(
                    len(points) * budget
                )

                rows.append({
                    "Frame": frame_idx,
                    "Strategy": strategy,
                    "Budget (%)": budget * 100,
                    "Original Points": len(points),
                    "Retained Points": len(sampled),
                    "Latency (ms)": elapsed
                })

df = pd.DataFrame(rows)

df.to_csv(
    "/content/sampling_benchmark.csv",
    index=False
)

summary = df.groupby(
    ["Strategy", "Budget (%)"]
).agg(
    Mean_Latency=("Latency (ms)", "mean"),
    Median_Latency=("Latency (ms)", "median"),
    P95_Latency=(
        "Latency (ms)",
        lambda x: np.percentile(x, 95)
    )
).reset_index()

print("\nSAMPLING BENCHMARK RESULTS\n")
print(summary.round(3).to_string(index=False))