
import numpy as np
import torch
import time

from mmcv.transforms import BaseTransform
from mmdet3d.registry import TRANSFORMS


@TRANSFORMS.register_module()
class AdaptiveLidarSparsification(BaseTransform):

    def __init__(
        self,
        strategy="random",
        retention=0.5,
        seed=42
    ):

        self.strategy = strategy
        self.retention = retention
        self.seed = seed

        assert 0 < retention <= 1
        assert strategy in [
            "random", "keep_near", "keep_far"
        ]

    def transform(self, results):

        start = time.perf_counter()

        points = results["points"]
        n_points = len(points)

        if n_points == 0 or self.retention == 1:
            return results

        xyz = points.tensor[:, :3].cpu().numpy()

        distances = np.linalg.norm(
            xyz[:, :2], axis=1
        )

        sample_idx = int(
            results.get("sample_idx", 0)
        )

        rng = np.random.default_rng(
            self.seed + sample_idx
        )

        n_keep = max(
            1, round(n_points * self.retention)
        )

        if self.strategy == "random":

            weights = None

        elif self.strategy == "keep_near":

            weights = np.where(
                distances < 10,
                1.0,
                np.where(distances < 30, 0.65, 0.25)
            )

        elif self.strategy == "keep_far":

            weights = np.where(
                distances < 10,
                0.25,
                np.where(distances < 30, 0.65, 1.0)
            )

        if weights is not None:
            weights = weights / weights.sum()

        indices = rng.choice(
            n_points,
            size=n_keep,
            replace=False,
            p=weights
        )

        indices = torch.as_tensor(
            np.sort(indices),
            dtype=torch.long,
            device=points.tensor.device
        )

        results["points"] = points[indices]

        elapsed_ms = (
            time.perf_counter() - start
        ) * 1000

        assert len(results["points"]) == n_keep

        if sample_idx % 20 == 0:
            print(
                f"[Sparsification] "
                f"Strategy={self.strategy}, "
                f"Original={n_points}, "
                f"Retained={n_keep}, "
                f"Time={elapsed_ms:.2f} ms"
            )

        return results