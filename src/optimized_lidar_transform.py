
import time
import torch

from mmcv.transforms import BaseTransform
from mmdet3d.registry import TRANSFORMS

from optimized_sampling import optimized_keep_far_indices


@TRANSFORMS.register_module()
class OptimizedLidarSparsification(BaseTransform):

    def __init__(self, retention=0.5, seed=42):

        self.retention = retention
        self.seed = seed

        assert 0 < retention <= 1

    def transform(self, results):

        start = time.perf_counter()

        points = results["points"]

        n_points = len(points)

        if n_points == 0 or self.retention == 1:
            return results

        sample_idx = int(
            results.get("sample_idx", 0)
        )

        indices = optimized_keep_far_indices(
            points.tensor.cpu().numpy(),
            budget=self.retention,
            seed=self.seed + sample_idx
        )

        indices = torch.as_tensor(
            indices,
            dtype=torch.long,
            device=points.tensor.device
        )

        results["points"] = points[indices]

        elapsed_ms = (
            time.perf_counter() - start
        ) * 1000

        assert len(results["points"]) == round(
            n_points * self.retention
        )

        if sample_idx % 20 == 0:

            print(
                f"[Optimized Sparsification] "
                f"Original={n_points}, "
                f"Retained={len(indices)}, "
                f"Time={elapsed_ms:.2f} ms"
            )

        return results