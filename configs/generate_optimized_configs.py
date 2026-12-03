
from pathlib import Path
from mmengine.config import Config

BASE_CONFIG = "/content/centerpoint_mini_baseline.py"

CONFIG_DIR = Path("/content/ablation_configs")
CONFIG_DIR.mkdir(parents=True, exist_ok=True)

for budget in [0.25, 0.50, 0.75]:

    cfg = Config.fromfile(BASE_CONFIG)

    name = f"E2C_{int(budget * 100)}"

    cfg.custom_imports = dict(
        imports=["optimized_lidar_transform"],
        allow_failed_imports=False
    )

    pipeline = cfg.test_dataloader.dataset.pipeline

    insert_idx = next(
        i for i, transform in enumerate(pipeline)
        if transform["type"] == "LoadPointsFromMultiSweeps"
    ) + 1

    pipeline.insert(
        insert_idx,
        dict(
            type="OptimizedLidarSparsification",
            retention=budget,
            seed=42
        )
    )

    cfg.work_dir = f"/content/work_dirs/{name}"

    cfg.test_evaluator.jsonfile_prefix = (
        f"{cfg.work_dir}/predictions"
    )

    config_path = CONFIG_DIR / f"{name}.py"

    cfg.dump(str(config_path))

    print("Created:", config_path)

    print("Pipeline:", [
        t["type"] for t in pipeline
    ])

print("\nAll optimized configurations created!")