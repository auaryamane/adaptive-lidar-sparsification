
from mmengine.config import Config
from mmdet3d.registry import DATASETS
from mmdet3d.utils import register_all_modules

register_all_modules()

cfg = Config.fromfile(
    "/content/centerpoint_mini_baseline.py"
)

dataset = DATASETS.build(
    cfg.test_dataloader.dataset
)

print("Dataset size:", len(dataset))
print("Dataset version:", dataset.metainfo.get("version"))
print("Dataset classes:", dataset.metainfo["classes"])

assert len(dataset) == 81
assert dataset.metainfo["version"] == "v1.0-mini"

print("Dataset verification successful!")