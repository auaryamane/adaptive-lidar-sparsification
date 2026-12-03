
from mmengine.config import Config

cfg = Config.fromfile(
    "/content/centerpoint_mini_baseline.py"
)

# Explicitly specify the mini dataset version
cfg.test_dataloader.dataset.metainfo["version"] = "v1.0-mini"

# Preserve prediction JSON for future evaluation
cfg.test_evaluator.jsonfile_prefix = (
    "/content/work_dirs/E0_baseline/predictions"
)

cfg.dump("/content/centerpoint_mini_baseline.py")

print("Configuration updated successfully!")
print("Dataset metadata:")
print(cfg.test_dataloader.dataset.metainfo)