
from mmengine.config import Config

CONFIG = (
    "/content/mmdetection3d/configs/centerpoint/"
    "centerpoint_pillar02_second_secfpn_"
    "head-circlenms_8xb4-cyclic-20e_nus-3d.py"
)

cfg = Config.fromfile(CONFIG)

print("Point Cloud Range:")
print(cfg.point_cloud_range)

print("\nOriginal Test Pipeline:")

for transform in cfg.test_dataloader.dataset.pipeline:
    print(transform)

print("\nTest Dataset Configuration:")
print(cfg.test_dataloader.dataset)

print("\nEvaluation Configuration:")
print(cfg.test_evaluator)