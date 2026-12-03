
from mmengine.config import Config

CONFIG = (
    "/content/mmdetection3d/configs/centerpoint/"
    "centerpoint_pillar02_second_secfpn_"
    "head-circlenms_8xb4-cyclic-20e_nus-3d.py"
)

cfg = Config.fromfile(CONFIG)

print("TEST PIPELINE:\n")

for transform in cfg.test_dataloader.dataset.pipeline:
    print(transform)

print("\nDATASET CONFIGURATION:\n")
print(cfg.test_dataloader.dataset)

print("\nEVALUATOR CONFIGURATION:\n")
print(cfg.test_evaluator)

print("\nDATA LOADER CONFIGURATION:\n")
print("Batch size:", cfg.test_dataloader.batch_size)
print("Workers:", cfg.test_dataloader.num_workers)