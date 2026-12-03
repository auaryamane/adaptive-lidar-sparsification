
from mmengine.config import Config

CONFIG = (
    "/content/mmdetection3d/configs/centerpoint/"
    "centerpoint_pillar02_second_secfpn_"
    "head-circlenms_8xb4-cyclic-20e_nus-3d.py"
)

DATA_ROOT = "/content/data/nuscenes/"

ANN_FILE = (
    "/content/data/nuscenes/converted/"
    "nuscenes_infos_val.pkl"
)

cfg = Config.fromfile(CONFIG)

# Configure validation dataset
cfg.test_dataloader.dataset.data_root = DATA_ROOT
cfg.test_dataloader.dataset.ann_file = ANN_FILE

# Single-frame batch size for evaluation
cfg.test_dataloader.batch_size = 1
cfg.test_dataloader.num_workers = 0
cfg.test_dataloader.persistent_workers = False

# Deterministic historical sweep selection
for transform in cfg.test_dataloader.dataset.pipeline:
    if transform["type"] == "LoadPointsFromMultiSweeps":
        transform["test_mode"] = True

# Official nuScenes evaluator
cfg.test_evaluator.data_root = DATA_ROOT
cfg.test_evaluator.ann_file = ANN_FILE

cfg.work_dir = "/content/work_dirs/E0_baseline"

cfg.randomness = dict(seed=42)

cfg.dump("/content/centerpoint_mini_baseline.py")

print("Baseline configuration created successfully!")
print("Dataset root:", DATA_ROOT)
print("Annotation file:", ANN_FILE)
print("Work directory:", cfg.work_dir)