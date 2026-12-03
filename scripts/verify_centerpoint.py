
import torch
import numpy as np
import mmcv
import mmengine
import mmdet
import mmdet3d

from mmdet3d.apis import init_model, inference_detector
from mmdet3d.utils import register_all_modules

register_all_modules()

print("PyTorch:", torch.__version__)
print("NumPy:", np.__version__)
print("MMCV:", mmcv.__version__)
print("MMEngine:", mmengine.__version__)
print("MMDetection:", mmdet.__version__)
print("MMDetection3D:", mmdet3d.__version__)

print("CUDA available:", torch.cuda.is_available())
print("CUDA version:", torch.version.cuda)
print("GPU:", torch.cuda.get_device_name(0))

print("\nMMDetection3D APIs imported successfully!")