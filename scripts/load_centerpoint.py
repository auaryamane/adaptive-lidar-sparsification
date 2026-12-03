
import torch
import time

from mmdet3d.apis import init_model
from mmdet3d.utils import register_all_modules

register_all_modules()

config = (
    "/content/mmdetection3d/configs/centerpoint/"
    "centerpoint_pillar02_second_secfpn_"
    "head-circlenms_8xb4-cyclic-20e_nus-3d.py"
)

checkpoint = "/content/checkpoints/centerpoint.pth"

print("Loading pretrained CenterPoint...")

start = time.perf_counter()

model = init_model(
    config,
    checkpoint,
    device="cuda:0"
)

model.eval()
model.requires_grad_(False)

torch.cuda.synchronize()

elapsed = time.perf_counter() - start

print("\nModel loaded successfully!")
print("Model type:", type(model).__name__)
print("Device:", next(model.parameters()).device)
print("Training mode:", model.training)

print("Total parameters:",
      sum(p.numel() for p in model.parameters()))

print("Trainable parameters:",
      sum(p.numel() for p in model.parameters()
          if p.requires_grad))

print("Model loading time (seconds):", round(elapsed, 2))

print("GPU memory allocated (MB):",
      round(torch.cuda.memory_allocated() / 1024**2, 2))