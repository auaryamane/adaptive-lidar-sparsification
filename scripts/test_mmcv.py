
import torch
from mmcv.ops import Voxelization

points = torch.rand((10000, 4), device="cuda")
points[:, :3] *= 10

voxelizer = Voxelization(
    voxel_size=[0.2, 0.2, 0.2],
    point_cloud_range=[0, 0, 0, 10, 10, 10],
    max_num_points=10,
    max_voxels=20000
).cuda()

voxels, coordinates, num_points = voxelizer(points)

torch.cuda.synchronize()

print("Input points:", points.shape)
print("Voxel shape:", voxels.shape)
print("Voxel coordinates:", coordinates.shape)
print("Device:", voxels.device)
print("GPU voxelization successful!")