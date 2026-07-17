# converts pcd to bin file
import open3d as o3d
import numpy as np

input_path = "data/processed/indoor_work_zone_non_ground.pcd"
pcd = o3d.io.read_point_cloud(str(input_path))

# Convert to numpy array
point_cloud_data = np.asarray(pcd.points, dtype=np.float32)

# Save to .bin
point_cloud_data.tofile('data/processed/indoor_work_zone_non_ground.bin')