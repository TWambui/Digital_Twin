# Digital Twin

## Scripts

### `main.py`

Root pipeline entry point. Dispatches a named stage using a shared config file.

```bash
uv run python main.py --config configs/default.yaml --stage all
```

### `digital_twin.preprocess.lidar`

Preprocesses LiDAR: outlier removal, voxel downsampling, connected-component analysis (noise / main / solitary), ground-plane segmentation, and export of ground and non-ground clouds.

```bash
uv run python -m digital_twin.preprocess.lidar --input data/raw/indoor_work_zone.pcd
uv run python -m digital_twin.preprocess.lidar --input data/raw/indoor_work_zone.pcd --output-dir data/processed --voxel-size 0.05
```

### `digital_twin.preprocess.cameras`

Preprocesses monocular and stereo imagery (undistortion, rectification, disparity, segmentation). Stub.

```bash
uv run python -m digital_twin.preprocess.cameras --config configs/default.yaml
```

### `digital_twin.fusion.fuse_sensors`

Registers and fuses LiDAR with camera-derived geometry into a twin. Stub.

```bash
uv run python -m digital_twin.fusion.fuse_sensors --config configs/default.yaml
```

### `digital_twin.export.opendrive`

Extracts road centerline and lane widths from a ground point cloud, writes an OpenDRIVE (`.xodr`) map, or inspects an existing file.

```bash
uv run python -m digital_twin.export.opendrive \
  --ground data/processed/indoor_work_zone_ground.pcd \
  --output outputs/workzone_ground.xodr

uv run python -m digital_twin.export.opendrive --input outputs/workzone_ground.xodr
```

### `digital_twin.export.mesh`

Reconstructs a mesh from cleaned point cloud(s), writes an intermediate OBJ, then uses headless Blender to export CARLA-ready FBX to `data/mesh/`.

```bash
uv run python -m digital_twin.export.mesh \
  --input data/processed/indoor_work_zone_ground.pcd data/processed/indoor_work_zone_non_ground.pcd

uv run python -m digital_twin.export.mesh \
  --input data/processed/indoor_work_zone_downsampled.pcd \
  --name indoor_work_zone --skip-fbx
```

### `scripts/blender/import_obj_export_fbx.py`

Blender-side OBJ import and FBX export invoked by `digital_twin.export.mesh`.

```bash
export DIGITAL_TWIN_INPUT_OBJ=/absolute/path/to/mesh.obj
export DIGITAL_TWIN_OUTPUT_FBX=/absolute/path/to/mesh.fbx
blender --background --python scripts/blender/import_obj_export_fbx.py
```

### `digital_twin.export.carla`

Aligns an FBX mesh and OpenDRIVE map with ICP, stages a CARLA package, and optionally imports assets into CARLA's Unreal Editor (static meshes + OpenDrive actor for spawn/route logic).

```bash
uv run python -m digital_twin.export.carla \
  --fbx data/mesh/indoor_work_zone.fbx \
  --xodr outputs/workzone_ground.xodr \
  --mesh data/mesh/indoor_work_zone.obj \
  --map-name workzone \
  --skip-unreal

# With CARLA source checkout and Unreal import:
export UNREAL_EDITOR=/path/to/UnrealEditor-Cmd
export UNREAL_PROJECT=/path/to/CarlaUE4/CarlaUE4.uproject

uv run python -m digital_twin.export.carla \
  --fbx data/mesh/indoor_work_zone.fbx \
  --xodr outputs/workzone_ground.xodr \
  --mesh data/mesh/indoor_work_zone.obj \
  --carla-root /path/to/carla \
  --map-name workzone
```

### `scripts/unreal/import_carla_environment.py`

CARLA Unreal Editor script invoked by `digital_twin.export.carla` to import FBX static meshes and register the aligned OpenDRIVE map.

```bash
export DIGITAL_TWIN_INPUT_FBX=/absolute/path/to/map.fbx
export DIGITAL_TWIN_INPUT_XODR=/absolute/path/to/map.xodr
export DIGITAL_TWIN_MAP_NAME=workzone
export DIGITAL_TWIN_ALIGNMENT_JSON=/absolute/path/to/alignment.json
UnrealEditor-Cmd /path/to/CarlaUE4.uproject \
  -ExecutePythonScript=scripts/unreal/import_carla_environment.py \
  -stdout -unattended -nosplash
```
