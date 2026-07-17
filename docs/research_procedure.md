# Research Procedure

Living research document for the digital twin pipeline. Update this file as work progresses (not README.md).

## Environment

| Item | Value |
|------|-------|
| Python | 3.8 (`.python-version`) |
| Package manager | uv |
| Core geometry | Open3D 0.18 |
| OpenDRIVE I/O | pyxodr |
| Segmentation | Ultralytics (SAM / SAM2) |
| Deep learning | PyTorch 2.3.1 |

```bash
uv sync
uv sync --extra stereo
uv sync --extra segmentation
uv sync --extra depth
uv sync --all-extras
```

## Phases

### Phase 0 — Bootstrap

- [x] Initialize uv project on Python 3.8
- [x] Pin core dependencies
- [ ] Collect sensor calibration files
- [ ] Define coordinate frame convention
- [ ] Place raw data under `data/raw/`

### Phase 1 — Data ingestion

**LiDAR:** place scans in `data/raw/lidar/`, run `digital_twin.preprocess.lidar`, inspect in Open3D.

**Monocular:** place images in `data/raw/mono/`, undistort, optionally run Ultralytics SAM.

**Stereo:** place pairs in `data/raw/stereo/left/` and `data/raw/stereo/right/`, rectify and compute depth.

**OpenDRIVE:** place `.xodr` in `data/raw/opendrive/`, parse with `digital_twin.export.opendrive`.

### Phase 2 — Sensor fusion

Registration, colorization, meshing, semantic overlay → `outputs/`.

### Phase 3 — Digital twin assembly

Combine mesh, semantics, and road graph; validate and version outputs.

## Research log

### 2026-06-11 — Project initialization

- uv project with Open3D, pyxodr, Ultralytics, PyTorch 2.3.1.
- Pipeline source moved to `src/digital_twin/`.
- LiDAR snippet from former `utils/data_preporcess.py` consolidated into `preprocess/lidar.py`.
