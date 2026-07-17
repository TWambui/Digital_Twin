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

### 2026-07-17 — CARLA export: removed ICP, fixed ground capture, tuned mesh

Investigated three reported defects: the staged JSON not matching CARLA's
requirement, a cluttered mesh, and mesh/`.xodr` misalignment in the generated map.

**The ICP alignment was the cause of the misalignment, not a failed cure.**
`export/opendrive.py` derives the `.xodr` from the same ground cloud that
`export/mesh.py` meshes, and its internal PCA road frame round-trips back to
world XY before writing. The two artifacts already shared a frame; the correct
transform was identity. The old code instead registered the 1-D OpenDRIVE
centerline against the 2-D mesh ground sheet — degenerate in X, Y and yaw — and
applied the result twice (baked into the `.xodr`, then again as the Unreal actor
transform), with a 100x unit error (centimetre translation added to metre
coordinates). Measured: the staged road's first geometry sat at x=4.161, y=0.890
against an input of x=3.870, y=1.810 — displaced by exactly the manifest's
(+0.298, -0.936). All alignment machinery removed; the `.xodr` is now copied
verbatim and the staged file is byte-identical to its input.

**Ground segmentation under-captured, but not for the reason assumed.** The
scene is an indoor room (5.3 x 12.8 x 2.7 m) whose cloud is 57% near-vertical
surfaces, so a low ground *fraction* is legitimate and is not by itself a fault
signal. The real evidence is spatial: at `ground_distance_threshold: 0.02` the
ground spanned only y[-1.44, 2.87] — 4.3 m of a 12.8 m scene — because the
fitted plane (tilted 3.65 deg from +Z) drifts off the floor beyond a 2 cm
tolerance. Threshold sweep:

| threshold | ground pts | y-span captured |
|-----------|-----------|-----------------|
| 0.02 | 2538 (5.4%) | 4.3 m |
| 0.05 | 3836 (8.2%) | 11.2 m |
| 0.08 | 5118 (10.9%) | 10.9 m |
| 0.30 | 12706 (27.1%) | 12.8 m |

0.05 is the elbow: near-full coverage with minimal wall-bottom contamination.
Adopted as the default. Ground now spans 88% of y and 94% of x, and
`preprocess_lidar` prints that coverage and raises instead of silently writing
an empty ground cloud.

**Mesh: two of three assumed clutter causes were negligible on this data.**
Measured against the baseline mesh (138k verts / 275k tris): extrapolated
balloon shell was only 0.2% of vertices, and floating islands under 100
triangles only 0.3% of triangles. Both are now removed anyway (bbox crop,
`cluster_connected_triangles` cull) as cheap insurance, but they were not the
problem. Raising `density_quantile` from 0.01 to 0.05 was actively **harmful**:
it punched holes in real surface, driving max scan-to-mesh distance from 173 cm
to 493 cm while leaving the median unchanged. Kept at 0.01. The real win was
`poisson_depth` 9 -> 8: depth 9 gives a 2.5 cm leaf against 5 cm point spacing,
i.e. it resolves finer than the data and fits noise. Result: 49,655 verts /
98,856 tris (-64%), 113 connected components -> 3, zero vertices outside the
scan bbox, mean scan-to-mesh 1.19 cm (vs 0.98 cm for the noise-fitting depth 9).

**Structural ground/objects mesh split: tried, rejected.** Meshing ground via
alpha shape and objects via Poisson, then combining, measured *worse* than the
single merged Poisson (mean 1.58 vs 1.19 cm, max 515 vs 173 cm). Its claimed
benefit — objects not welded to the floor — is topological and not visible in
these metrics. Not adopted; revisit only with visual inspection.

**FBX round-trip (Blender 4.x via snap).** OBJ (Z-up, cm) exports to an FBX that
reads back Y-up: OBJ bbox lo/hi [-78.2, -838.4, -8.9]/[450.8, 286.2, 258.6]
becomes [-78.2, -258.6, -838.4]/[450.8, 8.9, 286.2]. Consistent with Blender
writing the FBX standard's Y-up convention, which Unreal converts back on
import — so probably correct, but it compounds with CARLA's own Y-negation when
parsing the `.xodr`. **Needs visual confirmation in Unreal.**

Still open: `opendrive.py` reports a 21.6 m road length for a 12.8 m room (the
polyline centerline zigzags) and left/right lane half-widths that are provably
always equal (both 2.016 m). Colourisation remains unimplemented —
`fusion/fuse_sensors.py` is still a stub and the raw cloud carries `intensity`
but no RGB.
