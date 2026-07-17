# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Commands

Environment is `uv` on **Python 3.8** (pinned in `.python-version`; `requires-python = ">=3.8,<3.9"`). This constrains syntax and typing: use `typing.List`/`Dict`/`Optional`, not PEP 585/604 builtins, unless the module has `from __future__ import annotations` (only `export/opendrive.py` and `export/carla.py` do).

```bash
uv sync                      # core deps
uv sync --all-extras         # + stereo (scikit-image), segmentation (SAM), depth (timm)
```

Run pipeline modules as modules, never by file path (see `.cursor/rules/file-organization.mdc`):

```bash
uv run python -m digital_twin.<subpackage>.<module> --help
```

README.md holds the canonical run command for every module and script — read it before inventing an invocation.

**There is no test suite and no linter configured.** `tests/` contains only a `.gitkeep`; pytest is not a dependency. Per `.cursor/rules/testing.mdc`, before claiming anything works you must actually run it: prefer a real run against a small input from `data/`, and treat `uv run python -m py_compile <file>` as the bare floor, not the goal. Report exactly what you ran and its output; if a stage needs Blender, CARLA, or Unreal that you cannot invoke, say so explicitly rather than asserting it should work.

## Architecture

A staged, file-based pipeline that turns raw sensor captures into a CARLA-importable map. Stages do **not** call each other in-process — each is a standalone CLI whose output artifact on disk is the next stage's input. `main.py` `--stage` only prints a message; it dispatches nothing.

```
data/raw/*.pcd
  → preprocess.lidar     → data/processed/{stem}_{ground,non_ground,downsampled}.pcd
  → export.opendrive     → outputs/*.xodr        (from the ground cloud)
  → export.mesh          → data/mesh/{stem}.obj  → Blender → {stem}.fbx
  → export.carla         → stages a CARLA package (FBX + XODR + descriptor), imports into Unreal
```

The `.xodr` and the mesh are both derived from the same processed clouds, so they **already share an origin and orientation** — `export.carla` performs no registration between them and copies the `.xodr` verbatim. An earlier version ICP-aligned the OpenDRIVE centerline to the mesh; that was degenerate (a 1-D curve against a 2-D sheet) and was the *cause* of the mesh/road misalignment rather than its cure. Do not reintroduce alignment unless an externally-surveyed `.xodr` is added, and then register ground-cloud against mesh, never centerline against sheet.

`preprocess/lidar.py` is the substantive front end: statistical outlier removal → voxel downsample → connected-component labelling into noise/main/solitary → RANSAC ground-plane segmentation that retries planes until one is near-horizontal (`ground_max_normal_angle_deg`). The ground/non-ground split is the fork in the pipeline: ground feeds road geometry, both feed the mesh.

`preprocess/cameras.py` and `fusion/fuse_sensors.py` are ~33-line **stubs** — argparse scaffolding only, no implementation. The camera and fusion branches of the pipeline do not exist yet.

### Crossing into host applications

Two stages shell out to external binaries that cannot import this package. The protocol is **absolute paths passed via `DIGITAL_TWIN_*` environment variables**, since neither host accepts ordinary argv:

- `export/mesh.py` → `blender --background --python scripts/blender/import_obj_export_fbx.py`, via `DIGITAL_TWIN_INPUT_OBJ` / `DIGITAL_TWIN_OUTPUT_FBX`. Blender binary resolves from `--blender-binary`, then the `BLENDER` env var, then `PATH`.
- `export/carla.py` → `UnrealEditor-Cmd -ExecutePythonScript=scripts/unreal/import_carla_environment.py`, via `DIGITAL_TWIN_INPUT_FBX` / `_INPUT_XODR` / `_MAP_NAME` / `_CARLA_MAPS_PATH`. Needs `UNREAL_EDITOR` and `UNREAL_PROJECT` (kept in `.env`, gitignored).

Scripts under `scripts/blender/` and `scripts/unreal/` run inside their host's interpreter. They import `bpy` / `unreal`, which do not exist in this venv — those are the sanctioned function-local lazy imports under `.cursor/rules/dependancies.mdc`. Both stages take a `--skip-fbx` / `--skip-unreal` flag so the pure-Python part is runnable without the host installed; use these when verifying.

### Units

Meshes are scaled **meters → centimeters** (`mesh.scale: 100.0`) for CARLA/Unreal — Unreal's `Vector` is always centimeters. The `.xodr` stays in **meters**, which is what CARLA's OpenDRIVE parser expects; `export/carla.py` copies it verbatim and applies no transform. Nothing on disk declares the mesh's units, so the OBJ/FBX being in centimeters is a convention carried only by `mesh.scale`.

### Config

`configs/default.yaml` is the intended settings surface, but **nothing loads it** — there is no YAML dependency and no config loader. `--config` is an unused argparse default in `main.py` and the two stubs; every real module takes its parameters as individual CLI flags with defaults duplicated in Python. Do not assume editing the YAML changes behavior. If wiring up a real loader, that is a design change worth raising first.

## Working conventions

`.cursor/rules/*.mdc` are always-apply rules and govern here. The load-bearing ones:

- **safe-editing**: existing files are protected. Before modifying, deleting, or rewriting one, present (a) what exists, (b) the proposed change, (c) why — and wait for explicit confirmation. Never silently replace a working implementation with a version you prefer; propose it as an alternative. Exempt but must be reported after: syntax fixes, import/dependency fixes, typos in strings/comments.
- **documentation**: README.md is *only* run commands + a one-line purpose per script. Research notes, environment details, and the running log go in `docs/research_procedure.md` — keep that updated as work progresses.
- **dependencies**: check `pyproject.toml` and the file's existing imports before adding anything; prefer stdlib; never introduce a second library for a role already filled (Open3D owns geometry, pyxodr reads OpenDRIVE, scenariogeneration writes it). New deps go in `pyproject.toml` and must be called out in your summary.
- **file-organization**: pipeline logic under `src/digital_twin/{preprocess,fusion,export}/`; standalone one-off tools in `scripts/`. Extend an existing file of matching scope rather than adding a new one. No new top-level directories without asking.
- Every function and class needs a docstring covering purpose, parameters, and return value — match the existing NumPy-style format.

`data/`, `models/checkpoints/`, and `outputs/` are gitignored except for `.gitkeep`; sensor captures and weights never get committed.
