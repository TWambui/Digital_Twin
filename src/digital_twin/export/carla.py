"""Assemble CARLA simulation environments from FBX meshes and OpenDRIVE maps."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
from pathlib import Path
from typing import Dict, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "data" / "carla"
DEFAULT_UNREAL_SCRIPT = PROJECT_ROOT / "scripts/unreal/import_carla_environment.py"


def write_package_descriptor(
    output_path: Path,
    map_name: str,
    use_carla_materials: bool = True,
) -> Path:
    """
    Write the CARLA package descriptor consumed by ``make import``.

    CARLA discovers importable content by scanning for this JSON descriptor;
    without it ``make import`` finds nothing to ingest. Paths are recorded
    relative to the descriptor, as CARLA resolves them against its location.

    Parameters
    ----------
    output_path : Path
        Destination JSON file.
    map_name : str
        CARLA map package name; also the FBX and OpenDRIVE file stem.
    use_carla_materials : bool
        If True, CARLA applies its own semantic materials by mesh-name prefix
        rather than the materials carried in the FBX.

    Returns
    -------
    Path
        Path to the written descriptor.
    """
    descriptor = {
        "maps": [
            {
                "name": map_name,
                "source": f"./{map_name}.fbx",
                "use_carla_materials": use_carla_materials,
                "xodr": f"./{map_name}.xodr",
            }
        ],
        "props": [],
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as handle:
        json.dump(descriptor, handle, indent=2)
    return output_path


def stage_carla_package(
    fbx_path: Path,
    xodr_path: Path,
    output_dir: Path,
    map_name: str,
) -> Dict[str, Path]:
    """
    Stage FBX, OpenDRIVE, and package descriptor files for CARLA ingestion.

    The OpenDRIVE file is copied verbatim: it is derived from the same point
    cloud as the mesh and is therefore already in the mesh coordinate frame.

    Parameters
    ----------
    fbx_path : Path
        Environment FBX mesh.
    xodr_path : Path
        OpenDRIVE file in meters.
    output_dir : Path
        Destination package directory.
    map_name : str
        CARLA map package name.

    Returns
    -------
    Dict[str, Path]
        Paths keyed by ``fbx``, ``xodr``, ``descriptor``, and ``package_dir``.
    """
    package_dir = output_dir / map_name
    package_dir.mkdir(parents=True, exist_ok=True)

    staged_fbx = package_dir / f"{map_name}.fbx"
    staged_xodr = package_dir / f"{map_name}.xodr"

    shutil.copy2(fbx_path, staged_fbx)
    if xodr_path.resolve() != staged_xodr.resolve():
        shutil.copy2(xodr_path, staged_xodr)
    descriptor = write_package_descriptor(package_dir / f"{map_name}.json", map_name)

    return {
        "fbx": staged_fbx,
        "xodr": staged_xodr,
        "descriptor": descriptor,
        "package_dir": package_dir,
    }


def stage_carla_import_folder(
    fbx_path: Path,
    xodr_path: Path,
    carla_root: Path,
    map_name: str,
) -> Dict[str, Path]:
    """
    Copy assets into CARLA's ``Import/{map_name}`` folder for ``make import``.

    The package descriptor is written alongside the assets, since ``make
    import`` locates work by scanning for descriptor JSON files.

    Parameters
    ----------
    fbx_path : Path
        Environment FBX mesh.
    xodr_path : Path
        OpenDRIVE file in meters.
    carla_root : Path
        Root directory of a CARLA source checkout.
    map_name : str
        CARLA map package name.

    Returns
    -------
    Dict[str, Path]
        Paths keyed by ``fbx``, ``xodr``, ``descriptor``, and ``import_dir``.
    """
    import_dir = carla_root / "Import" / map_name
    import_dir.mkdir(parents=True, exist_ok=True)

    staged_fbx = import_dir / f"{map_name}.fbx"
    staged_xodr = import_dir / f"{map_name}.xodr"
    shutil.copy2(fbx_path, staged_fbx)
    shutil.copy2(xodr_path, staged_xodr)
    descriptor = write_package_descriptor(import_dir / f"{map_name}.json", map_name)

    return {
        "fbx": staged_fbx,
        "xodr": staged_xodr,
        "descriptor": descriptor,
        "import_dir": import_dir,
    }


def resolve_unreal_paths(
    unreal_editor: Optional[Path],
    unreal_project: Optional[Path],
) -> Tuple[Path, Path]:
    """
    Resolve CARLA Unreal Editor paths from arguments or environment.

    Parameters
    ----------
    unreal_editor : Optional[Path]
        Path to ``UnrealEditor`` or ``UnrealEditor-Cmd``.
    unreal_project : Optional[Path]
        Path to the CARLA ``CarlaUE4.uproject`` file.

    Returns
    -------
    Tuple[Path, Path]
        Resolved editor and project paths.

    Raises
    ------
    ValueError
        If either path is missing or does not exist.
    """
    editor = unreal_editor or os.environ.get("UNREAL_EDITOR")
    project = unreal_project or os.environ.get("UNREAL_PROJECT")

    if not editor or not project:
        raise ValueError(
            "CARLA Unreal Editor paths are required. Set UNREAL_EDITOR and "
            "UNREAL_PROJECT or pass --unreal-editor and --unreal-project."
        )

    editor_path = Path(editor).expanduser()
    project_path = Path(project).expanduser()
    if not editor_path.is_file():
        raise ValueError(f"Unreal Editor binary not found: {editor_path}")
    if not project_path.is_file():
        raise ValueError(f"Unreal project file not found: {project_path}")
    return editor_path, project_path


def import_carla_environment_via_unreal(
    fbx_path: Path,
    xodr_path: Path,
    map_name: str,
    unreal_editor: Path,
    unreal_project: Path,
    unreal_script: Path = DEFAULT_UNREAL_SCRIPT,
    carla_maps_path: str = "/Game/Carla/Maps",
) -> None:
    """
    Import FBX and OpenDRIVE assets into CARLA through Unreal Editor Python.

    Parameters
    ----------
    fbx_path : Path
        Environment FBX mesh.
    xodr_path : Path
        OpenDRIVE file.
    map_name : str
        CARLA map package name.
    unreal_editor : Path
        Path to ``UnrealEditor-Cmd``.
    unreal_project : Path
        Path to ``CarlaUE4.uproject``.
    unreal_script : Path
        Unreal-side import script.
    carla_maps_path : str
        UE content root for CARLA maps.

    Raises
    ------
    RuntimeError
        If the Unreal subprocess fails.
    """
    if not unreal_script.is_file():
        raise ValueError(f"Unreal import script not found: {unreal_script}")

    env = os.environ.copy()
    env["DIGITAL_TWIN_INPUT_FBX"] = str(fbx_path.resolve())
    env["DIGITAL_TWIN_INPUT_XODR"] = str(xodr_path.resolve())
    env["DIGITAL_TWIN_MAP_NAME"] = map_name
    env["DIGITAL_TWIN_CARLA_MAPS_PATH"] = carla_maps_path

    cmd = [
        str(unreal_editor),
        str(unreal_project),
        f"-ExecutePythonScript={unreal_script.resolve()}",
        "-stdout",
        "-unattended",
        "-nosplash",
    ]
    print(f"Running CARLA Unreal import: {' '.join(cmd)}")
    result = subprocess.run(cmd, env=env, check=False)
    if result.returncode != 0:
        raise RuntimeError(
            f"CARLA Unreal import failed with exit code {result.returncode}"
        )


def build_carla_environment(
    fbx_path: Path,
    xodr_path: Path,
    map_name: str,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    carla_root: Optional[Path] = None,
    unreal_editor: Optional[Path] = None,
    unreal_project: Optional[Path] = None,
    unreal_script: Path = DEFAULT_UNREAL_SCRIPT,
    carla_maps_path: str = "/Game/Carla/Maps",
    skip_unreal: bool = False,
) -> Dict[str, Path]:
    """
    Stage a CARLA map package and optionally import it into Unreal.

    The mesh and the OpenDRIVE map are both derived from the same processed
    point cloud, so they already share an origin and orientation and no
    registration between them is performed. The mesh carries the
    meters-to-centimeters scale applied by ``export.mesh``; the ``.xodr`` is
    copied verbatim in meters, which is what CARLA expects.

    Steps:
    1. Stage a CARLA map package (FBX, OpenDRIVE, descriptor) under ``output_dir``.
    2. Optionally copy assets into ``CARLA/Import`` or invoke Unreal import.

    Parameters
    ----------
    fbx_path : Path
        Environment FBX mesh for CARLA visuals.
    xodr_path : Path
        Source OpenDRIVE file for driving logic, in meters.
    map_name : str
        CARLA map package name.
    output_dir : Path
        Directory for staged packages.
    carla_root : Optional[Path]
        CARLA source root for ``Import/{map_name}`` staging.
    unreal_editor : Optional[Path]
        Path to ``UnrealEditor-Cmd`` for direct import.
    unreal_project : Optional[Path]
        Path to ``CarlaUE4.uproject``.
    unreal_script : Path
        Unreal-side import script.
    carla_maps_path : str
        UE content root for CARLA maps.
    skip_unreal : bool
        If True, skip Unreal import and only stage assets.

    Returns
    -------
    Dict[str, Path]
        Paths to staged outputs and optional CARLA import locations.
    """
    if not fbx_path.is_file():
        raise ValueError(f"FBX file not found: {fbx_path}")
    if not xodr_path.is_file():
        raise ValueError(f"OpenDRIVE file not found: {xodr_path}")

    outputs = stage_carla_package(
        fbx_path=fbx_path,
        xodr_path=xodr_path,
        output_dir=output_dir,
        map_name=map_name,
    )

    print(f"Staged package: {outputs['package_dir']}")
    print(f"Package descriptor: {outputs['descriptor']}")

    if carla_root is not None:
        import_paths = stage_carla_import_folder(
            fbx_path=fbx_path,
            xodr_path=xodr_path,
            carla_root=carla_root,
            map_name=map_name,
        )
        outputs.update(import_paths)
        print(f"CARLA Import folder: {import_paths['import_dir']}")
        print(
            f'Run `make import ARGS="--package={map_name}"` from the CARLA root to ingest.'
        )

    if not skip_unreal:
        editor_path, project_path = resolve_unreal_paths(unreal_editor, unreal_project)
        import_carla_environment_via_unreal(
            fbx_path=outputs["fbx"],
            xodr_path=outputs["xodr"],
            map_name=map_name,
            unreal_editor=editor_path,
            unreal_project=project_path,
            unreal_script=unreal_script,
            carla_maps_path=carla_maps_path,
        )

    return outputs


def parse_args() -> argparse.Namespace:
    """
    Parse command-line arguments for CARLA environment assembly.

    Returns
    -------
    argparse.Namespace
        Parsed CLI arguments.
    """
    parser = argparse.ArgumentParser(
        description="Combine FBX mesh and OpenDRIVE map into a CARLA environment."
    )
    parser.add_argument("--fbx", type=Path, required=True, help="Environment FBX mesh.")
    parser.add_argument("--xodr", type=Path, required=True, help="OpenDRIVE map file.")
    parser.add_argument(
        "--map-name",
        type=str,
        default=None,
        help="CARLA map package name (default: FBX stem).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory for staged CARLA packages.",
    )
    parser.add_argument(
        "--carla-root",
        type=Path,
        default=None,
        help="CARLA source root for Import/{map_name} staging.",
    )
    parser.add_argument(
        "--unreal-editor",
        type=Path,
        default=None,
        help="Path to UnrealEditor-Cmd (or set UNREAL_EDITOR).",
    )
    parser.add_argument(
        "--unreal-project",
        type=Path,
        default=None,
        help="Path to CarlaUE4.uproject (or set UNREAL_PROJECT).",
    )
    parser.add_argument(
        "--unreal-script",
        type=Path,
        default=DEFAULT_UNREAL_SCRIPT,
        help="Unreal-side CARLA import script.",
    )
    parser.add_argument(
        "--carla-maps-path",
        type=str,
        default="/Game/Carla/Maps",
        help="UE content root for CARLA maps.",
    )
    parser.add_argument(
        "--skip-unreal",
        action="store_true",
        help="Stage assets only; skip Unreal import.",
    )
    return parser.parse_args()


def main() -> None:
    """Run CARLA environment assembly from the command line."""
    args = parse_args()
    map_name = args.map_name or args.fbx.stem
    build_carla_environment(
        fbx_path=args.fbx,
        xodr_path=args.xodr,
        map_name=map_name,
        output_dir=args.output_dir,
        carla_root=args.carla_root,
        unreal_editor=args.unreal_editor,
        unreal_project=args.unreal_project,
        unreal_script=args.unreal_script,
        carla_maps_path=args.carla_maps_path,
        skip_unreal=args.skip_unreal,
    )


if __name__ == "__main__":
    main()
