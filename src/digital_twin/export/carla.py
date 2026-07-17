"""Assemble CARLA simulation environments from FBX meshes and OpenDRIVE maps."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import open3d as o3d
from pyxodr.road_objects.network import RoadNetwork

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "data" / "carla"
DEFAULT_UNREAL_SCRIPT = PROJECT_ROOT / "scripts/unreal/import_carla_environment.py"


@dataclass
class AlignmentResult:
    """
    ICP alignment between an OpenDRIVE centerline and a mesh point cloud.

    Parameters
    ----------
    transformation : np.ndarray
        4x4 rigid transform mapping OpenDRIVE coordinates into mesh coordinates.
    fitness : float
        ICP inlier ratio in [0, 1].
    rmse : float
        Root-mean-square error of inlier correspondences.
    units : str
        Coordinate units used during registration (``centimeters`` or ``meters``).
    """

    transformation: np.ndarray
    fitness: float
    rmse: float
    units: str = "centimeters"

    def opendrive_actor_transform(self) -> Dict[str, List[float]]:
        """
        Convert the alignment matrix into CARLA/Unreal actor transform fields.

        Returns
        -------
        Dict[str, List[float]]
            ``location`` and ``rotation`` lists for the OpenDRIVE actor.
        """
        rotation = self.transformation[:3, :3]
        translation = self.transformation[:3, 3]
        yaw = float(np.degrees(np.arctan2(rotation[1, 0], rotation[0, 0])))
        pitch = float(np.degrees(np.arctan2(-rotation[2, 0], np.hypot(rotation[2, 1], rotation[2, 2]))))
        roll = float(np.degrees(np.arctan2(rotation[2, 1], rotation[2, 2])))
        return {
            "location": [float(translation[0]), float(translation[1]), float(translation[2])],
            "rotation": [pitch, yaw, roll],
        }


def sample_opendrive_centerline(
    xodr_path: Path,
    mesh_scale: float = 100.0,
) -> np.ndarray:
    """
    Sample the OpenDRIVE reference centerline as a 3D point cloud.

    Parameters
    ----------
    xodr_path : Path
        Source ``.xodr`` file.
    mesh_scale : float
        Scale factor applied to convert OpenDRIVE meters into mesh units.

    Returns
    -------
    np.ndarray
        Nx3 centerline points in mesh coordinate units.
    """
    network = RoadNetwork(str(xodr_path))
    roads = network.get_roads()
    if not roads:
        raise ValueError(f"No roads found in OpenDRIVE file: {xodr_path}")

    points: List[np.ndarray] = []
    for road in roads:
        reference = np.asarray(road.reference_line, dtype=float)
        if reference.ndim != 2 or reference.shape[1] != 2:
            continue
        z_values = np.asarray(road.z_coordinates, dtype=float)
        if len(z_values) == len(reference):
            z_column = z_values * mesh_scale
        else:
            z_column = np.zeros(len(reference), dtype=float)
        scaled_xy = reference * mesh_scale
        points.append(np.column_stack([scaled_xy, z_column]))

    if not points:
        raise ValueError(f"Could not sample a centerline from: {xodr_path}")

    return np.vstack(points)


def sample_mesh_surface_points(
    mesh_path: Path,
    max_points: int = 5000,
    ground_quantile: float = 0.35,
) -> np.ndarray:
    """
    Sample mesh surface points, emphasizing the ground footprint for ICP.

    Parameters
    ----------
    mesh_path : Path
        Mesh file readable by Open3D (OBJ recommended).
    max_points : int
        Number of uniformly sampled surface points.
    ground_quantile : float
        Keep points below this Z quantile to focus on drivable surfaces.

    Returns
    -------
    np.ndarray
        Nx3 sampled mesh points in mesh coordinate units.
    """
    mesh = o3d.io.read_triangle_mesh(str(mesh_path))
    if len(mesh.vertices) == 0:
        raise ValueError(f"No vertices found in mesh: {mesh_path}")

    mesh.compute_vertex_normals()
    pcd = mesh.sample_points_uniformly(number_of_points=max_points)
    points = np.asarray(pcd.points)
    if len(points) == 0:
        raise ValueError(f"Could not sample points from mesh: {mesh_path}")

    z_cutoff = np.quantile(points[:, 2], ground_quantile)
    ground_points = points[points[:, 2] <= z_cutoff]
    if len(ground_points) >= 50:
        return ground_points
    return points


def align_opendrive_to_mesh(
    xodr_path: Path,
    mesh_path: Path,
    mesh_scale: float = 100.0,
    max_correspondence_distance: float = 50.0,
    max_iterations: int = 50,
    max_mesh_points: int = 5000,
) -> AlignmentResult:
    """
    Register the OpenDRIVE centerline to the mesh using ICP.

    OpenDRIVE coordinates are scaled into mesh units before registration so
    the resulting transform aligns lane geometry with the imported FBX mesh.

    Parameters
    ----------
    xodr_path : Path
        Source ``.xodr`` file in meters.
    mesh_path : Path
        Mesh file used as the ICP target (typically OBJ or FBX export).
    mesh_scale : float
        Scale factor from OpenDRIVE meters to mesh units.
    max_correspondence_distance : float
        Maximum correspondence distance in mesh units.
    max_iterations : int
        Maximum ICP iterations.
    max_mesh_points : int
        Surface sample count taken from the mesh.

    Returns
    -------
    AlignmentResult
        Rigid transform and ICP quality metrics.
    """
    source_points = sample_opendrive_centerline(xodr_path, mesh_scale=mesh_scale)
    target_points = sample_mesh_surface_points(mesh_path, max_points=max_mesh_points)

    if len(source_points) < 3 or len(target_points) < 3:
        raise ValueError("Need at least three points in both source and target clouds.")

    source = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(source_points))
    target = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(target_points))

    registration = o3d.pipelines.registration.registration_icp(
        source,
        target,
        max_correspondence_distance,
        np.eye(4),
        o3d.pipelines.registration.TransformationEstimationPointToPoint(),
        o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=max_iterations),
    )

    return AlignmentResult(
        transformation=registration.transformation,
        fitness=float(registration.fitness),
        rmse=float(registration.inlier_rmse),
        units="centimeters" if mesh_scale != 1.0 else "meters",
    )


def transform_opendrive_file(
    xodr_path: Path,
    transformation: np.ndarray,
    output_path: Path,
) -> Path:
    """
    Apply a rigid XY transform to all OpenDRIVE plan-view geometries.

    Parameters
    ----------
    xodr_path : Path
        Source ``.xodr`` file.
    transformation : np.ndarray
        4x4 rigid transform mapping original coordinates into aligned space.
    output_path : Path
        Destination aligned ``.xodr`` file.

    Returns
    -------
    Path
        Path to the aligned ``.xodr`` file.
    """
    rotation = transformation[:3, :3]
    translation = transformation[:3, 3]
    yaw_delta = float(np.arctan2(rotation[1, 0], rotation[0, 0]))

    tree = ET.parse(str(xodr_path))
    root = tree.getroot()
    for geometry in root.iter("geometry"):
        x_value = float(geometry.get("x", "0"))
        y_value = float(geometry.get("y", "0"))
        heading = float(geometry.get("hdg", "0"))

        original = np.array([x_value, y_value, 0.0, 1.0], dtype=float)
        transformed = transformation @ original
        geometry.set("x", f"{transformed[0]:.8f}")
        geometry.set("y", f"{transformed[1]:.8f}")
        geometry.set("hdg", f"{heading + yaw_delta:.8f}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    tree.write(str(output_path), encoding="utf-8", xml_declaration=True)
    return output_path


def write_alignment_manifest(
    alignment: AlignmentResult,
    output_path: Path,
    map_name: str,
    xodr_path: Path,
    mesh_path: Path,
) -> Path:
    """
    Write ICP alignment metadata for CARLA import scripts.

    Parameters
    ----------
    alignment : AlignmentResult
        ICP registration result.
    output_path : Path
        Destination JSON file.
    map_name : str
        CARLA map package name.
    xodr_path : Path
        Source OpenDRIVE file used for alignment.
    mesh_path : Path
        Mesh file used as the ICP target.

    Returns
    -------
    Path
        Path to the written manifest.
    """
    manifest = {
        "map_name": map_name,
        "xodr_source": str(xodr_path.resolve()),
        "mesh_source": str(mesh_path.resolve()),
        "units": alignment.units,
        "fitness": alignment.fitness,
        "rmse": alignment.rmse,
        "transform_4x4": alignment.transformation.tolist(),
        "opendrive_actor_transform": alignment.opendrive_actor_transform(),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2)
    return output_path


def stage_carla_package(
    fbx_path: Path,
    aligned_xodr_path: Path,
    alignment_manifest_path: Path,
    output_dir: Path,
    map_name: str,
) -> Dict[str, Path]:
    """
    Stage FBX, aligned OpenDRIVE, and manifest files for CARLA ingestion.

    Parameters
    ----------
    fbx_path : Path
        Environment FBX mesh.
    aligned_xodr_path : Path
        ICP-aligned OpenDRIVE file (may already live in the package dir).
    alignment_manifest_path : Path
        JSON manifest describing the ICP transform.
    output_dir : Path
        Destination package directory.
    map_name : str
        CARLA map package name.

    Returns
    -------
    Dict[str, Path]
        Paths keyed by ``fbx``, ``xodr``, and ``manifest``.
    """
    package_dir = output_dir / map_name
    package_dir.mkdir(parents=True, exist_ok=True)

    staged_fbx = package_dir / f"{map_name}.fbx"
    staged_xodr = package_dir / f"{map_name}.xodr"
    staged_manifest = package_dir / "alignment.json"

    shutil.copy2(fbx_path, staged_fbx)
    if aligned_xodr_path.resolve() != staged_xodr.resolve():
        shutil.copy2(aligned_xodr_path, staged_xodr)
    if alignment_manifest_path.resolve() != staged_manifest.resolve():
        shutil.copy2(alignment_manifest_path, staged_manifest)

    return {
        "fbx": staged_fbx,
        "xodr": staged_xodr,
        "manifest": staged_manifest,
        "package_dir": package_dir,
    }


def stage_carla_import_folder(
    fbx_path: Path,
    aligned_xodr_path: Path,
    carla_root: Path,
    map_name: str,
) -> Dict[str, Path]:
    """
    Copy assets into CARLA's ``Import/{map_name}`` folder for ``make import``.

    Parameters
    ----------
    fbx_path : Path
        Environment FBX mesh.
    aligned_xodr_path : Path
        ICP-aligned OpenDRIVE file.
    carla_root : Path
        Root directory of a CARLA source checkout.
    map_name : str
        CARLA map package name.

    Returns
    -------
    Dict[str, Path]
        Paths keyed by ``fbx``, ``xodr``, and ``import_dir``.
    """
    import_dir = carla_root / "Import" / map_name
    import_dir.mkdir(parents=True, exist_ok=True)

    staged_fbx = import_dir / f"{map_name}.fbx"
    staged_xodr = import_dir / f"{map_name}.xodr"
    shutil.copy2(fbx_path, staged_fbx)
    shutil.copy2(aligned_xodr_path, staged_xodr)

    return {
        "fbx": staged_fbx,
        "xodr": staged_xodr,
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
    alignment_manifest: Path,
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
        Aligned OpenDRIVE file.
    map_name : str
        CARLA map package name.
    unreal_editor : Path
        Path to ``UnrealEditor-Cmd``.
    unreal_project : Path
        Path to ``CarlaUE4.uproject``.
    alignment_manifest : Path
        JSON manifest with ICP transform metadata.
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
    env["DIGITAL_TWIN_ALIGNMENT_JSON"] = str(alignment_manifest.resolve())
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


def resolve_mesh_path_for_icp(
    fbx_path: Path,
    mesh_path: Optional[Path],
) -> Path:
    """
    Choose a mesh file suitable for Open3D ICP sampling.

    Parameters
    ----------
    fbx_path : Path
        Environment FBX path.
    mesh_path : Optional[Path]
        Optional OBJ or other mesh override.

    Returns
    -------
    Path
        Mesh path used for ICP.

    Raises
    ------
    ValueError
        If no readable mesh file can be resolved.
    """
    if mesh_path is not None:
        if not mesh_path.is_file():
            raise ValueError(f"Mesh file not found: {mesh_path}")
        return mesh_path

    obj_candidate = fbx_path.with_suffix(".obj")
    if obj_candidate.is_file():
        return obj_candidate

    if fbx_path.suffix.lower() == ".obj" and fbx_path.is_file():
        return fbx_path

    raise ValueError(
        "Open3D cannot reliably sample FBX for ICP. Provide --mesh pointing to "
        "the intermediate OBJ file."
    )


def build_carla_environment(
    fbx_path: Path,
    xodr_path: Path,
    map_name: str,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    mesh_path: Optional[Path] = None,
    mesh_scale: float = 100.0,
    max_correspondence_distance: float = 50.0,
    max_iterations: int = 50,
    carla_root: Optional[Path] = None,
    unreal_editor: Optional[Path] = None,
    unreal_project: Optional[Path] = None,
    unreal_script: Path = DEFAULT_UNREAL_SCRIPT,
    carla_maps_path: str = "/Game/Carla/Maps",
    skip_unreal: bool = False,
) -> Dict[str, Path]:
    """
    Align mesh and OpenDRIVE assets, then stage/import a CARLA environment.

    Steps:
    1. ICP-align the OpenDRIVE centerline to the mesh footprint.
    2. Write an aligned ``.xodr`` file and alignment manifest.
    3. Stage a CARLA map package under ``output_dir``.
    4. Optionally copy assets into ``CARLA/Import`` or invoke Unreal import.

    Parameters
    ----------
    fbx_path : Path
        Environment FBX mesh for CARLA visuals.
    xodr_path : Path
        Source OpenDRIVE file for driving logic.
    map_name : str
        CARLA map package name.
    output_dir : Path
        Directory for staged packages and manifests.
    mesh_path : Optional[Path]
        Mesh file used for ICP (defaults to sibling OBJ when available).
    mesh_scale : float
        Scale factor from OpenDRIVE meters to mesh units.
    max_correspondence_distance : float
        ICP correspondence threshold in mesh units.
    max_iterations : int
        Maximum ICP iterations.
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
        If True, skip Unreal import and only stage aligned assets.

    Returns
    -------
    Dict[str, Path]
        Paths to staged outputs and optional CARLA import locations.
    """
    if not fbx_path.is_file():
        raise ValueError(f"FBX file not found: {fbx_path}")
    if not xodr_path.is_file():
        raise ValueError(f"OpenDRIVE file not found: {xodr_path}")

    icp_mesh_path = resolve_mesh_path_for_icp(fbx_path, mesh_path)
    alignment = align_opendrive_to_mesh(
        xodr_path=xodr_path,
        mesh_path=icp_mesh_path,
        mesh_scale=mesh_scale,
        max_correspondence_distance=max_correspondence_distance,
        max_iterations=max_iterations,
    )

    package_dir = output_dir / map_name
    aligned_xodr_path = package_dir / f"{map_name}.xodr"
    manifest_path = package_dir / "alignment.json"

    transform_opendrive_file(xodr_path, alignment.transformation, aligned_xodr_path)
    write_alignment_manifest(
        alignment,
        manifest_path,
        map_name=map_name,
        xodr_path=xodr_path,
        mesh_path=icp_mesh_path,
    )

    outputs = stage_carla_package(
        fbx_path=fbx_path,
        aligned_xodr_path=aligned_xodr_path,
        alignment_manifest_path=manifest_path,
        output_dir=output_dir,
        map_name=map_name,
    )

    print(f"ICP fitness: {alignment.fitness:.4f}, RMSE: {alignment.rmse:.4f} {alignment.units}")
    print(f"Aligned OpenDRIVE: {aligned_xodr_path}")
    print(f"Alignment manifest: {manifest_path}")
    print(f"Staged package: {outputs['package_dir']}")

    if carla_root is not None:
        import_paths = stage_carla_import_folder(
            fbx_path=fbx_path,
            aligned_xodr_path=aligned_xodr_path,
            carla_root=carla_root,
            map_name=map_name,
        )
        outputs.update(import_paths)
        print(f"CARLA Import folder: {import_paths['import_dir']}")
        print("Run `make import ARGS=\"--package=<map_name>\"` from the CARLA root to ingest.")

    if not skip_unreal:
        editor_path, project_path = resolve_unreal_paths(unreal_editor, unreal_project)
        import_carla_environment_via_unreal(
            fbx_path=outputs["fbx"],
            xodr_path=outputs["xodr"],
            map_name=map_name,
            unreal_editor=editor_path,
            unreal_project=project_path,
            alignment_manifest=manifest_path,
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
        "--mesh",
        type=Path,
        default=None,
        help="Mesh file for ICP (defaults to sibling OBJ).",
    )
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
        "--mesh-scale",
        type=float,
        default=100.0,
        help="Scale factor from OpenDRIVE meters to mesh units.",
    )
    parser.add_argument(
        "--icp-max-distance",
        type=float,
        default=50.0,
        help="ICP max correspondence distance in mesh units.",
    )
    parser.add_argument(
        "--icp-max-iterations",
        type=int,
        default=50,
        help="Maximum ICP iterations.",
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
        help="Stage aligned assets only; skip Unreal import.",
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
        mesh_path=args.mesh,
        mesh_scale=args.mesh_scale,
        max_correspondence_distance=args.icp_max_distance,
        max_iterations=args.icp_max_iterations,
        carla_root=args.carla_root,
        unreal_editor=args.unreal_editor,
        unreal_project=args.unreal_project,
        unreal_script=args.unreal_script,
        carla_maps_path=args.carla_maps_path,
        skip_unreal=args.skip_unreal,
    )


if __name__ == "__main__":
    main()
