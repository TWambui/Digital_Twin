"""Convert cleaned point clouds into triangle meshes for CARLA import."""

import argparse
import os
import shutil
import subprocess
from pathlib import Path
from typing import Dict, List, Literal, Optional

import numpy as np
import open3d as o3d

MeshMethod = Literal["poisson", "ball_pivoting", "alpha_shape"]

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_BLENDER_SCRIPT = PROJECT_ROOT / "scripts/blender/import_obj_export_fbx.py"
DEFAULT_MESH_DIR = PROJECT_ROOT / "data/mesh"


def load_point_cloud(path: Path) -> o3d.geometry.PointCloud:
    """
    Load a point cloud from disk.

    Parameters
    ----------
    path : Path
        Input file path (.pcd, .ply, etc.).

    Returns
    -------
    o3d.geometry.PointCloud
        Loaded point cloud.
    """
    pcd = o3d.io.read_point_cloud(str(path))
    if len(pcd.points) == 0:
        raise ValueError(f"No points found in {path}")
    return pcd


def merge_point_clouds(paths: List[Path]) -> o3d.geometry.PointCloud:
    """
    Merge multiple point clouds into one.

    Parameters
    ----------
    paths : List[Path]
        Point cloud files to combine.

    Returns
    -------
    o3d.geometry.PointCloud
        Combined point cloud.
    """
    clouds = [load_point_cloud(path) for path in paths]
    merged = clouds[0]
    for cloud in clouds[1:]:
        merged += cloud
    merged = merged.remove_duplicated_points()
    return merged


def estimate_normals(
    pcd: o3d.geometry.PointCloud,
    radius: float,
    max_nn: int,
) -> o3d.geometry.PointCloud:
    """
    Estimate and orient point-cloud normals for surface reconstruction.

    Parameters
    ----------
    pcd : o3d.geometry.PointCloud
        Input point cloud.
    radius : float
        Search radius for normal estimation in meters.
    max_nn : int
        Maximum number of neighbors used for normal estimation.

    Returns
    -------
    o3d.geometry.PointCloud
        Point cloud with oriented normals attached.
    """
    pcd.estimate_normals(
        search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=radius, max_nn=max_nn)
    )
    pcd.orient_normals_consistent_tangent_plane(k=15)
    return pcd


def reconstruct_poisson_mesh(
    pcd: o3d.geometry.PointCloud,
    depth: int,
    density_quantile: float,
) -> o3d.geometry.TriangleMesh:
    """
    Build a watertight mesh with Poisson surface reconstruction.

    Parameters
    ----------
    pcd : o3d.geometry.PointCloud
        Point cloud with normals.
    depth : int
        Octree depth; higher values capture more detail.
    density_quantile : float
        Remove vertices below this density quantile (0–1). Trims extrapolated
        Poisson skin, but raising it past the amount of skin actually present
        starts punching holes in real surface — verify against the scan before
        increasing it.

    Returns
    -------
    o3d.geometry.TriangleMesh
        Reconstructed triangle mesh.
    """
    mesh, densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(
        pcd, depth=depth, linear_fit=True
    )
    densities = np.asarray(densities)
    if len(densities) > 0 and density_quantile > 0:
        threshold = np.quantile(densities, density_quantile)
        mesh.remove_vertices_by_mask(densities < threshold)

    # Poisson closes the surface over a domain inflated past the input extent
    # (Open3D's default scale=1.1), wrapping the scene in extrapolated shell.
    # Nothing outside the sampled volume is real, so discard it.
    mesh = mesh.crop(pcd.get_axis_aligned_bounding_box())
    return mesh


def reconstruct_ball_pivoting_mesh(
    pcd: o3d.geometry.PointCloud,
    voxel_size: float,
) -> o3d.geometry.TriangleMesh:
    """
    Build a mesh with the ball-pivoting algorithm.

    Parameters
    ----------
    pcd : o3d.geometry.PointCloud
        Point cloud with normals.
    voxel_size : float
        Reference voxel size used to derive ball radii.

    Returns
    -------
    o3d.geometry.TriangleMesh
        Reconstructed triangle mesh.
    """
    radii = [voxel_size, voxel_size * 2, voxel_size * 4]
    mesh = o3d.geometry.TriangleMesh.create_from_point_cloud_ball_pivoting(
        pcd, o3d.utility.DoubleVector(radii)
    )
    return mesh


def reconstruct_alpha_shape_mesh(
    pcd: o3d.geometry.PointCloud,
    alpha: float,
) -> o3d.geometry.TriangleMesh:
    """
    Build a mesh with alpha-shape triangulation.

    Parameters
    ----------
    pcd : o3d.geometry.PointCloud
        Input point cloud.
    alpha : float
        Alpha value controlling mesh tightness.

    Returns
    -------
    o3d.geometry.TriangleMesh
        Reconstructed triangle mesh.
    """
    mesh = o3d.geometry.TriangleMesh.create_from_point_cloud_alpha_shape(pcd, alpha)
    return mesh


def clean_mesh(
    mesh: o3d.geometry.TriangleMesh,
    min_component_triangles: int = 100,
) -> o3d.geometry.TriangleMesh:
    """
    Remove common mesh artifacts before export.

    Culls small disconnected components, which reconstruction leaves behind as
    floating fragments detached from the surface, then drops the vertices the
    culling and the degenerate/non-manifold removals orphan.

    Parameters
    ----------
    mesh : o3d.geometry.TriangleMesh
        Input mesh.
    min_component_triangles : int
        Discard connected components with fewer triangles than this. Set to 0
        to keep every component.

    Returns
    -------
    o3d.geometry.TriangleMesh
        Cleaned mesh with vertex normals computed.
    """
    mesh.remove_duplicated_vertices()
    mesh.remove_duplicated_triangles()
    mesh.remove_degenerate_triangles()
    mesh.remove_non_manifold_edges()

    if min_component_triangles > 0 and len(mesh.triangles) > 0:
        labels, counts, _ = mesh.cluster_connected_triangles()
        counts = np.asarray(counts)
        if len(counts) > 1:
            too_small = counts[np.asarray(labels)] < min_component_triangles
            mesh.remove_triangles_by_mask(too_small)

    mesh.remove_unreferenced_vertices()
    mesh.compute_vertex_normals()
    return mesh


def apply_scale(mesh: o3d.geometry.TriangleMesh, scale: float) -> o3d.geometry.TriangleMesh:
    """
    Uniformly scale mesh vertices (e.g. meters to centimeters for Unreal/CARLA).

    Parameters
    ----------
    mesh : o3d.geometry.TriangleMesh
        Input mesh.
    scale : float
        Scale factor applied to all vertex coordinates.

    Returns
    -------
    o3d.geometry.TriangleMesh
        Scaled mesh.
    """
    if scale == 1.0:
        return mesh
    return mesh.scale(scale, center=np.zeros(3))


def point_cloud_to_mesh(
    pcd: o3d.geometry.PointCloud,
    method: MeshMethod = "poisson",
    normal_radius: float = 0.2,
    normal_max_nn: int = 30,
    poisson_depth: int = 8,
    density_quantile: float = 0.01,
    ball_pivot_voxel_size: float = 0.05,
    alpha: float = 0.1,
) -> o3d.geometry.TriangleMesh:
    """
    Convert a point cloud into a triangle mesh.

    Parameters
    ----------
    pcd : o3d.geometry.PointCloud
        Input point cloud.
    method : MeshMethod
        Reconstruction algorithm: ``poisson``, ``ball_pivoting``, or ``alpha_shape``.
    normal_radius : float
        Normal-estimation search radius in meters.
    normal_max_nn : int
        Maximum neighbors for normal estimation.
    poisson_depth : int
        Octree depth for Poisson reconstruction.
    density_quantile : float
        Low-density vertex cull threshold for Poisson (0–1).
    ball_pivot_voxel_size : float
        Reference voxel size for ball-pivoting radii.
    alpha : float
        Alpha parameter for alpha-shape reconstruction.

    Returns
    -------
    o3d.geometry.TriangleMesh
        Reconstructed and cleaned mesh.
    """
    if method in ("poisson", "ball_pivoting"):
        pcd = estimate_normals(pcd, normal_radius, normal_max_nn)

    if method == "poisson":
        mesh = reconstruct_poisson_mesh(pcd, poisson_depth, density_quantile)
    elif method == "ball_pivoting":
        mesh = reconstruct_ball_pivoting_mesh(pcd, ball_pivot_voxel_size)
    elif method == "alpha_shape":
        mesh = reconstruct_alpha_shape_mesh(pcd, alpha)
    else:
        raise ValueError(f"Unknown mesh method: {method}")

    return clean_mesh(mesh)


def export_mesh(mesh: o3d.geometry.TriangleMesh, output_path: Path) -> Path:
    """
    Write a triangle mesh to disk (OBJ or PLY).

    Parameters
    ----------
    mesh : o3d.geometry.TriangleMesh
        Mesh to export.
    output_path : Path
        Destination file path.

    Returns
    -------
    Path
        Path to the written file.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not o3d.io.write_triangle_mesh(str(output_path), mesh):
        raise RuntimeError(f"Failed to write mesh to {output_path}")
    return output_path


def derive_mesh_stem(input_paths: List[Path]) -> str:
    """
    Derive a base name for mesh outputs from input point cloud paths.

    Parameters
    ----------
    input_paths : List[Path]
        Input point cloud file paths.

    Returns
    -------
    str
        Base stem with preprocessing suffixes removed.
    """
    stems = [path.stem for path in input_paths]
    if len(stems) == 1:
        stem = stems[0]
    else:
        stem = os.path.commonprefix(stems).rstrip("_")
        if not stem:
            stem = stems[0]

    for suffix in ("_ground", "_non_ground", "_downsampled"):
        if stem.endswith(suffix):
            stem = stem[: -len(suffix)]
    return stem


def resolve_blender_binary(blender_binary: Optional[Path] = None) -> Path:
    """
    Resolve the Blender executable from an argument, environment, or PATH.

    Parameters
    ----------
    blender_binary : Optional[Path]
        Path to the Blender executable.

    Returns
    -------
    Path
        Resolved Blender binary path.

    Raises
    ------
    ValueError
        If Blender cannot be found.
    """
    binary = blender_binary or os.environ.get("BLENDER")
    if binary:
        blender_path = Path(binary).expanduser()
        if not blender_path.is_file():
            raise ValueError(f"Blender binary not found: {blender_path}")
        return blender_path

    blender_path = shutil.which("blender")
    if blender_path:
        return Path(blender_path)

    raise ValueError(
        "Blender is required for FBX export. Install Blender, add it to PATH, "
        "or set BLENDER / pass --blender."
    )


def export_mesh_fbx_via_blender(
    obj_path: Path,
    fbx_path: Path,
    blender_binary: Path,
    blender_script: Path = DEFAULT_BLENDER_SCRIPT,
) -> Path:
    """
    Convert an OBJ mesh to FBX using headless Blender.

    Parameters
    ----------
    obj_path : Path
        Intermediate OBJ mesh written by Open3D.
    fbx_path : Path
        Destination FBX path under ``data/mesh/``.
    blender_binary : Path
        Path to the Blender executable.
    blender_script : Path
        Blender-side Python script executed via ``--python``.

    Returns
    -------
    Path
        Path to the exported FBX file.

    Raises
    ------
    RuntimeError
        If the Blender subprocess exits with a non-zero status.
    """
    if not blender_script.is_file():
        raise ValueError(f"Blender export script not found: {blender_script}")

    fbx_path.parent.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env["DIGITAL_TWIN_INPUT_OBJ"] = str(obj_path.resolve())
    env["DIGITAL_TWIN_OUTPUT_FBX"] = str(fbx_path.resolve())

    cmd = [
        str(blender_binary),
        "--background",
        "--python",
        str(blender_script.resolve()),
    ]
    print(f"Running Blender FBX export: {' '.join(cmd)}")
    result = subprocess.run(cmd, env=env, check=False)
    if result.returncode != 0:
        raise RuntimeError(
            f"Blender FBX export failed with exit code {result.returncode}"
        )
    if not fbx_path.is_file():
        raise RuntimeError(f"Blender did not produce FBX file: {fbx_path}")

    return fbx_path


def build_environment_mesh(
    input_paths: List[Path],
    output_dir: Path = DEFAULT_MESH_DIR,
    mesh_name: Optional[str] = None,
    method: MeshMethod = "poisson",
    scale: float = 100.0,
    normal_radius: float = 0.2,
    normal_max_nn: int = 30,
    poisson_depth: int = 8,
    density_quantile: float = 0.01,
    ball_pivot_voxel_size: float = 0.05,
    alpha: float = 0.1,
    blender_binary: Optional[Path] = None,
    blender_script: Path = DEFAULT_BLENDER_SCRIPT,
    skip_fbx: bool = False,
) -> Dict[str, Path]:
    """
    Merge cleaned point clouds, reconstruct a mesh, and export FBX via Blender.

    Open3D writes an intermediate OBJ to ``data/mesh/``. Headless Blender
    converts the OBJ to CARLA-ready FBX in the same folder.

    Parameters
    ----------
    input_paths : List[Path]
        One or more cleaned point cloud files to merge.
    output_dir : Path
        Directory for OBJ and FBX outputs (default ``data/mesh``).
    mesh_name : Optional[str]
        Base output filename; derived from inputs when omitted.
    method : MeshMethod
        Surface reconstruction method.
    scale : float
        Uniform vertex scale factor (default 100: meters to centimeters).
    normal_radius : float
        Normal-estimation search radius in meters.
    normal_max_nn : int
        Maximum neighbors for normal estimation.
    poisson_depth : int
        Octree depth for Poisson reconstruction.
    density_quantile : float
        Low-density vertex cull threshold for Poisson.
    ball_pivot_voxel_size : float
        Reference voxel size for ball-pivoting radii.
    alpha : float
        Alpha parameter for alpha-shape reconstruction.
    blender_binary : Optional[Path]
        Path to Blender executable; falls back to ``BLENDER`` env var or PATH.
    blender_script : Path
        Blender-side Python script for OBJ import and FBX export.
    skip_fbx : bool
        If True, write OBJ only and skip Blender FBX export.

    Returns
    -------
    Dict[str, Path]
        Paths keyed by ``obj`` and ``fbx`` (``fbx`` omitted when ``skip_fbx``).
    """
    stem = mesh_name or derive_mesh_stem(input_paths)
    output_dir.mkdir(parents=True, exist_ok=True)
    obj_path = output_dir / f"{stem}.obj"
    fbx_path = output_dir / f"{stem}.fbx"

    pcd = merge_point_clouds(input_paths) if len(input_paths) > 1 else load_point_cloud(input_paths[0])
    print(f"Input points: {len(pcd.points)}")

    mesh = point_cloud_to_mesh(
        pcd,
        method=method,
        normal_radius=normal_radius,
        normal_max_nn=normal_max_nn,
        poisson_depth=poisson_depth,
        density_quantile=density_quantile,
        ball_pivot_voxel_size=ball_pivot_voxel_size,
        alpha=alpha,
    )
    mesh = apply_scale(mesh, scale)

    export_mesh(mesh, obj_path)
    print(
        f"Mesh: {len(mesh.vertices)} vertices, {len(mesh.triangles)} triangles -> {obj_path}"
    )

    outputs = {"obj": obj_path}

    if skip_fbx:
        print("Skipping Blender FBX export (--skip-fbx).")
        return outputs

    blender_path = resolve_blender_binary(blender_binary)
    export_mesh_fbx_via_blender(
        obj_path=obj_path,
        fbx_path=fbx_path,
        blender_binary=blender_path,
        blender_script=blender_script,
    )
    print(f"FBX: {fbx_path}")
    outputs["fbx"] = fbx_path
    return outputs


def parse_args() -> argparse.Namespace:
    """
    Parse command-line arguments for mesh generation.

    Returns
    -------
    argparse.Namespace
        Parsed CLI arguments.
    """
    parser = argparse.ArgumentParser(
        description="Convert cleaned point clouds into a CARLA environment mesh."
    )
    parser.add_argument(
        "--input",
        type=Path,
        nargs="+",
        required=True,
        help="One or more cleaned point cloud files to merge.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_MESH_DIR,
        help="Directory for OBJ and FBX outputs (default: data/mesh).",
    )
    parser.add_argument(
        "--name",
        type=str,
        default=None,
        help="Base output filename (default: derived from input paths).",
    )
    parser.add_argument(
        "--blender",
        type=Path,
        default=None,
        help="Path to Blender executable (or set BLENDER).",
    )
    parser.add_argument(
        "--blender-script",
        type=Path,
        default=DEFAULT_BLENDER_SCRIPT,
        help="Blender-side Python script for OBJ import and FBX export.",
    )
    parser.add_argument(
        "--skip-fbx",
        action="store_true",
        help="Write intermediate OBJ only; skip Blender FBX export.",
    )
    parser.add_argument(
        "--method",
        choices=["poisson", "ball_pivoting", "alpha_shape"],
        default="poisson",
    )
    parser.add_argument(
        "--scale",
        type=float,
        default=100.0,
        help="Vertex scale factor (default 100: meters to centimeters for CARLA/Unreal).",
    )
    parser.add_argument("--normal-radius", type=float, default=0.2)
    parser.add_argument("--normal-max-nn", type=int, default=30)
    parser.add_argument("--poisson-depth", type=int, default=8)
    parser.add_argument("--density-quantile", type=float, default=0.01)
    parser.add_argument("--ball-pivot-voxel-size", type=float, default=0.05)
    parser.add_argument("--alpha", type=float, default=0.1)
    return parser.parse_args()


def main() -> None:
    """Run mesh generation from the command line."""
    args = parse_args()
    build_environment_mesh(
        input_paths=args.input,
        output_dir=args.output_dir,
        mesh_name=args.name,
        method=args.method,
        scale=args.scale,
        normal_radius=args.normal_radius,
        normal_max_nn=args.normal_max_nn,
        poisson_depth=args.poisson_depth,
        density_quantile=args.density_quantile,
        ball_pivot_voxel_size=args.ball_pivot_voxel_size,
        alpha=args.alpha,
        blender_binary=args.blender,
        blender_script=args.blender_script,
        skip_fbx=args.skip_fbx,
    )


if __name__ == "__main__":
    main()
