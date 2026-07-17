"""LiDAR cleaning, clustering, and ground-plane segmentation."""

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import open3d as o3d


@dataclass
class ComponentLabels:
    """
    Point indices grouped by connected-component category.

    Attributes
    ----------
    noise : List[int]
        Indices of DBSCAN noise points.
    main : List[int]
        Indices belonging to main (large) components.
    solitary : List[int]
        Indices belonging to solitary (small but non-noise) components.
    """

    noise: List[int]
    main: List[int]
    solitary: List[int]


def remove_statistical_outliers(
    pcd: o3d.geometry.PointCloud,
    nb_neighbors: int,
    std_ratio: float,
) -> o3d.geometry.PointCloud:
    """
    Remove sparse statistical outliers from a point cloud.

    Parameters
    ----------
    pcd : o3d.geometry.PointCloud
        Input point cloud.
    nb_neighbors : int
        Number of neighbors used for mean-distance statistics.
    std_ratio : float
        Standard deviation ratio threshold; lower values remove more points.

    Returns
    -------
    o3d.geometry.PointCloud
        Filtered point cloud with outliers removed.
    """
    pcd_clean, _ = pcd.remove_statistical_outlier(
        nb_neighbors=nb_neighbors, std_ratio=std_ratio
    )
    return pcd_clean


def downsample_voxel_grid(
    pcd: o3d.geometry.PointCloud,
    voxel_size: float,
) -> o3d.geometry.PointCloud:
    """
    Downsample a point cloud with voxel-grid filtering.

    Parameters
    ----------
    pcd : o3d.geometry.PointCloud
        Input point cloud.
    voxel_size : float
        Voxel edge length in meters.

    Returns
    -------
    o3d.geometry.PointCloud
        Voxel-downsampled point cloud.
    """
    return pcd.voxel_down_sample(voxel_size=voxel_size)


def analyze_connected_components(
    pcd: o3d.geometry.PointCloud,
    eps: float,
    min_points: int,
    main_min_points: int,
) -> Tuple[ComponentLabels, np.ndarray]:
    """
    Cluster points with DBSCAN and classify into noise, main, and solitary groups.

    Main components are clusters with at least ``main_min_points`` points.
    Solitary components are non-noise clusters smaller than that threshold but
    still meeting ``min_points``. Remaining sparse points are treated as noise.

    Parameters
    ----------
    pcd : o3d.geometry.PointCloud
        Input point cloud (typically after downsampling).
    eps : float
        DBSCAN neighborhood radius in meters.
    min_points : int
        Minimum cluster size for DBSCAN; smaller groups become noise.
    main_min_points : int
        Minimum cluster size to classify as a main component.

    Returns
    -------
    Tuple[ComponentLabels, np.ndarray]
        Per-point component labels and the raw DBSCAN label array (-1 = noise).
    """
    labels = np.array(
        pcd.cluster_dbscan(eps=eps, min_points=min_points, print_progress=False)
    )
    noise: List[int] = []
    main: List[int] = []
    solitary: List[int] = []

    unique_labels = set(labels)
    unique_labels.discard(-1)

    for label in unique_labels:
        indices = np.where(labels == label)[0].tolist()
        if len(indices) >= main_min_points:
            main.extend(indices)
        else:
            solitary.extend(indices)

    noise = np.where(labels == -1)[0].tolist()

    return ComponentLabels(noise=noise, main=main, solitary=solitary), labels


def select_component_points(
    pcd: o3d.geometry.PointCloud,
    components: ComponentLabels,
) -> o3d.geometry.PointCloud:
    """
    Extract main and solitary component points from a labeled point cloud.

    Parameters
    ----------
    pcd : o3d.geometry.PointCloud
        Source point cloud.
    components : ComponentLabels
        Connected-component index groups.

    Returns
    -------
    o3d.geometry.PointCloud
        Subset containing only main and solitary points.
    """
    keep_indices = components.main + components.solitary
    if not keep_indices:
        return o3d.geometry.PointCloud()
    return pcd.select_by_index(keep_indices)


def _normal_angle_from_vertical(plane_model: Tuple[float, float, float, float]) -> float:
    """
    Compute the angle between a plane normal and the +Z axis.

    Parameters
    ----------
    plane_model : Tuple[float, float, float, float]
        Open3D plane coefficients ``(a, b, c, d)`` for ``ax + by + cz + d = 0``.

    Returns
    -------
    float
        Angle in degrees; 0 means the normal is parallel to +Z.
    """
    normal = np.array(plane_model[:3], dtype=float)
    norm = np.linalg.norm(normal)
    if norm == 0:
        return 90.0
    cos_angle = abs(normal[2]) / norm
    return float(np.degrees(np.arccos(np.clip(cos_angle, 0.0, 1.0))))


def _is_valid_ground_candidate(
    plane_model: Tuple[float, float, float, float],
    inlier_points: np.ndarray,
    outlier_points: np.ndarray,
    max_normal_angle_deg: float,
) -> bool:
    """
    Decide whether a RANSAC plane hypothesis is a valid ground plane.

    Applies a normal-angle check (must be roughly horizontal) and a height
    check (ground inliers must sit below the remaining cloud on average).

    Parameters
    ----------
    plane_model : Tuple[float, float, float, float]
        Fitted plane coefficients from Open3D RANSAC.
    inlier_points : np.ndarray
        Points classified as plane inliers, shape ``(N, 3)``.
    outlier_points : np.ndarray
        Points not on the candidate plane, shape ``(M, 3)``.
    max_normal_angle_deg : float
        Maximum allowed angle between the plane normal and the +Z axis.

    Returns
    -------
    bool
        True if the candidate passes both checks.
    """
    if len(inlier_points) == 0 or len(outlier_points) == 0:
        return False

    if _normal_angle_from_vertical(plane_model) > max_normal_angle_deg:
        return False

    mean_z_inliers = float(np.mean(inlier_points[:, 2]))
    mean_z_outliers = float(np.mean(outlier_points[:, 2]))
    return mean_z_inliers < mean_z_outliers


def segment_ground_plane(
    pcd: o3d.geometry.PointCloud,
    distance_threshold: float,
    num_iterations: int,
    ransac_n: int,
    max_normal_angle_deg: float = 15.0,
    max_plane_attempts: int = 10,
) -> Tuple[o3d.geometry.PointCloud, o3d.geometry.PointCloud]:
    """
    Segment the ground plane with validated iterative RANSAC.

    Repeatedly fits the largest plane in the remaining cloud and rejects
    candidates that are not roughly horizontal or that sit higher than the
    rest of the cloud (e.g. roofs, ceilings, walls). The first candidate that
    passes both checks is returned as ground.

    Parameters
    ----------
    pcd : o3d.geometry.PointCloud
        Input point cloud (main + solitary components).
    distance_threshold : float
        Max orthogonal distance from a point to the plane to count as inlier.
    num_iterations : int
        Number of RANSAC iterations per plane fit.
    ransac_n : int
        Number of points sampled to fit each plane hypothesis.
    max_normal_angle_deg : float
        Maximum angle between the plane normal and +Z for a valid ground plane.
    max_plane_attempts : int
        Maximum number of rejected plane hypotheses before giving up.

    Returns
    -------
    Tuple[o3d.geometry.PointCloud, o3d.geometry.PointCloud]
        Ground and non-ground point clouds. If no valid ground is found,
        the ground cloud is empty and all points are returned as non-ground.
    """
    if len(pcd.points) < ransac_n:
        empty = o3d.geometry.PointCloud()
        return empty, pcd

    remaining = pcd
    remaining_indices = np.arange(len(pcd.points))

    for _ in range(max_plane_attempts):
        if len(remaining.points) < ransac_n:
            break

        plane_model, inliers = remaining.segment_plane(
            distance_threshold=distance_threshold,
            ransac_n=ransac_n,
            num_iterations=num_iterations,
        )
        if len(inliers) == 0:
            break

        points = np.asarray(remaining.points)
        inlier_mask = np.zeros(len(points), dtype=bool)
        inlier_mask[inliers] = True
        inlier_points = points[inlier_mask]
        outlier_points = points[~inlier_mask]

        if _is_valid_ground_candidate(
            plane_model, inlier_points, outlier_points, max_normal_angle_deg
        ):
            ground_indices = remaining_indices[inliers].tolist()
            ground = pcd.select_by_index(ground_indices)
            non_ground = pcd.select_by_index(ground_indices, invert=True)
            return ground, non_ground

        keep_mask = np.ones(len(remaining_indices), dtype=bool)
        keep_mask[inliers] = False
        remaining_indices = remaining_indices[keep_mask]
        remaining = remaining.select_by_index(inliers, invert=True)

    empty = o3d.geometry.PointCloud()
    return empty, pcd


def _write_point_cloud(path: Path, pcd: o3d.geometry.PointCloud) -> None:
    """
    Write a point cloud to disk, creating parent directories as needed.

    Parameters
    ----------
    path : Path
        Output file path.
    pcd : o3d.geometry.PointCloud
        Point cloud to save.

    Returns
    -------
    None
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    o3d.io.write_point_cloud(str(path), pcd)


def _describe_ground_coverage(
    pcd: o3d.geometry.PointCloud,
    ground: o3d.geometry.PointCloud,
) -> str:
    """
    Summarise how much of the scan footprint the ground plane spans.

    A single fitted plane can drift off a real floor and capture only a short
    strip of a long scan. Point count alone does not reveal this — a
    wall-dominated indoor scan has a legitimately small ground fraction — so
    compare the ground's XY extent against the full cloud's instead.

    Parameters
    ----------
    pcd : o3d.geometry.PointCloud
        Full downsampled cloud.
    ground : o3d.geometry.PointCloud
        Segmented ground cloud.

    Returns
    -------
    str
        Human-readable coverage summary, flagged when coverage is partial.
    """
    full = np.asarray(pcd.points)
    gnd = np.asarray(ground.points)
    if len(full) == 0 or len(gnd) == 0:
        return "Ground coverage: n/a"

    spans = []
    for axis, name in ((0, "x"), (1, "y")):
        full_span = float(np.ptp(full[:, axis]))
        gnd_span = float(np.ptp(gnd[:, axis]))
        ratio = gnd_span / full_span if full_span > 0 else 0.0
        spans.append(f"{name} {gnd_span:.1f}/{full_span:.1f} m ({ratio:.0%})")

    worst = min(
        float(np.ptp(gnd[:, a])) / float(np.ptp(full[:, a]))
        for a in (0, 1)
        if float(np.ptp(full[:, a])) > 0
    )
    summary = f"Ground coverage: {', '.join(spans)}"
    if worst < 0.5:
        summary += (
            "\n  WARNING: ground spans under half the scan footprint. The plane "
            "likely fits only a strip; consider raising --ground-distance-threshold."
        )
    return summary


def preprocess_lidar(
    input_path: Path,
    output_dir: Path,
    voxel_size: float = 0.05,
    nb_neighbors: int = 20,
    std_ratio: float = 2.0,
    cluster_eps: float = 0.15,
    cluster_min_points: int = 10,
    main_min_points: int = 500,
    ground_distance_threshold: float = 0.05,
    ground_num_iterations: int = 1000,
    ground_ransac_n: int = 3,
    ground_max_normal_angle_deg: float = 15.0,
    ground_max_plane_attempts: int = 10,
) -> Dict[str, Path]:
    """
    Run the full LiDAR preprocessing pipeline.

    Steps: statistical outlier removal, voxel downsampling, connected-component
    analysis (noise / main / solitary), ground-plane segmentation on main +
    solitary points, and export of ground and non-ground clouds.

    Parameters
    ----------
    input_path : Path
        Input point cloud file (.pcd, .ply, .las, etc.).
    output_dir : Path
        Directory for output files.
    voxel_size : float
        Voxel edge length in meters for downsampling.
    nb_neighbors : int
        Neighbor count for statistical outlier removal.
    std_ratio : float
        Std-ratio threshold for statistical outlier removal.
    cluster_eps : float
        DBSCAN neighborhood radius in meters.
    cluster_min_points : int
        Minimum DBSCAN cluster size.
    main_min_points : int
        Minimum cluster size to classify as a main component.
    ground_distance_threshold : float
        RANSAC inlier distance threshold for ground plane fitting, in meters.
        Must absorb the deviation between a single fitted plane and a real
        floor over the full run of the scan; too tight a value fits only a
        short strip before the plane drifts off the surface.
    ground_num_iterations : int
        RANSAC iteration count for ground plane fitting.
    ground_ransac_n : int
        Sample size for each RANSAC plane hypothesis.
    ground_max_normal_angle_deg : float
        Maximum angle between the ground normal and +Z.
    ground_max_plane_attempts : int
        Maximum rejected plane hypotheses before giving up.

    Returns
    -------
    Dict[str, Path]
        Paths to written outputs keyed by ``ground``, ``non_ground``, and
        ``downsampled``.
    """
    stem = input_path.stem
    pcd = o3d.io.read_point_cloud(str(input_path))
    input_count = len(pcd.points)

    pcd = remove_statistical_outliers(pcd, nb_neighbors, std_ratio)
    pcd = downsample_voxel_grid(pcd, voxel_size)

    downsampled_path = output_dir / f"{stem}_downsampled.pcd"
    _write_point_cloud(downsampled_path, pcd)

    components, _ = analyze_connected_components(
        pcd, cluster_eps, cluster_min_points, main_min_points
    )
    structure_pcd = select_component_points(pcd, components)

    ground, non_ground = segment_ground_plane(
        structure_pcd,
        ground_distance_threshold,
        ground_num_iterations,
        ground_ransac_n,
        ground_max_normal_angle_deg,
        ground_max_plane_attempts,
    )

    if len(ground.points) == 0:
        raise RuntimeError(
            f"Ground segmentation found no valid ground plane in {input_path} "
            f"after {ground_max_plane_attempts} attempts. Every candidate was "
            f"rejected as non-horizontal (>{ground_max_normal_angle_deg} deg) or "
            f"as sitting above the rest of the cloud. Try raising "
            f"--ground-distance-threshold (currently {ground_distance_threshold} m) "
            f"or --ground-max-normal-angle-deg. Writing an empty ground cloud "
            f"would surface later as an unrelated error in export.opendrive."
        )

    ground_path = output_dir / f"{stem}_ground.pcd"
    non_ground_path = output_dir / f"{stem}_non_ground.pcd"
    _write_point_cloud(ground_path, ground)
    _write_point_cloud(non_ground_path, non_ground)

    print(f"Input points: {input_count}")
    print(f"After outlier removal + downsample: {len(pcd.points)}")
    print(
        f"Components — noise: {len(components.noise)}, "
        f"main: {len(components.main)}, solitary: {len(components.solitary)}"
    )
    print(f"Ground: {len(ground.points)} points -> {ground_path}")
    print(f"Non-ground: {len(non_ground.points)} points -> {non_ground_path}")
    print(_describe_ground_coverage(pcd, ground))

    return {
        "downsampled": downsampled_path,
        "ground": ground_path,
        "non_ground": non_ground_path,
    }


def parse_args() -> argparse.Namespace:
    """
    Parse command-line arguments for LiDAR preprocessing.

    Returns
    -------
    argparse.Namespace
        Parsed CLI arguments.
    """
    parser = argparse.ArgumentParser(description="Preprocess LiDAR point clouds.")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/processed"),
    )
    parser.add_argument("--voxel-size", type=float, default=0.05)
    parser.add_argument("--nb-neighbors", type=int, default=20)
    parser.add_argument("--std-ratio", type=float, default=2.0)
    parser.add_argument("--cluster-eps", type=float, default=0.15)
    parser.add_argument("--cluster-min-points", type=int, default=10)
    parser.add_argument("--main-min-points", type=int, default=500)
    parser.add_argument("--ground-distance-threshold", type=float, default=0.05)
    parser.add_argument("--ground-num-iterations", type=int, default=1000)
    parser.add_argument("--ground-ransac-n", type=int, default=3)
    parser.add_argument("--ground-max-normal-angle-deg", type=float, default=15.0)
    parser.add_argument("--ground-max-plane-attempts", type=int, default=10)
    return parser.parse_args()


def main() -> None:
    """Run LiDAR preprocessing from the command line."""
    args = parse_args()
    preprocess_lidar(
        args.input,
        args.output_dir,
        voxel_size=args.voxel_size,
        nb_neighbors=args.nb_neighbors,
        std_ratio=args.std_ratio,
        cluster_eps=args.cluster_eps,
        cluster_min_points=args.cluster_min_points,
        main_min_points=args.main_min_points,
        ground_distance_threshold=args.ground_distance_threshold,
        ground_num_iterations=args.ground_num_iterations,
        ground_ransac_n=args.ground_ransac_n,
        ground_max_normal_angle_deg=args.ground_max_normal_angle_deg,
        ground_max_plane_attempts=args.ground_max_plane_attempts,
    )


if __name__ == "__main__":
    main()
