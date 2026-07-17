"""Generate and inspect OpenDRIVE maps from ground point clouds."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

import numpy as np
import open3d as o3d
from pyxodr.road_objects.network import RoadNetwork
from scenariogeneration import xodr

DEFAULT_OUTPUT_DIR = Path("data/export")


@dataclass
class RoadGeometry:
    """
    Road centerline and lane widths derived from a ground point cloud.

    Parameters
    ----------
    centerline_xy : np.ndarray
        Nx2 array of centerline vertices in world XY coordinates (meters).
    left_widths : np.ndarray
        Per-vertex half-width to the left of the centerline (meters).
    right_widths : np.ndarray
        Per-vertex half-width to the right of the centerline (meters).
    arc_lengths : np.ndarray
        Cumulative arc length along the centerline (meters).
    """

    centerline_xy: np.ndarray
    left_widths: np.ndarray
    right_widths: np.ndarray
    arc_lengths: np.ndarray

    @property
    def total_length(self) -> float:
        """Return total centerline arc length in meters."""
        if len(self.arc_lengths) == 0:
            return 0.0
        return float(self.arc_lengths[-1])

    @property
    def median_left_width(self) -> float:
        """Return median left half-width in meters."""
        return float(np.median(self.left_widths)) if len(self.left_widths) else 0.0

    @property
    def median_right_width(self) -> float:
        """Return median right half-width in meters."""
        return float(np.median(self.right_widths)) if len(self.right_widths) else 0.0


def load_ground_point_cloud(path: Path) -> o3d.geometry.PointCloud:
    """
    Load a ground point cloud from disk.

    Parameters
    ----------
    path : Path
        Input file path (.pcd, .ply, etc.).

    Returns
    -------
    o3d.geometry.PointCloud
        Loaded point cloud; raises if empty.
    """
    pcd = o3d.io.read_point_cloud(str(path))
    if len(pcd.points) == 0:
        raise ValueError(f"No points found in {path}")
    return pcd


def _road_frame_from_points(xy: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute a PCA road frame from 2D ground points.

    Parameters
    ----------
    xy : np.ndarray
        Nx2 ground points in world XY.

    Returns
    -------
    Tuple[np.ndarray, np.ndarray, np.ndarray]
        Origin (2,), along-axis unit vector (2,), across-axis unit vector (2,).
    """
    origin = xy.mean(axis=0)
    centered = xy - origin
    _, _, rotation = np.linalg.svd(centered, full_matrices=False)
    along_dir = rotation[0]
    across_dir = rotation[1]
    return origin, along_dir, across_dir


def _compute_arc_lengths(centerline_xy: np.ndarray) -> np.ndarray:
    """
    Compute cumulative arc length along a 2D polyline.

    Parameters
    ----------
    centerline_xy : np.ndarray
        Nx2 centerline vertices.

    Returns
    -------
    np.ndarray
        Length-N array of cumulative distance from the first vertex.
    """
    if len(centerline_xy) == 0:
        return np.array([], dtype=float)
    if len(centerline_xy) == 1:
        return np.array([0.0], dtype=float)

    segments = np.diff(centerline_xy, axis=0)
    seg_lengths = np.linalg.norm(segments, axis=1)
    return np.concatenate(([0.0], np.cumsum(seg_lengths)))


def extract_road_geometry_from_ground(
    ground_pcd: o3d.geometry.PointCloud,
    num_stations: int = 40,
    slice_half_width: float = 0.12,
    min_slice_points: int = 5,
) -> RoadGeometry:
    """
    Infer road centerline and lane widths from a ground point cloud.

    The ground footprint is treated as the drivable surface. At each station
    along the principal road axis, the centerline is placed at the midpoint
    across the point slice and left/right half-widths are measured to the
    slice boundaries.

    Parameters
    ----------
    ground_pcd : o3d.geometry.PointCloud
        Segmented ground points in world coordinates.
    num_stations : int
        Number of stations sampled along the principal road axis.
    slice_half_width : float
        Half-width of each cross-section bin in meters (along-axis).
    min_slice_points : int
        Minimum points required to accept a station.

    Returns
    -------
    RoadGeometry
        Extracted centerline polyline and per-vertex lane half-widths.

    Raises
    ------
    ValueError
        If too few ground points are available to infer geometry.
    """
    points = np.asarray(ground_pcd.points)
    if len(points) < min_slice_points:
        raise ValueError(
            f"Need at least {min_slice_points} ground points, got {len(points)}"
        )

    xy = points[:, :2]
    origin, along_dir, across_dir = _road_frame_from_points(xy)
    centered = xy - origin
    along = centered @ along_dir
    across = centered @ across_dir

    station_positions = np.linspace(along.min(), along.max(), num_stations)
    centerline_xy: List[np.ndarray] = []
    left_widths: List[float] = []
    right_widths: List[float] = []

    for station in station_positions:
        mask = np.abs(along - station) <= slice_half_width
        if int(mask.sum()) < min_slice_points:
            continue

        across_slice = across[mask]
        across_min = float(across_slice.min())
        across_max = float(across_slice.max())
        center_across = 0.5 * (across_min + across_max)

        center_xy = origin + along_dir * station + across_dir * center_across
        centerline_xy.append(center_xy)
        left_widths.append(center_across - across_min)
        right_widths.append(across_max - center_across)

    if len(centerline_xy) < 2:
        raise ValueError(
            "Could not extract a centerline with at least two stations. "
            "Try lowering min_slice_points or slice_half_width."
        )

    centerline_array = np.asarray(centerline_xy, dtype=float)
    return RoadGeometry(
        centerline_xy=centerline_array,
        left_widths=np.asarray(left_widths, dtype=float),
        right_widths=np.asarray(right_widths, dtype=float),
        arc_lengths=_compute_arc_lengths(centerline_array),
    )


def centerline_to_planview(centerline_xy: np.ndarray) -> xodr.PlanView:
    """
    Build an OpenDRIVE plan view from a 2D centerline polyline.

    Parameters
    ----------
    centerline_xy : np.ndarray
        Nx2 centerline vertices in world XY.

    Returns
    -------
    xodr.PlanView
        Plan view with fixed line segments along the centerline.

    Raises
    ------
    ValueError
        If the centerline has fewer than two vertices.
    """
    if len(centerline_xy) < 2:
        raise ValueError("Centerline must contain at least two points.")

    planview = xodr.PlanView()
    segment_count = 0
    for index in range(len(centerline_xy) - 1):
        start = centerline_xy[index]
        end = centerline_xy[index + 1]
        delta = end - start
        segment_length = float(np.hypot(delta[0], delta[1]))
        if segment_length < 1e-3:
            continue
        heading = float(np.arctan2(delta[1], delta[0]))
        planview.add_fixed_geometry(
            xodr.Line(segment_length),
            float(start[0]),
            float(start[1]),
            heading,
        )
        segment_count += 1

    if segment_count == 0:
        raise ValueError("Centerline produced no valid road segments.")

    return planview


def build_lanes_from_geometry(
    geometry: RoadGeometry,
    left_lanes: int = 1,
    right_lanes: int = 1,
) -> xodr.Lanes:
    """
    Create OpenDRIVE lane sections from extracted road geometry.

    Lane half-widths use the median values measured along the centerline.
    When multiple lanes are requested per side, the measured half-width is
    divided evenly across lanes on that side.

    Parameters
    ----------
    geometry : RoadGeometry
        Extracted centerline and width profile.
    left_lanes : int
        Number of driving lanes on the left side of the reference line.
    right_lanes : int
        Number of driving lanes on the right side of the reference line.

    Returns
    -------
    xodr.Lanes
        Lane layout for a single road.
    """
    road_mark = xodr.RoadMark(xodr.RoadMarkType.broken, 0.15)
    center_lane = xodr.Lane(a=2.0)
    center_lane.add_roadmark(road_mark)
    lane_section = xodr.LaneSection(0.0, center_lane)

    left_lane_width = geometry.median_left_width / max(left_lanes, 1)
    right_lane_width = geometry.median_right_width / max(right_lanes, 1)

    for _ in range(left_lanes):
        lane = xodr.Lane(a=left_lane_width)
        lane.add_roadmark(road_mark)
        lane_section.add_left_lane(lane)

    for _ in range(right_lanes):
        lane = xodr.Lane(a=right_lane_width)
        lane.add_roadmark(road_mark)
        lane_section.add_right_lane(lane)

    lanes = xodr.Lanes()
    lanes.add_lanesection(lane_section)
    return lanes


def generate_opendrive(
    geometry: RoadGeometry,
    output_path: Path,
    name: str = "workzone",
    road_id: int = 1,
    left_lanes: int = 1,
    right_lanes: int = 1,
) -> Path:
    """
    Write an OpenDRIVE file from extracted road geometry.

    Parameters
    ----------
    geometry : RoadGeometry
        Centerline and lane widths derived from the ground cloud.
    output_path : Path
        Destination `.xodr` file path.
    name : str
        OpenDRIVE network name written to the header.
    road_id : int
        Numeric road identifier.
    left_lanes : int
        Driving lanes on the left side of the reference line.
    right_lanes : int
        Driving lanes on the right side of the reference line.

    Returns
    -------
    Path
        Path to the written `.xodr` file.
    """
    planview = centerline_to_planview(geometry.centerline_xy)
    lanes = build_lanes_from_geometry(geometry, left_lanes, right_lanes)
    road = xodr.Road(road_id, planview, lanes)

    odr = xodr.OpenDrive(name)
    odr.add_road(road)
    odr.adjust_roads_and_lanes()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    odr.write_xml(str(output_path))
    return output_path


def build_opendrive_from_ground(
    ground_path: Path,
    output_path: Path,
    name: str = "workzone",
    road_id: int = 1,
    num_stations: int = 40,
    slice_half_width: float = 0.12,
    min_slice_points: int = 5,
    left_lanes: int = 1,
    right_lanes: int = 1,
) -> Tuple[Path, RoadGeometry]:
    """
    Extract road geometry from a ground cloud and export an OpenDRIVE map.

    Parameters
    ----------
    ground_path : Path
        Ground point cloud produced by LiDAR preprocessing.
    output_path : Path
        Destination `.xodr` file path.
    name : str
        OpenDRIVE network name.
    road_id : int
        Numeric road identifier.
    num_stations : int
        Number of cross-section stations along the road axis.
    slice_half_width : float
        Half-width of each cross-section bin in meters.
    min_slice_points : int
        Minimum points required per station.
    left_lanes : int
        Driving lanes on the left side of the reference line.
    right_lanes : int
        Driving lanes on the right side of the reference line.

    Returns
    -------
    Tuple[Path, RoadGeometry]
        Written file path and the extracted geometry used for export.
    """
    ground_pcd = load_ground_point_cloud(ground_path)
    geometry = extract_road_geometry_from_ground(
        ground_pcd,
        num_stations=num_stations,
        slice_half_width=slice_half_width,
        min_slice_points=min_slice_points,
    )
    written_path = generate_opendrive(
        geometry,
        output_path,
        name=name,
        road_id=road_id,
        left_lanes=left_lanes,
        right_lanes=right_lanes,
    )
    return written_path, geometry


def load_opendrive(input_path: Path) -> RoadNetwork:
    """
    Parse an OpenDRIVE file into a road network object.

    Parameters
    ----------
    input_path : Path
        Path to the `.xodr` file.

    Returns
    -------
    RoadNetwork
        Parsed OpenDRIVE road network.
    """
    return RoadNetwork(str(input_path))


def parse_args() -> argparse.Namespace:
    """
    Parse command-line arguments for OpenDRIVE generation or inspection.

    Returns
    -------
    argparse.Namespace
        Parsed CLI arguments.
    """
    parser = argparse.ArgumentParser(
        description="Generate OpenDRIVE maps from ground clouds or inspect .xodr files."
    )
    parser.add_argument(
        "--ground",
        type=Path,
        default=None,
        help="Ground point cloud used to infer centerline and lane widths.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_DIR / "workzone_ground.xodr",
        help="Output .xodr path when generating from --ground.",
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=None,
        help="Existing .xodr file to inspect.",
    )
    parser.add_argument("--name", type=str, default="workzone", help="OpenDRIVE network name.")
    parser.add_argument("--road-id", type=int, default=1, help="Road identifier.")
    parser.add_argument(
        "--num-stations",
        type=int,
        default=40,
        help="Cross-section stations sampled along the road axis.",
    )
    parser.add_argument(
        "--slice-half-width",
        type=float,
        default=0.12,
        help="Half-width of each cross-section bin in meters.",
    )
    parser.add_argument(
        "--min-slice-points",
        type=int,
        default=5,
        help="Minimum points required to accept a station.",
    )
    parser.add_argument("--left-lanes", type=int, default=1, help="Left driving lanes.")
    parser.add_argument("--right-lanes", type=int, default=1, help="Right driving lanes.")
    return parser.parse_args()


def main() -> None:
    """Run OpenDRIVE generation or inspection from the command line."""
    args = parse_args()

    if args.ground is not None:
        output_path, geometry = build_opendrive_from_ground(
            args.ground,
            args.output,
            name=args.name,
            road_id=args.road_id,
            num_stations=args.num_stations,
            slice_half_width=args.slice_half_width,
            min_slice_points=args.min_slice_points,
            left_lanes=args.left_lanes,
            right_lanes=args.right_lanes,
        )
        network = load_opendrive(output_path)
        roads = network.get_roads()
        print(f"Ground cloud: {args.ground}")
        print(f"Wrote OpenDRIVE: {output_path}")
        print(f"Centerline stations: {len(geometry.centerline_xy)}")
        print(f"Road length: {geometry.total_length:.3f} m")
        print(
            f"Lane half-widths (median L/R): "
            f"{geometry.median_left_width:.3f} / {geometry.median_right_width:.3f} m"
        )
        print(f"Roads in network: {len(roads)}")
        return

    if args.input is not None:
        network = load_opendrive(args.input)
        roads = network.get_roads()
        print(f"Loaded OpenDRIVE: {args.input.name}")
        print(f"Roads: {len(roads)}")
        return

    raise SystemExit("Provide --ground to generate a map or --input to inspect an existing file.")


if __name__ == "__main__":
    main()
