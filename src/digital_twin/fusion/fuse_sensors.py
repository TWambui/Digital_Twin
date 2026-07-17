"""Register and fuse LiDAR with camera-derived geometry."""

import argparse
from pathlib import Path


def parse_args() -> argparse.Namespace:
    """
    Parse command-line arguments for sensor fusion.

    Returns
    -------
    argparse.Namespace
        Parsed CLI arguments.
    """
    parser = argparse.ArgumentParser(description="Fuse multi-sensor data into a twin.")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/default.yaml"),
    )
    return parser.parse_args()


def main() -> None:
    """Run sensor fusion from the command line (stub)."""
    args = parse_args()
    print(f"Sensor fusion stub — config: {args.config}")
    print("Implement: registration, colorization, meshing, semantic overlay.")


if __name__ == "__main__":
    main()
