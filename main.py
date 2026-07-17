"""Root entry point for the digital twin pipeline."""

import argparse
from pathlib import Path


def parse_args() -> argparse.Namespace:
    """
    Parse command-line arguments for the pipeline entry point.

    Returns
    -------
    argparse.Namespace
        Parsed CLI arguments including config path and stage name.
    """
    parser = argparse.ArgumentParser(
        description="Build a digital twin from LiDAR, stereo, and monocular imagery."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/default.yaml"),
        help="Path to pipeline configuration YAML.",
    )
    parser.add_argument(
        "--stage",
        choices=["all", "lidar", "cameras", "fuse", "export"],
        default="all",
        help="Pipeline stage to run.",
    )
    return parser.parse_args()


def main() -> None:
    """Dispatch the requested pipeline stage (stub)."""
    args = parse_args()
    print(f"Digital twin pipeline — config: {args.config}, stage: {args.stage}")
    print("See README.md for run commands for each module.")


if __name__ == "__main__":
    main()
