"""Monocular and stereo camera preprocessing."""

import argparse
from pathlib import Path


def parse_args() -> argparse.Namespace:
    """
    Parse command-line arguments for camera preprocessing.

    Returns
    -------
    argparse.Namespace
        Parsed CLI arguments.
    """
    parser = argparse.ArgumentParser(description="Preprocess camera imagery.")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/default.yaml"),
    )
    return parser.parse_args()


def main() -> None:
    """Run camera preprocessing from the command line (stub)."""
    args = parse_args()
    print(f"Camera preprocessing stub — config: {args.config}")
    print("Implement: undistortion, rectification, disparity, SAM segmentation.")


if __name__ == "__main__":
    main()
