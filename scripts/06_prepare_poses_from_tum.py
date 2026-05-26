#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

from vlm_semantic_mapping.trajectory import (
    associate_poses,
    read_frame_timestamps,
    read_tum_trajectory,
    write_pose_files,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert a TUM trajectory into per-frame 4x4 pose files.")
    parser.add_argument("--scene-dir", default="data/scene_001")
    parser.add_argument("--trajectory", required=True, help="TUM file: timestamp tx ty tz qx qy qz qw")
    parser.add_argument("--max-dt", type=float, default=0.03, help="Maximum timestamp association gap in seconds.")
    parser.add_argument(
        "--input-is-tcw",
        action="store_true",
        help="Use this if the TUM trajectory is world-to-camera T_cw; output files will be inverted to T_wc.",
    )
    args = parser.parse_args()

    scene_dir = Path(args.scene_dir)
    frames = read_frame_timestamps(scene_dir / "frame_timestamps.csv")
    trajectory = read_tum_trajectory(args.trajectory)
    associated = associate_poses(frames, trajectory, max_dt_s=args.max_dt)
    write_pose_files(scene_dir / "poses", associated, invert=args.input_is_tcw)
    print(f"saved {len(associated)} / {len(frames)} pose files to {scene_dir / 'poses'}")


if __name__ == "__main__":
    main()

