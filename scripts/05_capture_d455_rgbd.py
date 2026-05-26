#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser(description="Capture aligned RGB-D frames from an Intel RealSense D455.")
    parser.add_argument("--scene-dir", default="data/scene_001")
    parser.add_argument("--num-frames", type=int, default=300)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--serial", default=None)
    parser.add_argument("--warmup-frames", type=int, default=30)
    parser.add_argument(
        "--identity-poses",
        action="store_true",
        help="Write identity T_wc files for geometry debugging only. This is not real trajectory recovery.",
    )
    args = parser.parse_args()

    try:
        import pyrealsense2 as rs
    except ImportError as exc:
        raise SystemExit("pyrealsense2 is not installed. Install the realsense extra or use the Docker command in README.") from exc

    scene_dir = Path(args.scene_dir)
    rgb_dir = scene_dir / "rgb"
    depth_dir = scene_dir / "depth"
    pose_dir = scene_dir / "poses"
    rgb_dir.mkdir(parents=True, exist_ok=True)
    depth_dir.mkdir(parents=True, exist_ok=True)
    if args.identity_poses:
        pose_dir.mkdir(parents=True, exist_ok=True)

    pipeline = rs.pipeline()
    config = rs.config()
    if args.serial:
        config.enable_device(args.serial)
    config.enable_stream(rs.stream.color, args.width, args.height, rs.format.bgr8, args.fps)
    config.enable_stream(rs.stream.depth, args.width, args.height, rs.format.z16, args.fps)

    profile = pipeline.start(config)
    align = rs.align(rs.stream.color)
    depth_sensor = profile.get_device().first_depth_sensor()
    depth_scale_m = float(depth_sensor.get_depth_scale())

    try:
        for _ in range(args.warmup_frames):
            pipeline.wait_for_frames()

        color_profile = profile.get_stream(rs.stream.color).as_video_stream_profile()
        intr = color_profile.get_intrinsics()
        intrinsic = {
            "width": int(intr.width),
            "height": int(intr.height),
            "fx": float(intr.fx),
            "fy": float(intr.fy),
            "cx": float(intr.ppx),
            "cy": float(intr.ppy),
            "depth_scale": float(1.0 / depth_scale_m),
            "depth_unit_m": depth_scale_m,
        }
        (scene_dir / "camera_intrinsic.json").write_text(json.dumps(intrinsic, indent=2), encoding="utf-8")

        with (scene_dir / "frame_timestamps.csv").open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["frame_id", "timestamp_s"])
            writer.writeheader()
            for frame_idx in range(args.num_frames):
                frames = align.process(pipeline.wait_for_frames())
                color_frame = frames.get_color_frame()
                depth_frame = frames.get_depth_frame()
                if not color_frame or not depth_frame:
                    continue

                frame_id = f"{frame_idx:06d}"
                color = np.asanyarray(color_frame.get_data())
                depth = np.asanyarray(depth_frame.get_data())
                timestamp_s = float(color_frame.get_timestamp()) / 1000.0

                cv2.imwrite(str(rgb_dir / f"{frame_id}.png"), color)
                cv2.imwrite(str(depth_dir / f"{frame_id}.png"), depth)
                writer.writerow({"frame_id": frame_id, "timestamp_s": f"{timestamp_s:.6f}"})

                if args.identity_poses:
                    np.savetxt(pose_dir / f"{frame_id}.txt", np.eye(4), fmt="%.9f")
    finally:
        pipeline.stop()


if __name__ == "__main__":
    main()

