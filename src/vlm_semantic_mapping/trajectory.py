from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .pose_utils import pose_from_tum


@dataclass(frozen=True)
class FrameTimestamp:
    frame_id: str
    timestamp_s: float


@dataclass(frozen=True)
class TumPose:
    timestamp_s: float
    pose: np.ndarray


def read_frame_timestamps(path: str | Path) -> list[FrameTimestamp]:
    timestamps: list[FrameTimestamp] = []
    with Path(path).open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            timestamps.append(FrameTimestamp(frame_id=row["frame_id"], timestamp_s=float(row["timestamp_s"])))
    return timestamps


def read_tum_trajectory(path: str | Path) -> list[TumPose]:
    poses: list[TumPose] = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            parts = stripped.split()
            if len(parts) != 8:
                raise ValueError(f"TUM trajectory line must have 8 columns: {line.rstrip()}")
            timestamp, tx, ty, tz, qx, qy, qz, qw = [float(part) for part in parts]
            poses.append(TumPose(timestamp_s=timestamp, pose=pose_from_tum(tx, ty, tz, qx, qy, qz, qw)))
    return sorted(poses, key=lambda item: item.timestamp_s)


def associate_poses(
    frames: list[FrameTimestamp],
    trajectory: list[TumPose],
    max_dt_s: float = 0.03,
) -> dict[str, np.ndarray]:
    if not trajectory:
        raise ValueError("Trajectory is empty")

    associated: dict[str, np.ndarray] = {}
    pose_index = 0
    for frame in frames:
        while (
            pose_index + 1 < len(trajectory)
            and abs(trajectory[pose_index + 1].timestamp_s - frame.timestamp_s)
            <= abs(trajectory[pose_index].timestamp_s - frame.timestamp_s)
        ):
            pose_index += 1
        nearest = trajectory[pose_index]
        if abs(nearest.timestamp_s - frame.timestamp_s) <= max_dt_s:
            associated[frame.frame_id] = nearest.pose
    return associated


def write_pose_files(output_dir: str | Path, poses_by_frame: dict[str, np.ndarray], invert: bool = False) -> None:
    target = Path(output_dir)
    target.mkdir(parents=True, exist_ok=True)
    for frame_id, pose in poses_by_frame.items():
        matrix = np.linalg.inv(pose) if invert else pose
        np.savetxt(target / f"{frame_id}.txt", matrix, fmt="%.9f")

