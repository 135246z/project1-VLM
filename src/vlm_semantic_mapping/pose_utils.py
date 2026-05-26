from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .types import CameraIntrinsic


def load_intrinsic(path: str | Path) -> CameraIntrinsic:
    with Path(path).open("r", encoding="utf-8") as f:
        data = json.load(f)
    return CameraIntrinsic(
        width=int(data["width"]),
        height=int(data["height"]),
        fx=float(data["fx"]),
        fy=float(data["fy"]),
        cx=float(data["cx"]),
        cy=float(data["cy"]),
        depth_scale=float(data.get("depth_scale", 1000.0)),
    )


def load_pose(path: str | Path, invert: bool = False) -> np.ndarray:
    pose = np.loadtxt(path, dtype=np.float64)
    if pose.shape != (4, 4):
        raise ValueError(f"Pose file must contain a 4x4 matrix: {path}")
    if invert:
        pose = np.linalg.inv(pose)
    return pose


def quaternion_xyzw_to_matrix(qx: float, qy: float, qz: float, qw: float) -> np.ndarray:
    quat = np.asarray([qx, qy, qz, qw], dtype=np.float64)
    norm = float(np.linalg.norm(quat))
    if norm == 0.0:
        raise ValueError("Quaternion norm must be non-zero")
    qx, qy, qz, qw = quat / norm

    return np.asarray(
        [
            [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)],
            [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
            [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)],
        ],
        dtype=np.float64,
    )


def pose_from_tum(tx: float, ty: float, tz: float, qx: float, qy: float, qz: float, qw: float) -> np.ndarray:
    pose = np.eye(4, dtype=np.float64)
    pose[:3, :3] = quaternion_xyzw_to_matrix(qx, qy, qz, qw)
    pose[:3, 3] = [tx, ty, tz]
    return pose


def transform_points(points_xyz: np.ndarray, transform_4x4: np.ndarray) -> np.ndarray:
    if points_xyz.size == 0:
        return points_xyz.reshape(0, 3)
    ones = np.ones((points_xyz.shape[0], 1), dtype=points_xyz.dtype)
    homogeneous = np.concatenate([points_xyz, ones], axis=1)
    transformed = homogeneous @ transform_4x4.T
    return transformed[:, :3]
