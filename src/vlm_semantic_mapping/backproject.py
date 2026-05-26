from __future__ import annotations

import numpy as np

from .types import CameraIntrinsic


def mask_to_camera_points(
    depth: np.ndarray,
    mask: np.ndarray,
    intrinsic: CameraIntrinsic,
    min_depth_m: float = 0.1,
    max_depth_m: float = 8.0,
    max_points: int | None = None,
) -> np.ndarray:
    if depth.ndim != 2:
        raise ValueError("Depth image must be single-channel")

    valid_mask = mask.astype(bool)
    z = depth.astype(np.float32) / float(intrinsic.depth_scale)
    valid = valid_mask & np.isfinite(z) & (z >= min_depth_m) & (z <= max_depth_m)
    v, u = np.nonzero(valid)
    if u.size == 0:
        return np.empty((0, 3), dtype=np.float32)

    if max_points is not None and u.size > max_points:
        indices = np.linspace(0, u.size - 1, max_points, dtype=np.int64)
        u = u[indices]
        v = v[indices]

    z_valid = z[v, u]
    x = (u.astype(np.float32) - intrinsic.cx) * z_valid / intrinsic.fx
    y = (v.astype(np.float32) - intrinsic.cy) * z_valid / intrinsic.fy
    return np.stack([x, y, z_valid], axis=1)


def robust_center(points_xyz: np.ndarray) -> np.ndarray:
    if points_xyz.size == 0:
        raise ValueError("Cannot compute center for an empty point cloud")
    return np.median(points_xyz, axis=0)

