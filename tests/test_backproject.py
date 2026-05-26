from __future__ import annotations

import numpy as np

from vlm_semantic_mapping.backproject import mask_to_camera_points, robust_center
from vlm_semantic_mapping.types import CameraIntrinsic


def test_mask_to_camera_points_uses_depth_intrinsics_and_median_center() -> None:
    intrinsic = CameraIntrinsic(width=4, height=4, fx=2.0, fy=2.0, cx=1.0, cy=1.0, depth_scale=1000.0)
    depth = np.full((4, 4), 2000, dtype=np.uint16)
    mask = np.zeros((4, 4), dtype=bool)
    mask[1:3, 1:3] = True

    points = mask_to_camera_points(depth, mask, intrinsic)
    center = robust_center(points)

    assert points.shape == (4, 3)
    np.testing.assert_allclose(center, [0.5, 0.5, 2.0], atol=1e-6)

