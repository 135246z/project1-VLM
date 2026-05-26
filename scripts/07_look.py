from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import open3d as o3d


def main() -> None:
    parser = argparse.ArgumentParser(description="View a PLY semantic map with a visible default style.")
    parser.add_argument("--ply", default="outputs/semantic_map.ply")
    parser.add_argument("--voxel-size", type=float, default=0.01)
    args = parser.parse_args()

    ply_path = Path(args.ply)
    if not ply_path.is_absolute():
        project_root = Path(__file__).resolve().parents[1]
        ply_path = project_root / ply_path

    pcd = o3d.io.read_point_cloud(str(ply_path))
    if pcd.is_empty():
        raise SystemExit(f"Point cloud is empty or could not be read: {ply_path}")

    if args.voxel_size > 0:
        pcd = pcd.voxel_down_sample(args.voxel_size)

    points = np.asarray(pcd.points)
    print(f"points: {len(points)}")
    print(f"min: {points.min(axis=0)}")
    print(f"max: {points.max(axis=0)}")

    pcd.paint_uniform_color([0.1, 0.75, 1.0])
    axis = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.5)

    o3d.visualization.draw_geometries(
        [pcd, axis],
        window_name="semantic_map",
        width=1280,
        height=720,
        lookat=points.mean(axis=0).tolist(),
        front=[0.0, -0.7, -0.7],
        up=[0.0, -1.0, 0.0],
        zoom=0.6,
    )


if __name__ == "__main__":
    main()
