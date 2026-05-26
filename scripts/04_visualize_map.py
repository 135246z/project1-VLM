#!/usr/bin/env python3
from __future__ import annotations

import argparse


def main() -> None:
    parser = argparse.ArgumentParser(description="Visualize semantic_map.ply with Open3D.")
    parser.add_argument("--ply", default="outputs/semantic_map.ply")
    args = parser.parse_args()

    try:
        import open3d as o3d
    except ImportError as exc:
        raise SystemExit("Open3D is not installed. Run: python -m pip install -e '.[vis]'") from exc

    cloud = o3d.io.read_point_cloud(args.ply)
    o3d.visualization.draw_geometries([cloud])


if __name__ == "__main__":
    main()

