from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from vlm_semantic_mapping.trajectory import associate_poses, read_frame_timestamps, read_tum_trajectory, write_pose_files


def test_tum_trajectory_is_associated_and_written_as_pose_files(tmp_path: Path) -> None:
    timestamps_path = tmp_path / "frame_timestamps.csv"
    with timestamps_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["frame_id", "timestamp_s"])
        writer.writeheader()
        writer.writerow({"frame_id": "000000", "timestamp_s": "1.000"})
        writer.writerow({"frame_id": "000001", "timestamp_s": "1.100"})

    trajectory_path = tmp_path / "trajectory.txt"
    trajectory_path.write_text(
        "\n".join(
            [
                "# timestamp tx ty tz qx qy qz qw",
                "0.990 1 2 3 0 0 0 1",
                "1.110 4 5 6 0 0 0 1",
            ]
        ),
        encoding="utf-8",
    )

    frames = read_frame_timestamps(timestamps_path)
    trajectory = read_tum_trajectory(trajectory_path)
    associated = associate_poses(frames, trajectory, max_dt_s=0.02)
    write_pose_files(tmp_path / "poses", associated)

    assert sorted(associated) == ["000000", "000001"]
    pose0 = np.loadtxt(tmp_path / "poses" / "000000.txt")
    pose1 = np.loadtxt(tmp_path / "poses" / "000001.txt")
    np.testing.assert_allclose(pose0[:3, 3], [1, 2, 3])
    np.testing.assert_allclose(pose1[:3, 3], [4, 5, 6])


def test_write_pose_files_can_invert_tcw_to_twc(tmp_path: Path) -> None:
    pose_tcw = np.eye(4)
    pose_tcw[0, 3] = 2.0

    write_pose_files(tmp_path / "poses", {"000000": pose_tcw}, invert=True)

    pose_twc = np.loadtxt(tmp_path / "poses" / "000000.txt")
    np.testing.assert_allclose(pose_twc[0, 3], -2.0)

