from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from vlm_semantic_mapping.database import objects_to_database, query_objects
from vlm_semantic_mapping.pipeline import build_map


def test_build_map_from_precomputed_mask(tmp_path: Path) -> None:
    scene = tmp_path / "scene"
    output = tmp_path / "outputs"
    (scene / "rgb").mkdir(parents=True)
    (scene / "depth").mkdir()
    (scene / "poses").mkdir()
    (output / "detections").mkdir(parents=True)
    (output / "masks").mkdir()

    cv2.imwrite(str(scene / "rgb" / "000000.png"), np.zeros((4, 4, 3), dtype=np.uint8))
    cv2.imwrite(str(scene / "depth" / "000000.png"), np.full((4, 4), 1000, dtype=np.uint16))
    np.savetxt(scene / "poses" / "000000.txt", np.eye(4))
    (scene / "camera_intrinsic.json").write_text(
        json.dumps({"width": 4, "height": 4, "fx": 2.0, "fy": 2.0, "cx": 1.0, "cy": 1.0, "depth_scale": 1000.0}),
        encoding="utf-8",
    )

    mask = np.zeros((4, 4), dtype=np.uint8)
    mask[1:3, 1:3] = 255
    mask_path = output / "masks" / "000000_chair_0.png"
    cv2.imwrite(str(mask_path), mask)
    (output / "detections" / "000000.json").write_text(
        json.dumps([{"label": "chair", "score": 0.9, "box_xyxy": [1, 1, 2, 2], "mask_path": str(mask_path)}]),
        encoding="utf-8",
    )

    objects = build_map(
        {
            "scene_dir": str(scene),
            "output_dir": str(output),
            "prompt": "chair",
            "detection": {"backend": "precomputed"},
            "mapping": {"min_mask_pixels": 1, "merge_distance_m": 0.3},
        }
    )

    database = objects_to_database(objects)
    results = query_objects(database, "chair")

    assert len(objects) == 1
    assert results[0]["label"] == "chair"
    np.testing.assert_allclose(objects[0].center_world, [0.25, 0.25, 1.0], atol=1e-6)

