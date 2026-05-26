from __future__ import annotations

import numpy as np

from vlm_semantic_mapping.fusion import ObjectFusion
from vlm_semantic_mapping.types import ObjectObservation


def observation(label: str, center: list[float]) -> ObjectObservation:
    points = np.asarray([center], dtype=float)
    return ObjectObservation(
        frame_id="000000",
        label=label,
        score=0.8,
        center_world=points[0],
        points_world=points,
    )


def test_object_fusion_merges_same_label_nearby_objects() -> None:
    fusion = ObjectFusion(merge_distance_m=0.3)

    fusion.add_observation(observation("chair", [0.0, 0.0, 1.0]))
    fusion.add_observation(observation("chair", [0.1, 0.0, 1.0]))
    fusion.add_observation(observation("table", [0.1, 0.0, 1.0]))

    assert len(fusion.objects) == 2
    chair = next(obj for obj in fusion.objects if obj.label == "chair")
    assert chair.frame_ids == ["000000", "000000"]
    np.testing.assert_allclose(chair.center_world, [0.05, 0.0, 1.0])

