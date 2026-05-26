from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .types import ObjectObservation, SemanticObject


@dataclass
class ObjectFusion:
    merge_distance_m: float = 0.3

    def __post_init__(self) -> None:
        self.objects: list[SemanticObject] = []

    def add_observation(self, observation: ObjectObservation) -> SemanticObject:
        target = self._find_match(observation)
        if target is None:
            target = SemanticObject(
                object_id=f"obj_{len(self.objects):04d}",
                label=observation.label,
                center_world=observation.center_world.astype(float),
                points_world=np.empty((0, 3), dtype=observation.points_world.dtype),
                scores=[],
                frame_ids=[],
                masks=[],
            )
            self.objects.append(target)

        target.points_world = np.concatenate([target.points_world, observation.points_world], axis=0)
        target.center_world = np.median(target.points_world, axis=0)
        target.scores.append(float(observation.score))
        target.frame_ids.append(observation.frame_id)
        if observation.mask_path:
            target.masks.append(str(observation.mask_path))
        return target

    def _find_match(self, observation: ObjectObservation) -> SemanticObject | None:
        best_object = None
        best_distance = float("inf")
        for obj in self.objects:
            if obj.label != observation.label:
                continue
            distance = float(np.linalg.norm(obj.center_world - observation.center_world))
            if distance < best_distance:
                best_distance = distance
                best_object = obj
        if best_object is not None and best_distance <= self.merge_distance_m:
            return best_object
        return None
