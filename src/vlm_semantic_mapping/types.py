from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np


@dataclass(frozen=True)
class CameraIntrinsic:
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    depth_scale: float = 1000.0


@dataclass
class Detection:
    label: str
    score: float
    box_xyxy: tuple[float, float, float, float]
    mask_path: Path | None = None

    @classmethod
    def from_dict(cls, item: dict[str, Any], base_dir: Path | None = None) -> "Detection":
        mask_path = item.get("mask_path")
        resolved_mask = None
        if mask_path:
            resolved_mask = Path(mask_path)
            if base_dir is not None and not resolved_mask.is_absolute():
                resolved_mask = resolved_mask if resolved_mask.exists() else base_dir / resolved_mask
        return cls(
            label=str(item["label"]),
            score=float(item.get("score", 1.0)),
            box_xyxy=tuple(float(v) for v in item["box_xyxy"]),
            mask_path=resolved_mask,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "score": self.score,
            "box_xyxy": list(self.box_xyxy),
            "mask_path": str(self.mask_path) if self.mask_path else None,
        }


@dataclass
class ObjectObservation:
    frame_id: str
    label: str
    score: float
    center_world: np.ndarray
    points_world: np.ndarray
    mask_path: Path | None = None
    box_xyxy: tuple[float, float, float, float] | None = None


@dataclass
class SemanticObject:
    object_id: str
    label: str
    center_world: np.ndarray
    points_world: np.ndarray
    scores: list[float] = field(default_factory=list)
    frame_ids: list[str] = field(default_factory=list)
    masks: list[str] = field(default_factory=list)

    @property
    def confidence(self) -> float:
        return float(np.mean(self.scores)) if self.scores else 0.0
