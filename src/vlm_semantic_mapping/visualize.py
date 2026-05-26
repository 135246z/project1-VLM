from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from .types import Detection, SemanticObject


def save_detection_overlay(image_path: str | Path, detections: list[Detection], output_path: str | Path) -> None:
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(image_path)
    for det in detections:
        x1, y1, x2, y2 = [int(round(v)) for v in det.box_xyxy]
        cv2.rectangle(image, (x1, y1), (x2, y2), (40, 220, 40), 2)
        cv2.putText(
            image,
            f"{det.label} {det.score:.2f}",
            (x1, max(20, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (40, 220, 40),
            2,
            cv2.LINE_AA,
        )
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(target), image)


def write_ascii_ply(path: str | Path, points: np.ndarray) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as f:
        f.write("ply\nformat ascii 1.0\n")
        f.write(f"element vertex {points.shape[0]}\n")
        f.write("property float x\nproperty float y\nproperty float z\n")
        f.write("end_header\n")
        for x, y, z in points:
            f.write(f"{x:.6f} {y:.6f} {z:.6f}\n")


def save_semantic_map_ply(path: str | Path, objects: list[SemanticObject]) -> None:
    if objects:
        points = np.concatenate([obj.points_world for obj in objects], axis=0)
    else:
        points = np.empty((0, 3), dtype=float)
    write_ascii_ply(path, points)

