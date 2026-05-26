from __future__ import annotations

from pathlib import Path

import numpy as np

from .io_utils import read_json, write_json
from .types import SemanticObject


def objects_to_database(objects: list[SemanticObject]) -> dict:
    return {
        "objects": [
            {
                "object_id": obj.object_id,
                "label": obj.label,
                "center_world": obj.center_world.tolist(),
                "confidence": obj.confidence,
                "num_observations": len(obj.frame_ids),
                "frame_ids": obj.frame_ids,
                "masks": obj.masks,
                "num_points": int(obj.points_world.shape[0]),
            }
            for obj in objects
        ]
    }


def save_database(path: str | Path, objects: list[SemanticObject]) -> None:
    write_json(path, objects_to_database(objects))


def load_database(path: str | Path) -> dict:
    return read_json(path)


def query_objects(database: dict, query: str, top_k: int = 5) -> list[dict]:
    terms = [part.lower() for part in query.replace(",", " ").split() if part.strip()]
    objects = database.get("objects", [])
    scored = []
    for obj in objects:
        label = obj["label"].lower()
        lexical_score = 1.0 if not terms else max((1.0 if term in label else 0.0) for term in terms)
        if lexical_score <= 0:
            continue
        center = np.asarray(obj["center_world"], dtype=float)
        scored.append(
            {
                **obj,
                "query_score": lexical_score * float(obj.get("confidence", 0.0)),
                "distance_from_origin_m": float(np.linalg.norm(center)),
            }
        )
    return sorted(scored, key=lambda item: item["query_score"], reverse=True)[:top_k]

