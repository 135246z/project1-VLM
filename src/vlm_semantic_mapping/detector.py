from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from .io_utils import read_json, write_json
from .types import Detection


class DetectionSegmenter:
    def detect_and_segment(self, image_path: Path, prompt: str) -> list[Detection]:
        raise NotImplementedError


class PrecomputedDetectionSegmenter(DetectionSegmenter):
    def __init__(self, detection_dir: str | Path):
        self.detection_dir = Path(detection_dir)

    def detect_and_segment(self, image_path: Path, prompt: str) -> list[Detection]:
        detection_path = self.detection_dir / f"{image_path.stem}.json"
        if not detection_path.exists():
            return []
        items = read_json(detection_path)
        return [Detection.from_dict(item, base_dir=detection_path.parent.parent) for item in items]


class LangSAMDetectionSegmenter(DetectionSegmenter):
    def __init__(
        self,
        output_dir: str | Path,
        box_threshold: float = 0.35,
        text_threshold: float = 0.25,
        max_image_side: int | None = 640,
    ):
        try:
            from lang_sam import LangSAM
        except ImportError as exc:
            raise RuntimeError(
                "lang-sam is not installed. Install the optional VLM dependencies first."
            ) from exc

        self.model = LangSAM()
        self.output_dir = Path(output_dir)
        self.mask_dir = self.output_dir / "masks"
        self.detection_dir = self.output_dir / "detections"
        self.box_threshold = box_threshold
        self.text_threshold = text_threshold
        self.max_image_side = max_image_side
        if self.max_image_side and hasattr(self.model.gdino.processor, "image_processor"):
            self.model.gdino.processor.image_processor.size = {
                "shortest_edge": min(360, int(self.max_image_side)),
                "longest_edge": int(self.max_image_side),
            }

    def detect_and_segment(self, image_path: Path, prompt: str) -> list[Detection]:
        from PIL import Image

        image = Image.open(image_path).convert("RGB")
        original_width, original_height = image.size
        model_image, scale = self._resize_for_inference(image)
        prediction = self.model.predict(
            [model_image],
            [prompt],
            box_threshold=self.box_threshold,
            text_threshold=self.text_threshold,
        )
        result = prediction[0] if isinstance(prediction, list) else prediction
        masks = result.get("masks", [])
        boxes = result.get("boxes", [])
        scores = result.get("scores", [])
        labels = result.get("labels", [prompt] * len(boxes))

        self.mask_dir.mkdir(parents=True, exist_ok=True)
        detections: list[Detection] = []
        for idx, box in enumerate(boxes):
            label = str(labels[idx] if idx < len(labels) else prompt).replace(" ", "_")
            score = float(scores[idx] if idx < len(scores) else 1.0)
            mask_path = self.mask_dir / f"{image_path.stem}_{label}_{idx}.png"
            mask = masks[idx]
            if hasattr(mask, "detach"):
                mask = mask.detach().cpu().numpy()
            mask = np.asarray(mask)
            if mask.shape[:2] != (original_height, original_width):
                mask = cv2.resize(
                    mask.astype("uint8"),
                    (original_width, original_height),
                    interpolation=cv2.INTER_NEAREST,
                )
            if hasattr(box, "detach"):
                box = box.detach().cpu().numpy()
            scaled_box = tuple(float(v) / scale for v in box)
            cv2.imwrite(str(mask_path), ((mask > 0).astype("uint8") * 255))
            detections.append(
                Detection(
                    label=label,
                    score=score,
                    box_xyxy=scaled_box,
                    mask_path=mask_path,
                )
            )

        write_json(self.detection_dir / f"{image_path.stem}.json", [d.to_dict() for d in detections])
        return detections

    def _resize_for_inference(self, image):
        if not self.max_image_side:
            return image, 1.0
        width, height = image.size
        longest = max(width, height)
        if longest <= self.max_image_side:
            return image, 1.0
        scale = float(self.max_image_side) / float(longest)
        resized = image.resize((int(round(width * scale)), int(round(height * scale))))
        return resized, scale


def create_detection_segmenter(config: dict, output_dir: str | Path) -> DetectionSegmenter:
    detection_cfg = config.get("detection", {})
    backend = detection_cfg.get("backend", "precomputed")
    if backend == "precomputed":
        return PrecomputedDetectionSegmenter(Path(output_dir) / "detections")
    if backend == "langsam":
        return LangSAMDetectionSegmenter(
            output_dir=output_dir,
            box_threshold=float(detection_cfg.get("box_threshold", 0.35)),
            text_threshold=float(detection_cfg.get("text_threshold", 0.25)),
            max_image_side=int(detection_cfg["max_image_side"]) if detection_cfg.get("max_image_side") else None,
        )
    raise ValueError(f"Unsupported detection backend: {backend}")
