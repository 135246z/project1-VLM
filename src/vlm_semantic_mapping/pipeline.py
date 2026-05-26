from __future__ import annotations

from pathlib import Path

import cv2

from .backproject import mask_to_camera_points, robust_center
from .detector import create_detection_segmenter
from .fusion import ObjectFusion
from .pose_utils import load_intrinsic, load_pose, transform_points
from .types import ObjectObservation
from .visualize import save_detection_overlay


def list_rgb_frames(scene_dir: str | Path) -> list[Path]:
    rgb_dir = Path(scene_dir) / "rgb"
    frames = []
    for pattern in ("*.png", "*.jpg", "*.jpeg"):
        frames.extend(rgb_dir.glob(pattern))
    return sorted(frames)


def run_detection(config: dict) -> None:
    scene_dir = Path(config["scene_dir"])
    output_dir = Path(config.get("output_dir", "outputs"))
    prompt = config.get("prompt", "")
    detector = create_detection_segmenter(config, output_dir)

    vis_dir = output_dir / "vis"
    for image_path in list_rgb_frames(scene_dir):
        detections = detector.detect_and_segment(image_path, prompt)
        save_detection_overlay(image_path, detections, vis_dir / f"{image_path.stem}_detections.png")


def build_map(config: dict):
    scene_dir = Path(config["scene_dir"])
    output_dir = Path(config.get("output_dir", "outputs"))
    mapping_cfg = config.get("mapping", {})
    invert_pose = bool(config.get("pose_is_tcw", False))

    intrinsic = load_intrinsic(scene_dir / "camera_intrinsic.json")
    detector = create_detection_segmenter(config, output_dir)
    fusion = ObjectFusion(merge_distance_m=float(mapping_cfg.get("merge_distance_m", 0.3)))

    min_mask_pixels = int(mapping_cfg.get("min_mask_pixels", 20))
    for image_path in list_rgb_frames(scene_dir):
        frame_id = image_path.stem
        depth_path = scene_dir / "depth" / f"{frame_id}.png"
        pose_path = scene_dir / "poses" / f"{frame_id}.txt"
        if not depth_path.exists() or not pose_path.exists():
            continue

        depth = cv2.imread(str(depth_path), cv2.IMREAD_UNCHANGED)
        if depth is None:
            raise FileNotFoundError(depth_path)
        twc = load_pose(pose_path, invert=invert_pose)
        detections = detector.detect_and_segment(image_path, config.get("prompt", ""))

        for det in detections:
            if det.mask_path is None or not det.mask_path.exists():
                continue
            mask = cv2.imread(str(det.mask_path), cv2.IMREAD_GRAYSCALE)
            if mask is None or int((mask > 0).sum()) < min_mask_pixels:
                continue
            points_camera = mask_to_camera_points(
                depth=depth,
                mask=mask > 0,
                intrinsic=intrinsic,
                min_depth_m=float(mapping_cfg.get("min_depth_m", 0.1)),
                max_depth_m=float(mapping_cfg.get("max_depth_m", 8.0)),
                max_points=int(mapping_cfg.get("max_points_per_object", 5000)),
            )
            if points_camera.size == 0:
                continue
            points_world = transform_points(points_camera, twc)
            observation = ObjectObservation(
                frame_id=frame_id,
                label=det.label,
                score=det.score,
                center_world=robust_center(points_world),
                points_world=points_world,
                mask_path=det.mask_path,
                box_xyxy=det.box_xyxy,
            )
            fusion.add_observation(observation)

    return fusion.objects

