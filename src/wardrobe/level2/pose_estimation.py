"""Get body keypoints with the MediaPipe Pose Landmarker (Tasks API, one person per photo)."""
# Owner: Avery
# Level: 2
# In:   image
# Out:  Pose, or None if no person found
# Mock: your own photos; expected format: tests/fixtures/keypoints.json

from __future__ import annotations

from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from wardrobe.common.config import load_config
from wardrobe.common.types import Pose

_LANDMARKER = None   # loaded once per process

NUM_LANDMARKS = 33


def load_pose_landmarker(model_path: Optional[str | Path] = None):
    """Return a cached MediaPipe PoseLandmarker (image mode, one person).
    The model path defaults to level2.pose_model in config.yaml."""
    global _LANDMARKER
    if _LANDMARKER is not None:
        return _LANDMARKER

    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision

    model_path = Path(model_path or load_config()["level2"]["pose_model"])
    if not model_path.is_file():
        raise FileNotFoundError(
            f"Pose model not found: {model_path}. "
            "Run: python scripts/download_models.py --only pose"
        )

    options = vision.PoseLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
        running_mode=vision.RunningMode.IMAGE,
        num_poses=1,
    )
    _LANDMARKER = vision.PoseLandmarker.create_from_options(options)
    return _LANDMARKER


def landmarks_to_keypoints(landmarks, width: int, height: int) -> np.ndarray:
    """Convert 33 MediaPipe landmarks (x, y normalized to [0, 1]) to a (33, 3) float array
    of [x_px, y_px, visibility]. Points the model places outside the photo are kept as is."""
    kp = np.zeros((len(landmarks), 3), dtype=np.float64)
    for i, lm in enumerate(landmarks):
        kp[i, 0] = lm.x * width
        kp[i, 1] = lm.y * height
        kp[i, 2] = getattr(lm, "visibility", 1.0) or 0.0
    return kp


def estimate_pose(image: np.ndarray, landmarker=None) -> Optional[Pose]:
    """Find the person's 33 body keypoints in a BGR image.

    Returns Pose(keypoints=(33, 3) = x_px, y_px, visibility), or None if no person is found.
    """
    if image is None or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("image must be a BGR uint8 array of shape (H, W, 3)")

    import mediapipe as mp

    landmarker = landmarker or load_pose_landmarker()
    h, w = image.shape[:2]
    rgb = np.ascontiguousarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    result = landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))

    if not result.pose_landmarks:
        return None
    landmarks = result.pose_landmarks[0]
    if len(landmarks) != NUM_LANDMARKS:
        return None
    return Pose(keypoints=landmarks_to_keypoints(landmarks, w, h))


if __name__ == "__main__":
    # Quick try:  python -m wardrobe.level2.pose_estimation photo.jpg [out.jpg]
    import sys

    from wardrobe.common.io_utils import load_image, save_image
    from wardrobe.common.visualization import draw_pose

    if len(sys.argv) < 2:
        sys.exit("usage: python -m wardrobe.level2.pose_estimation <image> [output.jpg]")
    img = load_image(sys.argv[1])
    pose = estimate_pose(img)
    if pose is None:
        sys.exit("no person found")
    print(np.round(pose.keypoints, 1))
    if len(sys.argv) > 2:
        save_image(sys.argv[2], draw_pose(img, pose))
