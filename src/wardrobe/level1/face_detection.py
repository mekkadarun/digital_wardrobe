"""Find faces with the Viola-Jones Haar cascade."""
# Owner: Arun
# Level: 1
# In:   image
# Out:  BBox of largest face or None
# Mock: your own photos (synthetic face won't trigger Haar); expected format: tests/fixtures/face_box.json
#
# Usage:  face = detect_face(image_bgr)        # BBox or None
#         faces = detect_faces(image_bgr)      # all faces, largest first
#
# Pick: the largest face whose center is in the top 40% of the image (a head is above the clothes).
# Plain "largest" often picked hands or fabric patterns lower down: on 313 train-split images this rule
# raised correct faces 76% -> 81% and cut wrong faces 37 -> 9 (checked against MediaPipe's boxes).
# Haar only finds roughly frontal faces, so turned heads and sunglasses are expected misses (L1 failures).

from __future__ import annotations

from functools import lru_cache
from typing import Optional

import cv2
import numpy as np

from wardrobe.common.types import BBox

CASCADE = "haarcascade_frontalface_default.xml"
MIN_FACE_FRACTION = 0.04     # ignore "faces" smaller than 4% of the image width (texture false positives)
MAX_CENTER_Y = 0.4           # face center must be in the top 40% of the image


@lru_cache(maxsize=1)
def _cascade() -> cv2.CascadeClassifier:
    c = cv2.CascadeClassifier(cv2.data.haarcascades + CASCADE)
    if c.empty():
        raise RuntimeError(f"could not load {CASCADE} from {cv2.data.haarcascades}")
    return c


def detect_faces(image: np.ndarray, scale_factor: float = 1.1, min_neighbors: int = 5) -> list[BBox]:
    """All Haar face detections, largest first. image: BGR uint8."""
    gray = cv2.equalizeHist(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY))    # evens out lighting before Haar
    min_side = max(24, int(MIN_FACE_FRACTION * image.shape[1]))
    boxes = _cascade().detectMultiScale(gray, scaleFactor=scale_factor, minNeighbors=min_neighbors,
                                        minSize=(min_side, min_side))
    faces = [BBox(int(x), int(y), int(w), int(h)) for x, y, w, h in boxes]
    return sorted(faces, key=lambda b: b.w * b.h, reverse=True)


def pick_face(faces: list[BBox], image_height: int, max_center_y: float = MAX_CENTER_Y) -> Optional[BBox]:
    """Largest face (faces are sorted largest first) whose center is in the top max_center_y of the image."""
    return next((f for f in faces if f.y + f.h / 2 < max_center_y * image_height), None)


def detect_face(image: np.ndarray, max_center_y: float = MAX_CENTER_Y, **kwargs) -> Optional[BBox]:
    """The person's face (see pick_face), or None if Haar finds nothing usable."""
    return pick_face(detect_faces(image, **kwargs), image.shape[0], max_center_y)
