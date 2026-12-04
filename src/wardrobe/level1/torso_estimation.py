"""Estimate the torso rectangle from the face box using body proportions."""
# Owner: Arun
# Level: 1
# In:   face BBox + image shape
# Out:  torso BBox
# Mock: tests/fixtures/face_box.json -> tests/fixtures/torso_box.json
#
# Usage:  torso = estimate_torso(face, image.shape)    # widths/heights in face units from config.yaml level1
#
# Rule of thumb: shoulders are about 3 face widths across, and a T-shirt runs about 3 face heights
# from the chin. The box is centered under the face and starts at the chin.

from __future__ import annotations

from typing import Optional

from wardrobe.common.types import BBox


def estimate_torso(face: BBox, image_shape: tuple, width_faces: float = 3.0,
                   height_faces: float = 3.0) -> Optional[BBox]:
    """Torso box below the face, clipped to the image. None if nothing of it is inside the image."""
    h_img, w_img = image_shape[:2]
    cx = face.x + face.w / 2
    w, h = width_faces * face.w, height_faces * face.h
    x0, y0 = round(cx - w / 2), face.y + face.h
    x1, y1 = round(cx + w / 2), round(y0 + h)

    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(w_img, x1), min(h_img, y1)
    if x1 <= x0 or y1 <= y0:
        return None
    return BBox(x0, y0, x1 - x0, y1 - y0)
