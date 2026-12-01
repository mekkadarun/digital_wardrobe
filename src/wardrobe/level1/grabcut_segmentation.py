"""Run GrabCut starting from the torso rectangle. The face is marked as definite background."""
# Owner: Avery
# Level: 1
# In:   image + torso BBox + face BBox
# Out:  rough foreground mask
# Mock: tests/fixtures/person.png + torso_box.json + face_box.json (compare to mask_top.png)

from __future__ import annotations

from typing import Optional

import cv2
import numpy as np

from wardrobe.common.config import load_config
from wardrobe.common.types import BBox


def _clip(box: BBox, h: int, w: int) -> tuple[int, int, int, int]:
    """BBox -> (x0, y0, x1, y1) clamped to the image. May be empty."""
    x0 = max(0, box.x)
    y0 = max(0, box.y)
    x1 = min(w, box.x + box.w)
    y1 = min(h, box.y + box.h)
    return x0, y0, x1, y1


def _init_mask(shape: tuple[int, int], torso: BBox, face: Optional[BBox]) -> np.ndarray:
    """GrabCut starting labels: background everywhere, probable foreground in the
    torso box, then the face box forced back to definite background."""
    h, w = shape
    mask = np.full((h, w), cv2.GC_BGD, dtype=np.uint8)

    x0, y0, x1, y1 = _clip(torso, h, w)
    if x1 > x0 and y1 > y0:
        mask[y0:y1, x0:x1] = cv2.GC_PR_FGD

    if face is not None:
        fx0, fy0, fx1, fy1 = _clip(face, h, w)
        if fx1 > fx0 and fy1 > fy0:
            mask[fy0:fy1, fx0:fx1] = cv2.GC_BGD   # after the torso, so it wins on overlap
    return mask


def grabcut_segment(
    image: np.ndarray,
    torso: BBox,
    face: Optional[BBox] = None,
    iters: Optional[int] = None,
) -> np.ndarray:
    """Rough garment mask from GrabCut seeded by the torso box (face = background).

    Returns bool (H, W). All-False if the torso box is empty or GrabCut fails.
    """
    if iters is None:
        iters = load_config()["level1"]["grabcut_iters"]

    h, w = image.shape[:2]
    mask = _init_mask((h, w), torso, face)
    if not (mask == cv2.GC_PR_FGD).any():
        return np.zeros((h, w), dtype=bool)

    bgd = np.zeros((1, 65), np.float64)
    fgd = np.zeros((1, 65), np.float64)
    try:
        cv2.grabCut(image, mask, None, bgd, fgd, int(iters), cv2.GC_INIT_WITH_MASK)
    except cv2.error:
        return np.zeros((h, w), dtype=bool)

    return (mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD)
