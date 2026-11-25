"""Remove skin from the GrabCut foreground using k-means in CIELAB, then clean up with morphology."""
# Owner: Arun
# Level: 1
# In:   image + rough mask (+ optional face BBox for a per-person skin color)
# Out:  garment mask
# Mock: tests/fixtures/person.png + rough_mask_top.png -> should match mask_top.png
#
# Usage:  mask = refine_mask(image_bgr, rough_mask)               # generic skin tones
#         mask = refine_mask(image_bgr, rough_mask, face=bbox)    # skin color sampled from the person's face
#
# Rule: the biggest color cluster is always kept (it's the shirt). Other clusters are dropped if they
# look like skin or are tiny (noise). Patterned shirts keep all their stripe colors.
# TODO: swap _cleanup() for common.morphology once Avery's version is merged (same steps).

from __future__ import annotations

from typing import Optional

import cv2
import numpy as np
from skimage.color import deltaE_ciede2000
from sklearn.cluster import KMeans

from wardrobe.common.color import bgr_to_lab
from wardrobe.common.types import BBox

# Generic skin tones (sRGB), light to dark. Used when no face box is given.
SKIN_RGB = [(255, 224, 196), (234, 192, 160), (225, 175, 140), (198, 134, 94),
            (160, 105, 70), (120, 75, 50), (90, 56, 37)]
_SKIN_LAB = bgr_to_lab(np.array([c[::-1] for c in SKIN_RGB], dtype=np.uint8))

MAX_PIXELS = 20000


def skin_lab_from_face(image: np.ndarray, face: BBox) -> np.ndarray:
    """Median LAB of the face center (cheeks/nose; skips hair, eyes, background at the box edges). Shape (1, 3)."""
    x0, y0 = face.x + face.w // 4, face.y + face.h // 3
    patch = image[y0:y0 + face.h // 3, x0:x0 + face.w // 2]
    return np.median(bgr_to_lab(patch).reshape(-1, 3), axis=0, keepdims=True)


def is_skin(lab: np.ndarray, skin_refs: np.ndarray, max_delta_e: float) -> bool:
    """True if this LAB color is within max_delta_e (CIEDE2000) of any skin reference."""
    lab = np.broadcast_to(lab, skin_refs.shape)
    return bool(deltaE_ciede2000(lab, skin_refs).min() < max_delta_e)


def remove_skin(image: np.ndarray, mask: np.ndarray, face: Optional[BBox] = None, k: int = 4,
                max_delta_e: float = 12.0, min_cluster_fraction: float = 0.05, seed: int = 0) -> np.ndarray:
    """k-means on the masked LAB pixels; drop skin-colored and tiny clusters, always keep the biggest."""
    mask = mask.astype(bool)
    lab = bgr_to_lab(image[mask])
    if len(lab) < k:
        return mask.copy()

    rng = np.random.default_rng(seed)
    sample = lab[rng.choice(len(lab), MAX_PIXELS, replace=False)] if len(lab) > MAX_PIXELS else lab
    k = min(k, len(np.unique(sample, axis=0)))             # flat synthetic images have < k colors
    km = KMeans(n_clusters=k, n_init=4, random_state=seed).fit(sample)
    labels = km.predict(lab)                               # cluster of every foreground pixel
    fractions = np.bincount(labels, minlength=k) / len(labels)

    skin_refs = skin_lab_from_face(image, face) if face is not None else _SKIN_LAB
    biggest = int(np.argmax(fractions))
    keep = [c for c in range(k)
            if c == biggest or (fractions[c] >= min_cluster_fraction
                                and not is_skin(km.cluster_centers_[c], skin_refs, max_delta_e))]

    out = np.zeros_like(mask)
    out[mask] = np.isin(labels, keep)
    return out


def _cleanup(mask: np.ndarray, kernel: int = 5, max_hole_fraction: float = 0.05) -> np.ndarray:
    """Open (remove specks), close (seal cracks), keep the largest blob, fill small holes."""
    se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel, kernel))
    m = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, se)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, se)

    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    if n <= 1:
        return np.zeros(mask.shape, bool)
    m = lab == 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))

    # holes = background blobs not touching the border; fill the small ones (logos, specular spots)
    n, lab, stats, _ = cv2.connectedComponentsWithStats((~m).astype(np.uint8), connectivity=4)
    h, w = m.shape
    for i in range(1, n):
        x, y, bw, bh, area = stats[i]
        touches_border = x == 0 or y == 0 or x + bw == w or y + bh == h
        if not touches_border and area <= max_hole_fraction * m.sum():
            m[lab == i] = True
    return m


def refine_mask(image: np.ndarray, rough_mask: np.ndarray, face: Optional[BBox] = None,
                k: int = 4, morph_kernel: int = 5) -> np.ndarray:
    """GrabCut mask -> garment mask: remove skin, then morphology cleanup. Returns bool (H, W)."""
    return _cleanup(remove_skin(image, rough_mask, face=face, k=k), kernel=morph_kernel)
