"""Name a garment's top 1-3 colors: k-means in CIELAB, each centroid mapped to the nearest name in COLOR_NAMES."""
# Owner: Arun
# Level: 1, 2 (shared)
# In:   white-balanced image + mask
# Out:  colors, color_fractions, color_lab (see Garment)
# Mock: tests/fixtures/person.png + mask_top.png -> [red]; cutouts/g03_*.png -> [white, black]; person_tinted.png after white_balance -> same answers
#
# Usage:
#   colors, fractions, labs = dominant_colors(image_bgr, mask)            # defaults = config.yaml level1
#   dominant_colors(image_bgr, mask, k=cfg["kmeans_k"], top_k=cfg["color_top_k"], min_fraction=cfg["color_min_fraction"])

from __future__ import annotations

import numpy as np
from skimage.color import deltaE_ciede2000, rgb2lab
from sklearn.cluster import KMeans

from wardrobe.common.types import COLOR_NAMES

# Reference colors, as sRGB (R, G, B). Several anchors per name, because real fabric covers a range
# (e.g. light and dark gray). These are "typical clothing" shades, not pure primaries:
# pure navy (0, 0, 128) is far more saturated than any navy shirt. Tune these on real photos.
REFERENCE_RGB: dict[str, list[tuple[int, int, int]]] = {
    "black":  [(15, 15, 15), (35, 35, 38)],
    "white":  [(245, 245, 245), (225, 225, 222)],
    "gray":   [(80, 80, 80), (128, 128, 128), (175, 175, 175)],
    "red":    [(200, 35, 40), (150, 25, 30), (230, 50, 50)],
    "orange": [(240, 130, 30), (210, 100, 40)],
    "yellow": [(240, 210, 50), (225, 195, 90)],
    "green":  [(50, 140, 60), (30, 90, 40), (110, 140, 70)],
    "blue":   [(50, 100, 170), (70, 130, 200), (35, 75, 135)],
    "navy":   [(20, 35, 80), (30, 40, 65), (15, 25, 55)],
    "purple": [(110, 50, 150), (80, 40, 110)],
    "pink":   [(240, 150, 180), (220, 90, 140)],
    "brown":  [(110, 70, 40), (80, 50, 30), (150, 100, 60)],
    "beige":  [(220, 200, 165), (195, 175, 140)],
}
assert set(REFERENCE_RGB) == set(COLOR_NAMES), "REFERENCE_RGB must cover exactly COLOR_NAMES"

MAX_PIXELS = 20000   # k-means on a random subsample: same answer, much faster on 1280 px photos


def bgr_to_lab(pixels_bgr: np.ndarray) -> np.ndarray:
    """uint8 BGR (..., 3) -> float CIELAB (..., 3), L in [0, 100].
    Real CIELAB, NOT cv2.COLOR_BGR2LAB (OpenCV rescales L to 0-255 and shifts a, b by 128)."""
    rgb = pixels_bgr[..., ::-1].astype(np.float64) / 255.0
    return rgb2lab(rgb)


def _reference_table() -> tuple[np.ndarray, list[str]]:
    """Flatten REFERENCE_RGB into an (N, 3) LAB array + the color name of each row."""
    names, rgbs = [], []
    for name, anchors in REFERENCE_RGB.items():
        for rgb in anchors:
            names.append(name)
            rgbs.append(rgb[::-1])        # to BGR for bgr_to_lab
    return bgr_to_lab(np.array(rgbs, dtype=np.uint8)), names


_REF_LAB, _REF_NAMES = _reference_table()


def name_color(lab: np.ndarray | tuple[float, float, float]) -> str:
    """Nearest COLOR_NAMES entry to one LAB value, by CIEDE2000."""
    lab = np.broadcast_to(np.asarray(lab, dtype=np.float64), _REF_LAB.shape)
    return _REF_NAMES[int(np.argmin(deltaE_ciede2000(lab, _REF_LAB)))]


def dominant_colors(image: np.ndarray, mask: np.ndarray, k: int = 4, top_k: int = 3,
                    min_fraction: float = 0.15, seed: int = 0
                    ) -> tuple[list[str], list[float], list[tuple[float, float, float]]]:
    """Top 1-3 named colors of the masked pixels, most dominant first.

    image: BGR uint8 (H, W, 3), already white-balanced.  mask: bool (H, W).
    Returns (colors, color_fractions, color_lab), ready for the Garment fields.
    Fractions are shares of all garment pixels, so they can sum to < 1 if small clusters were dropped.
    """
    pixels = image[mask.astype(bool)]
    if len(pixels) == 0:
        return [], [], []

    rng = np.random.default_rng(seed)
    if len(pixels) > MAX_PIXELS:
        pixels = pixels[rng.choice(len(pixels), MAX_PIXELS, replace=False)]
    lab = bgr_to_lab(pixels)

    # 1. k-means in LAB (fewer clusters if the garment has fewer distinct colors, e.g. synthetic images)
    n_clusters = min(k, len(np.unique(pixels, axis=0)))
    km = KMeans(n_clusters=n_clusters, n_init=4, random_state=seed).fit(lab)
    counts = np.bincount(km.labels_, minlength=n_clusters)

    # 2. name each centroid, 3. merge clusters with the same name (pixel-weighted mean LAB)
    merged: dict[str, list] = {}           # name -> [pixel count, sum of LAB * count]
    for centroid, count in zip(km.cluster_centers_, counts):
        entry = merged.setdefault(name_color(centroid), [0, np.zeros(3)])
        entry[0] += count
        entry[1] += centroid * count

    # 4. drop small colors, keep the biggest top_k (always keep at least the biggest one)
    ranked = sorted(merged.items(), key=lambda kv: -kv[1][0])
    total = len(pixels)
    kept = [kv for i, kv in enumerate(ranked) if i == 0 or kv[1][0] / total >= min_fraction][:top_k]

    colors = [name for name, _ in kept]
    fractions = [round(float(c / total), 3) for _, (c, _) in kept]
    labs = [tuple(round(float(v), 2) for v in s / c) for _, (c, s) in kept]
    return colors, fractions, labs
