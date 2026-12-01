"""Mask cleanup: opening, closing, hole filling, largest connected component."""
# Owner: Avery
# In:   mask
# Out:  cleaned mask
# Mock: tests/fixtures/rough_mask_top.png

# Usage:  mask = clean_mask(rough_mask)                       # default kernel 5
#         mask = clean_mask(rough_mask, kernel=cfg["level1"]["morph_kernel"])
#
# Steps (same order as refinement._cleanup, so it can be swapped in directly):
#   1. open  -> removes small specks of noise
#   2. close -> seals thin cracks and gaps
#   3. keep only the largest connected blob (the garment)
#   4. fill small enclosed holes (logos, shiny spots), but not big gaps like the space between arm and body

from __future__ import annotations

import cv2
import numpy as np


def _to_uint8(mask: np.ndarray) -> np.ndarray:
    """Any mask (bool, 0/1, 0/255) -> uint8 0/1."""
    return (np.asarray(mask) > 0).astype(np.uint8)


def open_close(mask: np.ndarray, kernel: int = 5) -> np.ndarray:
    """Opening then closing with an elliptical kernel. Returns bool (H, W)."""
    if kernel < 1:
        return np.asarray(mask) > 0
    se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel, kernel))
    m = cv2.morphologyEx(_to_uint8(mask), cv2.MORPH_OPEN, se)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, se)
    return m.astype(bool)


def keep_largest_component(mask: np.ndarray) -> np.ndarray:
    """Keep only the biggest connected blob (8-connected). Empty mask -> empty mask."""
    n, labels, stats, _ = cv2.connectedComponentsWithStats(_to_uint8(mask), connectivity=8)
    if n <= 1:                                   # label 0 is background, so nothing found
        return np.zeros(np.shape(mask), dtype=bool)
    biggest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return labels == biggest


def fill_holes(mask: np.ndarray, max_hole_fraction: float = 0.05) -> np.ndarray:
    """Fill background blobs that are fully enclosed by the mask and smaller than
    max_hole_fraction x mask area. Blobs touching the image border are never filled."""
    m = np.asarray(mask) > 0
    area = int(m.sum())
    if area == 0:
        return m.copy()

    n, labels, stats, _ = cv2.connectedComponentsWithStats((~m).astype(np.uint8), connectivity=4)
    h, w = m.shape
    out = m.copy()
    for i in range(1, n):
        x, y, bw, bh, hole_area = stats[i]
        touches_border = x == 0 or y == 0 or x + bw == w or y + bh == h
        if not touches_border and hole_area <= max_hole_fraction * area:
            out[labels == i] = True
    return out


def clean_mask(mask: np.ndarray, kernel: int = 5, max_hole_fraction: float = 0.05) -> np.ndarray:
    """Full cleanup: open/close -> largest component -> fill small holes. Returns bool (H, W)."""
    m = open_close(mask, kernel)
    m = keep_largest_component(m)
    return fill_holes(m, max_hole_fraction)