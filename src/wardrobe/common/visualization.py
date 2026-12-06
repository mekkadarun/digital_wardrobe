"""Figures: mask overlays, boxes, keypoints, prompts, color swatches, and side-by-side panels / grids."""
# Owner: Arun
# Level: 1, 2
# In:   image (BGR) + masks / BBox / Pose / PointPrompts / color names
# Out:  annotated BGR image (input is never modified)
# Mock: tests/fixtures/person.png + mask_top.png + face_box.json + keypoints.json + prompts_upper.json
#
# Usage:  vis = overlay_mask(img, mask)                      # garment tinted green, outlined
#         vis = draw_box(vis, face, (0, 255, 255), "face")
#         vis = draw_pose(vis, pose); vis = draw_prompts(vis, prompts)
#         strip = panel([img, vis, cutout], ["photo", "mask", "cutout"])   # same height, titled
#         sheet = grid([strip1, strip2, strip3], cols=1)
#         save_image("outputs/figure.jpg", sheet)            # common.io_utils

from __future__ import annotations

from typing import Optional, Sequence

import cv2
import numpy as np

from wardrobe.common.types import BBox, PointPrompts, Pose

GREEN, RED, YELLOW, CYAN, MAGENTA, BLUE, WHITE, BLACK = (
    (60, 200, 60), (40, 40, 230), (0, 220, 255), (230, 200, 0), (220, 60, 220), (230, 120, 30), (255, 255, 255),
    (0, 0, 0))

# Swatch colors (BGR) for COLOR_NAMES: one clear shade each, for legends
SWATCH_BGR = {
    "black": (20, 20, 20), "white": (245, 245, 245), "gray": (128, 128, 128), "red": (40, 35, 200),
    "orange": (30, 130, 240), "yellow": (50, 210, 240), "green": (60, 140, 50), "blue": (170, 100, 50),
    "navy": (80, 35, 20), "purple": (150, 50, 110), "pink": (180, 150, 240), "brown": (40, 70, 110),
    "beige": (165, 200, 220),
}

# MediaPipe pose: upper body + legs (no face/hands), enough to read the skeleton
POSE_EDGES = ((11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (11, 23), (12, 24), (23, 24),
              (23, 25), (25, 27), (24, 26), (26, 28))


def _thick(image: np.ndarray) -> int:
    return max(2, round(max(image.shape[:2]) / 400))


def overlay_mask(image: np.ndarray, mask: np.ndarray, color=GREEN, alpha: float = 0.45,
                 outline: bool = True) -> np.ndarray:
    """Tint the mask area with color and draw its outline."""
    out = image.copy()
    m = np.asarray(mask, bool)
    if m.shape != image.shape[:2]:
        raise ValueError(f"mask {m.shape} does not match image {image.shape[:2]}")
    out[m] = (out[m] * (1 - alpha) + np.array(color) * alpha).astype(np.uint8)
    if outline:
        draw_outline(out, m, color, inplace=True)
    return out


def draw_outline(image: np.ndarray, mask: np.ndarray, color=MAGENTA, thickness: Optional[int] = None,
                 inplace: bool = False) -> np.ndarray:
    """Outline of a mask (e.g. the ground truth on top of a predicted overlay)."""
    out = image if inplace else image.copy()
    cnts, _ = cv2.findContours(np.asarray(mask, np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(out, cnts, -1, color, thickness or _thick(image))
    return out


def draw_box(image: np.ndarray, box: Optional[BBox], color=YELLOW, label: str = "",
             below: bool = False) -> np.ndarray:
    """Rectangle (+ label above it, or below with below=True). box=None returns an unchanged copy."""
    out = image.copy()
    if box is None:
        return out
    t = _thick(image)
    cv2.rectangle(out, (box.x, box.y), (box.x + box.w, box.y + box.h), color, t)
    if label:
        if below:
            put_label(out, label, (box.x, box.y + box.h + 2), color)
        else:
            put_label(out, label, (box.x, max(0, box.y - 4)), color, anchor="bottom")
    return out


def draw_pose(image: np.ndarray, pose, min_visibility: float = 0.5) -> np.ndarray:
    """Skeleton lines + joints. pose: Pose or (33, 3) array of x_px, y_px, visibility."""
    kp = np.asarray(pose.keypoints if isinstance(pose, Pose) else pose, float)
    out, t = image.copy(), _thick(image)
    ok = kp[:, 2] >= min_visibility
    for a, b in POSE_EDGES:
        if ok[a] and ok[b]:
            cv2.line(out, tuple(map(int, kp[a, :2])), tuple(map(int, kp[b, :2])), CYAN, t)
    for i in np.flatnonzero(ok):
        cv2.circle(out, tuple(map(int, kp[i, :2])), t + 2, WHITE, -1)
    return out


def draw_prompts(image: np.ndarray, prompts: PointPrompts) -> np.ndarray:
    """SAM point prompts: green = positive (garment), red = negative (not garment)."""
    out, t = image.copy(), _thick(image)
    for (x, y), lab in zip(np.asarray(prompts.points), np.asarray(prompts.labels)):
        cv2.circle(out, (int(x), int(y)), 3 * t, GREEN if lab == 1 else RED, -1)
        cv2.circle(out, (int(x), int(y)), 3 * t, WHITE, 1)
    return out


def put_label(image: np.ndarray, text: str, org=(5, 5), color=WHITE, scale: Optional[float] = None,
              anchor: str = "top") -> np.ndarray:
    """Text on a dark box (readable on any background). Draws in place and returns image."""
    scale = scale or max(0.5, image.shape[0] / 700)
    th = max(1, round(scale * 1.6))
    (w, h), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, th)
    x, y = int(org[0]), int(org[1]) if anchor == "top" else int(org[1]) - h - base - 4
    y = max(0, y)
    cv2.rectangle(image, (x, y), (x + w + 6, y + h + base + 4), BLACK, -1)
    cv2.putText(image, text, (x + 3, y + h + 2), cv2.FONT_HERSHEY_SIMPLEX, scale, color, th, cv2.LINE_AA)
    return image


def color_swatches(colors: Sequence[str], fractions: Optional[Sequence[float]] = None, width: int = 300,
                   height: int = 60) -> np.ndarray:
    """Horizontal strip, one block per color name (width proportional to fraction if given), name written in it."""
    strip = np.full((height, width, 3), 255, np.uint8)
    if not colors:
        return put_label(strip, "no garment", (5, 5), WHITE, 0.5)
    fr = np.asarray(fractions if fractions else [1] * len(colors), float)
    edges = np.round(np.concatenate([[0], np.cumsum(fr / fr.sum())]) * width).astype(int)
    for c, x0, x1 in zip(colors, edges[:-1], edges[1:]):
        bgr = SWATCH_BGR.get(c, (200, 200, 200))
        strip[:, x0:x1] = bgr
        ink = BLACK if sum(bgr) > 380 else WHITE
        cv2.putText(strip, c, (x0 + 4, height // 2 + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, ink, 1, cv2.LINE_AA)
    cv2.rectangle(strip, (0, 0), (width - 1, height - 1), (160, 160, 160), 1)
    return strip


def fit_height(image: np.ndarray, height: int) -> np.ndarray:
    s = height / image.shape[0]
    return cv2.resize(image, (max(1, round(image.shape[1] * s)), height),
                      interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)


def panel(images: Sequence[np.ndarray], titles: Sequence[str] = (), height: int = 360, gap: int = 6) -> np.ndarray:
    """Images side by side at the same height, each with an optional title, on a white background."""
    tiles = []
    for i, im in enumerate(images):
        im = im if im.ndim == 3 else cv2.cvtColor(np.asarray(im, np.uint8) * (255 if im.dtype == bool else 1),
                                                   cv2.COLOR_GRAY2BGR)
        t = fit_height(im, height)
        if i < len(titles) and titles[i]:
            put_label(t, titles[i], (0, 0), WHITE, 0.55)
        tiles.append(t)
        tiles.append(np.full((height, gap, 3), 255, np.uint8))
    return np.hstack(tiles[:-1]) if tiles else np.full((height, 1, 3), 255, np.uint8)


def grid(images: Sequence[np.ndarray], cols: int = 1, gap: int = 10) -> np.ndarray:
    """Stack images in rows of `cols`, padding with white (images may differ in size)."""
    if not images:
        return np.full((1, 1, 3), 255, np.uint8)
    rows = [images[i:i + cols] for i in range(0, len(images), cols)]
    cell_w = max(im.shape[1] for im in images)
    out = []
    for row in rows:
        h = max(im.shape[0] for im in row)
        cells = []
        for k in range(cols):
            c = np.full((h, cell_w, 3), 255, np.uint8)
            if k < len(row):
                c[:row[k].shape[0], :row[k].shape[1]] = row[k]
            cells += [c, np.full((h, gap, 3), 255, np.uint8)]
        line = np.hstack(cells[:-1])
        out += [line, np.full((gap, line.shape[1], 3), 255, np.uint8)]
    return np.vstack(out[:-1])


def garment_view(image: np.ndarray, mask: Optional[np.ndarray], truth: Optional[np.ndarray] = None,
                 face: Optional[BBox] = None, torso: Optional[BBox] = None, ref_face: Optional[BBox] = None,
                 colors: Sequence[str] = (), fractions: Optional[Sequence[float]] = None, title: str = "",
                 height: int = 360) -> np.ndarray:
    """One result as a row: [photo + boxes] [predicted mask (green) vs truth outline (magenta)] [cutout + colors].
    ref_face: a reference face box (e.g. MediaPipe's), drawn thin blue to show a wrong or missed detection."""
    boxes = draw_box(image, ref_face, BLUE, "reference", below=True) if ref_face else image.copy()
    boxes = draw_box(draw_box(boxes, face, YELLOW, "face"), torso, CYAN, "torso box")
    over = image.copy() if mask is None else overlay_mask(image, mask)
    if truth is not None:
        draw_outline(over, truth, MAGENTA, inplace=True)
    if mask is not None and mask.any():
        ys, xs = np.nonzero(mask)
        crop = np.full((ys.max() - ys.min() + 1, xs.max() - xs.min() + 1, 3), 255, np.uint8)
        m = mask[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
        crop[m] = image[ys.min():ys.max() + 1, xs.min():xs.max() + 1][m]
    else:
        crop = np.full((image.shape[0], image.shape[0] // 2, 3), 235, np.uint8)
        put_label(crop, "no garment", (5, 5))
    cut = fit_height(crop, height - 50)
    cut = np.vstack([cut, np.full((10, cut.shape[1], 3), 255, np.uint8),
                     color_swatches(list(colors), fractions, cut.shape[1], 40)])
    row = panel([boxes, over, cut], ["photo + boxes", "mask (green) / truth (magenta)", "cutout + colors"], height)
    if title:
        bar = np.full((34, row.shape[1], 3), 255, np.uint8)
        cv2.putText(bar, title, (4, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65, BLACK, 2, cv2.LINE_AA)
        row = np.vstack([bar, row])
    return row
