"""Level 2 end to end: photo in, one cutout per garment out, each with a category and color."""
# Owner: Chloe (integration)
# Level: 2
# In:   image path
# Out:  list[Garment]
#
# Flow (one photo):
#   load -> pose -> prompts (upper, lower) -> SAM (image embedded once) -> clean_mask
#        -> categorize (top / bottom / dress, duplicate dresses merged)
#        -> white balance -> dominant_colors -> Garment (cutout on white, cropped)
#
# Usage:
#   from wardrobe.level2.pipeline import Level2Pipeline, run
#   garments = run("data/raw/IMG_0001.jpg")             # one-off
#
#   pipe = Level2Pipeline()                             # load MediaPipe + SAM once
#   for path in paths:                                  # e.g. in scripts/run_level2.py
#       garments = pipe.run(path)
#       rows += prediction_rows(path, garments)         # L2_PRED_COLUMNS rows
#       save_masks(garments, path, out_dir / "masks")   # <stem>__<category>.png for mask_metrics
#
# Quick try:  python -m wardrobe.level2.pipeline <image> [out_dir]

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional, Union

import numpy as np

from wardrobe.common import io_utils
from wardrobe.common.color import dominant_colors
from wardrobe.common.config import get, load_config
from wardrobe.common.morphology import clean_mask
from wardrobe.common.types import CATEGORIES, Garment, PointPrompts, Pose
from wardrobe.common.white_balance import white_balance
from wardrobe.level2.categorization import categorize
from wardrobe.level2.pose_estimation import estimate_pose, load_pose_landmarker
from wardrobe.level2.prompt_generation import generate_prompts
from wardrobe.level2.sam_segmentation import SamSegmenter

log = logging.getLogger(__name__)

PathLike = Union[str, Path]

# SAM masks smaller than this share of the photo are noise, not a garment.
MIN_MASK_FRACTION = 0.005

# Used only if categorize() can't place the body (shoulders hidden): label by prompt region.
REGION_FALLBACK = {"upper": "top", "lower": "bottom"}

# Defaults if config.yaml has no value (same defaults as the modules themselves).
DEFAULTS = {
    "morph_kernel": 5,
    "white_balance": "gray_world",
    "kmeans_k": 4,
    "color_top_k": 3,
    "color_min_fraction": 0.15,
}


def _setting(cfg: dict, key: str):
    """level2.<key> if set, else level1.<key> (shared settings), else the module default."""
    for section in ("level2", "level1"):
        value = get(cfg, f"{section}.{key}", None)
        if value is not None:
            return value
    return DEFAULTS[key]


# ------------------------------------------------------------------ helpers

def make_cutout(image: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Garment.cutout: BGR, garment on white, cropped to the mask's bounding box."""
    ys, xs = np.nonzero(mask)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    crop = image[y0:y1, x0:x1].copy()
    crop[~mask[y0:y1, x0:x1]] = 255
    return crop


def _big_enough(mask: np.ndarray) -> bool:
    return bool(mask.any()) and mask.mean() >= MIN_MASK_FRACTION


def _label_masks(masks: list[np.ndarray], regions: list[str], pose: Pose,
                 name: str) -> list[tuple[np.ndarray, str]]:
    """categorize(); if the pose can't be used (shoulders hidden, not upright),
    fall back to upper -> top, lower -> bottom so the photo isn't lost."""
    try:
        return categorize(masks, pose)
    except ValueError as err:
        log.warning("%s: categorize failed (%s); labeling by prompt region", name, err)
        return [(m, REGION_FALLBACK[r]) for m, r in zip(masks, regions)]


# ----------------------------------------------------------------- pipeline

class Level2Pipeline:
    """Holds the MediaPipe landmarker and SAM so a batch only loads them once."""

    def __init__(self, config_path: Optional[PathLike] = None):
        self.cfg = load_config(config_path)
        self.morph_kernel = int(_setting(self.cfg, "morph_kernel"))
        self.wb_method = _setting(self.cfg, "white_balance")
        self.color_kwargs = dict(
            k=int(_setting(self.cfg, "kmeans_k")),
            top_k=int(_setting(self.cfg, "color_top_k")),
            min_fraction=float(_setting(self.cfg, "color_min_fraction")),
        )
        self.landmarker = load_pose_landmarker()
        self.segmenter = SamSegmenter()

    def run(self, image_path: PathLike) -> list[Garment]:
        image_path = Path(image_path)
        return self.run_image(io_utils.load_image(image_path), source=image_path.name)

    def run_image(self, image: np.ndarray, source: str = "") -> list[Garment]:
        """Same as run(), for a BGR image already in memory."""
        name = source or "<image>"

        # 1. pose
        pose = estimate_pose(image, landmarker=self.landmarker)
        if pose is None:
            log.warning("%s: no person found", name)
            return []

        # 2. prompts: 0-2 PointPrompts, always (upper, lower)
        prompts: list[PointPrompts] = generate_prompts(pose, image.shape)
        if not prompts:
            log.warning("%s: no visible torso or legs to prompt SAM", name)
            return []

        # 3 + 4. SAM (embed the photo once), then morphology cleanup
        self.segmenter.set_image(image)
        masks, regions = [], []
        for p in prompts:
            mask = clean_mask(self.segmenter.predict(p), kernel=self.morph_kernel)
            if _big_enough(mask):
                masks.append(mask)
                regions.append(p.region)
            else:
                log.info("%s: %s mask empty or too small, dropped", name, p.region)
        if not masks:
            log.warning("%s: no usable garment masks", name)
            return []

        # 5. categorize (sorted top, bottom, dress; duplicate dresses merged)
        labeled = _label_masks(masks, regions, pose, name)

        # 6. color on the white-balanced photo; cutout from the original photo
        balanced = white_balance(image, method=self.wb_method)
        garments: list[Garment] = []
        for mask, category in labeled:
            if not mask.any():
                continue
            colors, fractions, labs = dominant_colors(balanced, mask, **self.color_kwargs)
            garments.append(Garment(
                mask=mask,
                cutout=make_cutout(image, mask),
                category=category,
                colors=colors,
                color_fractions=fractions,
                color_lab=labs,
                source=source,
            ))
        return garments


_default: Optional[Level2Pipeline] = None


def run(image_path: PathLike) -> list[Garment]:
    """One-call entry point; the models are loaded on the first call and reused."""
    global _default
    if _default is None:
        _default = Level2Pipeline()
    return _default.run(image_path)


# ------------------------------------------------------------------- outputs

def prediction_rows(image_path: PathLike, garments: list[Garment]) -> list[dict]:
    """One L2_PRED_COLUMNS row per garment (photo, garment_index, category, color_1..3)."""
    photo = Path(image_path).name
    rows = []
    for i, g in enumerate(garments):
        colors = list(g.colors) + [""] * (3 - len(g.colors))
        rows.append({"photo": photo, "garment_index": i, "category": g.category,
                     "color_1": colors[0], "color_2": colors[1], "color_3": colors[2]})
    return rows


def save_masks(garments: list[Garment], image_path: PathLike, out_dir: PathLike) -> list[Path]:
    """Write one <image_stem>__<category>.png (0/255) per category, the same naming as
    data/labels/. Garments with the same category are merged into one mask, like the
    dataset's labels (shirt + jacket are both one "top")."""
    stem = Path(image_path).stem
    by_category: dict[str, np.ndarray] = {}
    for g in garments:
        by_category[g.category] = by_category.get(g.category, False) | g.mask
    written = []
    for category in CATEGORIES:
        if category in by_category:
            path = Path(out_dir) / f"{stem}__{category}.png"
            io_utils.save_mask(path, by_category[category])
            written.append(path)
    return written


def save_cutouts(garments: list[Garment], image_path: PathLike, out_dir: PathLike) -> list[Path]:
    """Write each cutout as <image_stem>__<index>_<category>.png."""
    stem = Path(image_path).stem
    written = []
    for i, g in enumerate(garments):
        path = Path(out_dir) / f"{stem}__{i}_{g.category}.png"
        io_utils.save_cutout(path, g.cutout)
        written.append(path)
    return written


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        sys.exit("usage: python -m wardrobe.level2.pipeline <image> [out_dir]")
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    found = run(sys.argv[1])
    if not found:
        print("no garments found")
    for i, g in enumerate(found):
        print(f"{i}  {g.category:<6}  {', '.join(g.colors)}  "
              f"{[f'{f:.0%}' for f in g.color_fractions]}")
    if len(sys.argv) > 2:
        out = Path(sys.argv[2])
        for p in save_masks(found, sys.argv[1], out / "masks") + \
                 save_cutouts(found, sys.argv[1], out / "cutouts"):
            print("wrote", p)
