"""Convert hand-drawn polygons (COCO JSON exported from makesense.ai) into mask PNGs in data/labels/."""
# Owner: Chloe
# In:   data/labels/raw/<person>.json
# Out:  data/labels/<photo_stem>__<category>.png
# Mock: tests/fixtures/real/ (once the real photo is labeled)
#
# makesense.ai label names must be exactly "top", "bottom", "dress".
# Several polygons with the same category on one photo (e.g. a top split by
# an arm) are merged into one mask.

from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Optional, Union

import cv2
import numpy as np

from wardrobe.common import io_utils
from wardrobe.common.types import CATEGORIES, LABEL_MASK_PATTERN

PathLike = Union[str, Path]

_LABEL_RE = re.compile(LABEL_MASK_PATTERN)


# ---------------------------------------- TODO 1: parse polygons per category

def load_coco(json_path: PathLike) -> dict:
    with open(json_path, encoding="utf-8") as f:
        return json.load(f)


def polygons_per_category(coco: dict) -> dict[tuple[str, str], dict]:
    """Group polygons by (photo file name, category).

    Returns {(file_name, category): {"height", "width", "polygons": [(N, 2) arrays]}}.
    Raises ValueError listing every unknown category / bad annotation.
    """
    images = {img["id"]: img for img in coco["images"]}
    cat_names = {c["id"]: c["name"].strip().lower() for c in coco["categories"]}

    bad = sorted(set(cat_names.values()) - set(CATEGORIES))
    if bad:
        raise ValueError(f"Unknown label names {bad}; use only {CATEGORIES} in makesense.ai")

    groups: dict = defaultdict(lambda: {"polygons": []})
    errors = []
    for ann in coco["annotations"]:
        img = images.get(ann["image_id"])
        if img is None:
            errors.append(f"annotation {ann.get('id')}: unknown image_id {ann['image_id']}")
            continue
        seg = ann.get("segmentation")
        if not isinstance(seg, list) or not seg:   # RLE or bbox-only annotations
            errors.append(f"{img['file_name']}: annotation {ann.get('id')} has no polygon")
            continue
        key = (Path(img["file_name"]).name, cat_names[ann["category_id"]])
        group = groups[key]
        group["height"], group["width"] = int(img["height"]), int(img["width"])
        for flat in seg:                           # one annotation can have several parts
            if len(flat) < 6:                      # fewer than 3 points
                errors.append(f"{key[0]}: polygon with < 3 points skipped")
                continue
            group["polygons"].append(np.asarray(flat, dtype=float).reshape(-1, 2))
    if errors:
        raise ValueError("Label problems:\n  " + "\n  ".join(errors))
    return dict(groups)


# ------------------------------- TODO 2: rasterize to 0/255 PNG, name with pattern

def rasterize(polygons: list[np.ndarray], height: int, width: int) -> np.ndarray:
    """Fill polygons (x, y in pixels) into one bool mask (H, W)."""
    canvas = np.zeros((height, width), dtype=np.uint8)
    pts = [np.round(p).astype(np.int32) for p in polygons]
    cv2.fillPoly(canvas, pts, 255)
    return canvas > 0


def mask_name(photo: str, category: str) -> str:
    """'chloe_g07_indoor_01.jpg', 'dress' -> 'chloe_g07_indoor_01__dress.png'."""
    name = f"{Path(photo).stem}__{category}.png"
    if not _LABEL_RE.match(name):
        raise ValueError(f"Mask name '{name}' doesn't match LABEL_MASK_PATTERN")
    return name


def convert_file(
    json_path: PathLike,
    out_dir: PathLike = "data/labels",
    photos_dir: Optional[PathLike] = None,
) -> list[Path]:
    """Convert one makesense.ai COCO export into mask PNGs. Returns written paths.

    If photos_dir is given, each mask's size is checked against the real photo
    (catches rotated phone photos where the label tool and OpenCV disagree).
    """
    written = []
    for (photo, category), g in sorted(polygons_per_category(load_coco(json_path)).items()):
        mask = rasterize(g["polygons"], g["height"], g["width"])
        if photos_dir is not None:
            h, w = io_utils.load_image(Path(photos_dir) / photo).shape[:2]
            if (h, w) != mask.shape:
                raise ValueError(
                    f"{photo}: label size {mask.shape} != photo size {(h, w)} "
                    "(EXIF rotation mismatch?)"
                )
        path = Path(out_dir) / mask_name(photo, category)
        io_utils.save_mask(path, mask)
        written.append(path)
    return written


def convert_all(
    raw_dir: PathLike = "data/labels/raw",
    out_dir: PathLike = "data/labels",
    photos_dir: Optional[PathLike] = None,
) -> list[Path]:
    """Convert every <person>.json in raw_dir."""
    written = []
    for json_path in sorted(Path(raw_dir).glob("*.json")):
        written += convert_file(json_path, out_dir, photos_dir)
    return written


if __name__ == "__main__":
    for p in convert_all():
        print("wrote", p)
