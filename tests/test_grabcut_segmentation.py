"""Tests for grabcut_segmentation.py (owner: Avery). Uses only tests/fixtures.
"""

import json
from pathlib import Path

import cv2
import numpy as np

from wardrobe.common.types import BBox
from wardrobe.level1.grabcut_segmentation import _init_mask, grabcut_segment

FIX = Path(__file__).parent / "fixtures"


def _box(name):
    d = json.loads((FIX / name).read_text())
    return BBox(d["x"], d["y"], d["w"], d["h"])


def _iou(a, b):
    union = (a | b).sum()
    return (a & b).sum() / union if union else 0.0


def _load():
    img = cv2.imread(str(FIX / "person.png"))
    truth = cv2.imread(str(FIX / "mask_top.png"), cv2.IMREAD_GRAYSCALE) > 0
    return img, truth, _box("torso_box.json"), _box("face_box.json")


def test_shape_and_dtype():
    img, _, torso, face = _load()
    out = grabcut_segment(img, torso, face, iters=3)
    assert out.dtype == bool and out.shape == img.shape[:2]


def test_matches_reference_mask():
    img, truth, torso, face = _load()
    out = grabcut_segment(img, torso, face)
    assert _iou(out, truth) >= 0.6      # raw GrabCut is rougher than mask_top.png; tighten later


def test_face_is_background():
    img, _, torso, face = _load()
    out = grabcut_segment(img, torso, face, iters=3)
    assert not out[face.y:face.y + face.h, face.x:face.x + face.w].any()


def test_no_face_does_not_crash():
    img, _, torso, _ = _load()
    out = grabcut_segment(img, torso, None, iters=3)
    assert out.shape == img.shape[:2]


def test_torso_box_off_image_is_clipped():
    img, _, _, face = _load()
    h, w = img.shape[:2]
    out = grabcut_segment(img, BBox(w - 50, h - 50, 300, 300), face, iters=2)
    assert out.shape == (h, w)


def test_empty_torso_gives_empty_mask():
    img, _, _, face = _load()
    out = grabcut_segment(img, BBox(10_000, 10_000, 50, 50), face, iters=2)
    assert out.dtype == bool and not out.any()


def test_init_mask_labels():
    torso, face = BBox(10, 10, 60, 60), BBox(20, 5, 20, 20)
    m = _init_mask((100, 100), torso, face)
    assert m[0, 0] == cv2.GC_BGD                 # outside the torso
    assert m[60, 60] == cv2.GC_PR_FGD            # inside the torso, outside the face
    assert m[15, 25] == cv2.GC_BGD               # face overlaps torso: face wins
