"""Tests for wardrobe.level1.refinement (owner: Arun). Uses only tests/fixtures."""
import json
from pathlib import Path

import cv2
import numpy as np

from wardrobe.common.types import BBox
from wardrobe.level1.refinement import refine_mask, remove_skin

FIX = Path(__file__).parent / "fixtures"


def load(name):
    return cv2.imread(str(FIX / name))


def load_mask(name):
    return cv2.imread(str(FIX / name), cv2.IMREAD_GRAYSCALE) > 0


def iou(a, b):
    return (a & b).sum() / (a | b).sum()


def test_refined_mask_matches_hand_mask():
    rough, truth = load_mask("rough_mask_top.png"), load_mask("mask_top.png")
    out = refine_mask(load("person.png"), rough)
    assert out.dtype == bool and out.shape == truth.shape
    assert iou(out, truth) > 0.95 > iou(rough, truth)      # rough is ~0.87


def test_face_box_skin_reference_works_too():
    face = BBox(**json.loads((FIX / "face_box.json").read_text()))
    out = refine_mask(load("person.png"), load_mask("rough_mask_top.png"), face=face)
    assert iou(out, load_mask("mask_top.png")) > 0.95


def test_skin_is_removed():
    img = load("person.png")
    skin = np.all(img == (140, 175, 225), axis=2)            # BGR skin color of the fixture
    rough = load_mask("rough_mask_top.png")
    assert (rough & skin).sum() > 5000
    assert (remove_skin(img, rough) & skin).sum() < 300


def test_striped_shirt_keeps_both_stripe_colors():
    c = load("cutouts/g03_v1.png")
    garment = ~np.all(c == 255, axis=2)
    out = refine_mask(c, garment)
    assert iou(out, garment) > 0.95                          # white stripes are not mistaken for skin


def test_empty_mask_stays_empty():
    img = load("person.png")
    assert not refine_mask(img, np.zeros(img.shape[:2], bool)).any()
