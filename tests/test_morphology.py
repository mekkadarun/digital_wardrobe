"""Tests for morphology.py (owner: Avery). Uses only tests/fixtures, no other module needed."""

import cv2
import numpy as np
from pathlib import Path

from wardrobe.common.morphology import clean_mask, fill_holes, keep_largest_component, open_close

FIX = Path(__file__).parent / "fixtures"


def _n_blobs(mask):
    return cv2.connectedComponents(mask.astype(np.uint8))[0] - 1


def test_rough_mask_becomes_one_blob():
    rough = cv2.imread(str(FIX / "rough_mask_top.png"), cv2.IMREAD_GRAYSCALE) > 0
    out = clean_mask(rough)
    assert out.dtype == bool and out.shape == rough.shape
    assert _n_blobs(rough) > 1
    assert _n_blobs(out) == 1


def test_open_removes_specks():
    m = np.zeros((100, 100), bool)
    m[20:80, 20:80] = True
    m[5, 5] = True                               # 1-pixel speck
    assert not open_close(m, 5)[5, 5]


def test_keeps_largest_component():
    m = np.zeros((100, 100), bool)
    m[10:60, 10:60] = True                       # big
    m[80:90, 80:90] = True                       # small
    out = keep_largest_component(m)
    assert out[30, 30] and not out[85, 85]


def test_fills_small_hole_not_border_gap():
    m = np.zeros((100, 100), bool)
    m[20:80, 20:80] = True
    m[45:50, 45:50] = False                      # small enclosed hole
    out = fill_holes(m)
    assert out[47, 47]
    assert not out[0, 0]                         # outside stays background


def test_empty_mask():
    assert clean_mask(np.zeros((10, 10), bool)).sum() == 0