"""Tests for wardrobe.common.color (owner: Arun). Uses only tests/fixtures, no other module needed."""
from pathlib import Path

import cv2
import numpy as np
import pytest

from wardrobe.common.color import REFERENCE_RGB, bgr_to_lab, dominant_colors, name_color
from wardrobe.common.types import COLOR_NAMES

FIX = Path(__file__).parent / "fixtures"


def load(name):
    img = cv2.imread(str(FIX / name))
    assert img is not None, f"missing fixture {name}"
    return img


def load_mask(name):
    return cv2.imread(str(FIX / name), cv2.IMREAD_GRAYSCALE) > 0


def cutout_mask(cutout):
    """Cutouts are the garment on a pure white background."""
    return ~np.all(cutout == 255, axis=2)


# ---- basics ----

def test_lab_is_real_cielab_not_opencv_scaled():
    lab = bgr_to_lab(np.array([[255, 255, 255], [0, 0, 0]], dtype=np.uint8))
    assert lab[0, 0] == pytest.approx(100, abs=0.5) and lab[1, 0] == pytest.approx(0, abs=0.5)


def test_every_reference_names_itself():
    for name, anchors in REFERENCE_RGB.items():
        for r, g, b in anchors:
            assert name_color(bgr_to_lab(np.array([b, g, r], dtype=np.uint8))) == name, (name, (r, g, b))
    assert set(REFERENCE_RGB) == set(COLOR_NAMES)


def test_empty_mask_returns_nothing():
    img = load("person.png")
    assert dominant_colors(img, np.zeros(img.shape[:2], bool)) == ([], [], [])


# ---- fixture images ----

def test_person_top_is_red():
    colors, fractions, labs = dominant_colors(load("person.png"), load_mask("mask_top.png"))
    assert colors == ["red"]
    assert fractions[0] > 0.9 and len(labs) == 1 and len(labs[0]) == 3


def test_person_bottom_is_navy():
    colors, _, _ = dominant_colors(load("person.png"), load_mask("mask_bottom.png"))
    assert colors == ["navy"]


def test_striped_cutout_is_white_and_black():
    c = load("cutouts/g03_v1.png")
    colors, fractions, _ = dominant_colors(c, cutout_mask(c))
    assert set(colors) == {"white", "black"}
    assert sum(fractions) == pytest.approx(1.0, abs=0.01)


@pytest.mark.parametrize("garment,expected", [
    ("g01", "red"), ("g02", "navy"), ("g04", "blue"), ("g05", "black"), ("g06", "green"),
])
@pytest.mark.parametrize("variant", [1, 2, 3])        # v2 darker, v3 brighter
def test_solid_cutouts_survive_brightness_changes(garment, expected, variant):
    c = load(f"cutouts/{garment}_v{variant}.png")
    colors, _, _ = dominant_colors(c, cutout_mask(c))
    assert colors[0] == expected


def test_at_most_top_k_colors_sorted_by_fraction():
    colors, fractions, labs = dominant_colors(load("person.png"), load_mask("mask_dress.png"), top_k=3)
    assert 1 <= len(colors) <= 3 and len(colors) == len(fractions) == len(labs)
    assert fractions == sorted(fractions, reverse=True)
    assert colors[:2] == ["red", "navy"]


@pytest.mark.skip(reason="enable once Avery's white_balance.py is merged")
def test_tinted_person_after_white_balance_gives_same_answers():
    from wardrobe.common.white_balance import gray_world   # adjust to Avery's function name
    img = gray_world(load("person_tinted.png"))
    assert dominant_colors(img, load_mask("mask_top.png"))[0] == ["red"]
    assert dominant_colors(img, load_mask("mask_bottom.png"))[0] == ["navy"]
