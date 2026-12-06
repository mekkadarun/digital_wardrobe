"""Tests for wardrobe.common.visualization (owner: Arun). Uses only tests/fixtures."""
import json
from pathlib import Path

import numpy as np
import pytest

from wardrobe.common import visualization as vis
from wardrobe.common.io_utils import load_image, load_mask
from wardrobe.common.types import BBox, PointPrompts

FIX = Path(__file__).parent / "fixtures"
IMG = load_image(FIX / "person.png")
MASK = load_mask(FIX / "mask_top.png")
FACE = BBox(**{k: v for k, v in json.loads((FIX / "face_box.json").read_text()).items() if k in "xywh"})


def test_overlay_tints_only_the_mask_and_keeps_input():
    before = IMG.copy()
    out = vis.overlay_mask(IMG, MASK, outline=False)
    assert (IMG == before).all()                                   # input untouched
    assert (out[~MASK] == IMG[~MASK]).all() and (out[MASK] != IMG[MASK]).any()
    with pytest.raises(ValueError):
        vis.overlay_mask(IMG, MASK[:10])


def test_box_pose_prompts_draw_something():
    assert (vis.draw_box(IMG, FACE, label="face") != IMG).any()
    assert (vis.draw_box(IMG, None) == IMG).all()
    kp = np.array(json.loads((FIX / "keypoints.json").read_text())["keypoints"], float)
    assert (vis.draw_pose(IMG, kp) != IMG).any()
    p = json.loads((FIX / "prompts_upper.json").read_text())
    pr = PointPrompts(np.array(p["points"]), np.array(p["labels"]), p["region"])
    assert (vis.draw_prompts(IMG, pr) != IMG).any()


def test_swatches_split_by_fraction():
    s = vis.color_swatches(["red", "white"], [0.75, 0.25], width=200, height=20)
    assert s.shape == (20, 200, 3)
    assert tuple(s[3, 100]) == vis.SWATCH_BGR["red"] and tuple(s[3, 190]) == vis.SWATCH_BGR["white"]


def test_panel_and_grid_shapes():
    p = vis.panel([IMG, MASK, IMG[:100]], ["a", "b", "c"], height=120)
    assert p.shape[0] == 120 and p.ndim == 3
    g = vis.grid([p, p, p], cols=2)
    assert g.shape[1] == 2 * p.shape[1] + 10 and g.shape[0] == 2 * 120 + 10


def test_garment_view_with_and_without_garment():
    row = vis.garment_view(IMG, MASK, truth=MASK, face=FACE, colors=["red"], title="ok", height=200)
    empty = vis.garment_view(IMG, None, title="miss", height=200)
    assert row.shape[0] == empty.shape[0] == 234 and row.ndim == empty.ndim == 3
