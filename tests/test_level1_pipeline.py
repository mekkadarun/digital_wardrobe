"""Tests for wardrobe.level1.pipeline (owner: Arun). Uses tests/fixtures with the fixture face box
(Haar can't see the drawn face), so every other step runs for real."""
import copy
import json
from pathlib import Path

import numpy as np

from wardrobe.common.config import load_config
from wardrobe.common.io_utils import load_image, load_mask
from wardrobe.common.types import BBox
from wardrobe.level1.pipeline import make_cutout, run_level1

FIX = Path(__file__).parent / "fixtures"
FACE = BBox(**{k: v for k, v in json.loads((FIX / "face_box.json").read_text()).items() if k in "xywh"})


def iou(a, b):
    return (a & b).sum() / (a | b).sum()


def test_red_shirt_end_to_end():
    r = run_level1(FIX / "person.png", face_detector=lambda img: FACE)
    g = r.garment
    assert r.face == FACE and r.torso is not None and g is not None
    assert g.category == "top" and g.colors[0] == "red" and g.source == "person.png"
    assert iou(g.mask, load_mask(FIX / "mask_top.png")) > 0.85
    assert g.cutout.shape[2] == 3 and g.cutout.shape[0] < 640


def test_tinted_photo_still_red_with_white_balance():
    cfg = copy.deepcopy(load_config())
    cfg["level1"]["white_balance"] = "gray_world"          # config default is "none" (dataset is studio-lit)
    r = run_level1(FIX / "person_tinted.png", cfg, face_detector=lambda img: FACE)
    assert r.garment is not None and r.garment.colors[0] == "red"


def test_no_face_means_no_garment():
    r = run_level1(load_image(FIX / "person.png"), face_detector=lambda img: None)
    assert r.face is None and r.torso is None and r.garment is None


def test_cutout_is_garment_on_white():
    img = np.zeros((10, 10, 3), np.uint8); img[:] = (0, 0, 255)
    m = np.zeros((10, 10), bool); m[2:5, 3:8] = True; m[2, 3] = False
    c = make_cutout(img, m)
    assert c.shape == (3, 5, 3) and (c[0, 0] == 255).all() and (c[1, 1] == (0, 0, 255)).all()
