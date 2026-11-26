"""Tests for wardrobe.evaluation.mask_metrics (owner: Arun). Uses only tests/fixtures."""
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from wardrobe.evaluation.mask_metrics import (iou, load_mask, precision_recall, score_folder, score_mask,
                                              summarize)

FIX = Path(__file__).parent / "fixtures"


@pytest.fixture
def top():
    return load_mask(FIX / "mask_top.png")


@pytest.fixture
def rough():
    return load_mask(FIX / "rough_mask_top.png")


def test_identical_masks_score_one(top):
    assert score_mask(top, top) == {"iou": 1.0, "precision": 1.0, "recall": 1.0, "passed": True}


def test_rough_grabcut_mask(rough, top):
    s = score_mask(rough, top)
    assert s["iou"] == pytest.approx(0.867, abs=0.005)
    assert s["recall"] > 0.99            # rough mask covers almost all of the shirt (hole is small)...
    assert s["precision"] < 0.9          # ...but also includes arms/neck, so precision is lower
    assert s["passed"]


def test_hand_computed_example():
    a = np.zeros((4, 4), bool); a[:2, :] = True        # 8 px
    b = np.zeros((4, 4), bool); b[1:3, :] = True       # 8 px, overlap 4 px, union 12 px
    assert iou(a, b) == pytest.approx(4 / 12)
    assert precision_recall(a, b) == pytest.approx((0.5, 0.5))


def test_threshold(top):
    half = top.copy(); half[:280] = False                  # cut off the sleeves + upper chest (shirt is y=170..370)
    assert 0.2 < score_mask(half, top)["iou"] < 0.7
    assert not score_mask(half, top)["passed"]
    assert score_mask(half, top, pass_iou=0.0)["passed"]


def test_disjoint_and_empty(top):
    empty = np.zeros_like(top)
    assert iou(empty, top) == 0.0
    assert score_mask(empty, top)["passed"] is False
    assert iou(empty, empty) == 1.0
    assert iou(top, ~top) == 0.0


def test_shape_mismatch_is_an_error(top):
    with pytest.raises(ValueError, match="shapes differ"):
        iou(top, top[:-1])


def test_score_folder_and_summary(tmp_path):
    labels, preds = tmp_path / "labels", tmp_path / "preds"
    labels.mkdir(); preds.mkdir()
    shutil.copy(FIX / "mask_top.png", labels / "arun_g01-g02_indoor_01__top.png")
    shutil.copy(FIX / "mask_bottom.png", labels / "arun_g01-g02_indoor_01__bottom.png")
    shutil.copy(FIX / "rough_mask_top.png", preds / "arun_g01-g02_indoor_01__top.png")
    (labels / "notes.png").write_bytes(b"")              # not a label name -> ignored
    # no bottom prediction -> counted as a miss, not skipped

    rows = score_folder(preds, labels)
    by_cat = {r["category"]: r for r in rows}
    assert set(by_cat) == {"top", "bottom"}
    assert by_cat["top"]["iou"] == pytest.approx(0.867, abs=0.005) and by_cat["top"]["passed"]
    assert by_cat["bottom"]["iou"] == 0.0 and not by_cat["bottom"]["predicted"]

    s = summarize(rows)
    assert s["n"] == 2 and s["success_rate"] == 0.5
    assert s["mean_iou"] == pytest.approx(0.867 / 2, abs=0.005)


def test_summary_of_nothing():
    assert summarize([])["n"] == 0


def test_command_line(tmp_path):
    labels, preds = tmp_path / "labels", tmp_path / "preds"
    labels.mkdir(); preds.mkdir()
    shutil.copy(FIX / "mask_top.png", labels / "x_g01_indoor_01__top.png")
    shutil.copy(FIX / "mask_top.png", preds / "x_g01_indoor_01__top.png")
    out = subprocess.run([sys.executable, "-m", "wardrobe.evaluation.mask_metrics", str(preds),
                          "--labels", str(labels)], capture_output=True, text=True, check=True).stdout
    assert "PASS" in out and "mean IoU 1.0" in out
