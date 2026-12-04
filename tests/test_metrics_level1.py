"""Tests for wardrobe.evaluation.metrics_level1 (owner: Chloe; added by Arun). Uses only tests/fixtures."""
from pathlib import Path

import pytest

from wardrobe.common.config import load_config
from wardrobe.evaluation import metrics_level1 as m1

FIX = Path(__file__).parent / "fixtures"


def run(**kw):
    return m1.compute_metrics(FIX / "l1_predictions.csv", FIX / "review_example.csv",
                              FIX / "garment_log_example.csv", **kw)


def test_fixture_metrics():
    metrics, per_photo = run()
    assert metrics["n_found"] == 3                       # arun_g02_dim_01 has found=0
    assert metrics["color_top1_acc"] == pytest.approx(1 / 3)
    assert metrics["color_top3_hit"] == 1.0
    assert metrics["color2_recall"] == 1.0               # chloe g03: white/black, predicted black, white
    assert metrics["n_review_pairs"] == 3
    assert len(per_photo) == 4


def test_pass_iou_comes_from_config(tmp_path, monkeypatch):
    """IoU 0.6 must FAIL with the report's threshold (config 0.7), not pass at a hardcoded 0.5."""
    assert load_config()["evaluation"]["pass_iou"] == 0.7
    seen = {}
    real = m1._mask_metrics
    def spy(*args):
        seen["pass_iou"] = args[5]
        return real(*args)
    monkeypatch.setattr(m1, "_mask_metrics", spy)
    run()
    assert seen["pass_iou"] == 0.7
    run(pass_iou=0.5)
    assert seen["pass_iou"] == 0.5
