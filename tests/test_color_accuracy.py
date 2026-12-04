"""Tests for wardrobe.evaluation.color_accuracy (owner: Arun). Pure CSV logic, no images."""
import math

import pytest

from wardrobe.evaluation.color_accuracy import main, per_color, score_colors

LABELS = [
    {"image": "a.jpg", "category": "top", "color": "red", "color_2": ""},
    {"image": "b.jpg", "category": "top", "color": "navy", "color_2": "white"},
    {"image": "c.jpg", "category": "top", "color": "beige", "color_2": ""},
    {"image": "d.jpg", "category": "top", "color": "green", "color_2": ""},     # pipeline missed it
    {"image": "e.jpg", "category": "top", "color": "gray", "color_2": ""},      # not run
    {"image": "a.jpg", "category": "bottom", "color": "blue", "color_2": ""},   # other category
]
PREDS = [
    {"photo": "a.jpg", "found": "1", "color_1": "red", "color_2": "", "color_3": ""},
    {"photo": "b.jpg", "found": "1", "color_1": "black", "color_2": "navy", "color_3": "white"},
    {"photo": "c.jpg", "found": "1", "color_1": "white", "color_2": "gray", "color_3": ""},
    {"photo": "d.jpg", "found": "0", "color_1": "", "color_2": "", "color_3": ""},
]


def test_summary_counts_and_rates():
    s, rows = score_colors(PREDS, LABELS, "top")
    assert (s["n_labeled"], s["n_scored"], s["n_missed"], s["n_not_run"]) == (5, 3, 1, 1)
    assert s["top1_acc"] == pytest.approx(1 / 3)        # only a.jpg
    assert s["top3_hit"] == pytest.approx(2 / 3)        # a.jpg, b.jpg
    assert (s["n_two_color"], s["color2_recall"]) == (1, 1.0)
    assert [r["image"] for r in rows] == ["a.jpg", "b.jpg", "c.jpg"]


def test_per_color_lists_confusions():
    _, rows = score_colors(PREDS, LABELS, "top")
    t = {r["color"]: r for r in per_color(rows)}
    assert t["navy"]["called"] == "black x1" and t["red"]["called"] == ""
    assert list(t) == ["red", "navy", "beige"]          # COLOR_NAMES order


def test_other_category_and_unknown_color():
    s, _ = score_colors(PREDS, LABELS, "dress")
    assert s["n_scored"] == 0 and math.isnan(s["top1_acc"])
    bad = [{"photo": "a.jpg", "found": "1", "color_1": "teal", "color_2": "", "color_3": ""}]
    with pytest.raises(ValueError):
        score_colors(bad, LABELS, "top")


def test_cli_saves(tmp_path):
    import csv
    for name, rows in (("p.csv", PREDS), ("l.csv", LABELS)):
        with open(tmp_path / name, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    s = main([str(tmp_path / "p.csv"), "--labels", str(tmp_path / "l.csv"), "--save"])
    assert s["n_scored"] == 3
    assert (tmp_path / "color_scores.csv").exists() and (tmp_path / "color_by_color.csv").exists()
