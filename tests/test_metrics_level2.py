"""Tests for wardrobe.evaluation.metrics_level2 (owner: Arun). A synthetic 3-image Level 2 run, no real data.

  a: top predicted perfectly; pants segmented perfectly but called "dress"; one extra unlabeled prediction
  b: one predicted mask covers top + pants together (credited to only one of them)
  c: in the test set, labeled, but no predictions at all (a miss)
"""
import csv
import math

import numpy as np
import pytest

from wardrobe.evaluation import metrics_level2 as m2
from wardrobe.common.io_utils import save_mask

H, W = 40, 30


def box(y0, y1, x0=5, x1=25):
    m = np.zeros((H, W), bool)
    m[y0:y1, x0:x1] = True
    return m


TOP, BOTTOM = box(5, 20), box(20, 38)


def write(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


@pytest.fixture
def run(tmp_path):
    labels, run = tmp_path / "labels", tmp_path / "run"
    for stem in ("a", "b", "c"):
        save_mask(labels / f"{stem}__top.png", TOP)
    for stem in ("a", "b"):
        save_mask(labels / f"{stem}__bottom.png", BOTTOM)
    save_mask(labels / "z__top.png", TOP)                      # not in the Level 2 test set: ignored
    save_mask(run / "masks" / "a__0_top.png", TOP)
    save_mask(run / "masks" / "a__1_dress.png", BOTTOM)
    save_mask(run / "masks" / "a__2_top.png", box(0, 4, 0, 4))  # extra garment, no label
    save_mask(run / "masks" / "b__0_top.png", TOP | BOTTOM)
    write(run / "l2_predictions.csv", [
        {"photo": "a.jpg", "garment_index": 0, "category": "top", "color_1": "red", "color_2": "", "color_3": ""},
        {"photo": "a.jpg", "garment_index": 1, "category": "dress", "color_1": "navy", "color_2": "", "color_3": ""},
        {"photo": "a.jpg", "garment_index": 2, "category": "top", "color_1": "white", "color_2": "", "color_3": ""},
        {"photo": "b.jpg", "garment_index": 0, "category": "top", "color_1": "gray", "color_2": "", "color_3": ""}])
    write(tmp_path / "index.csv", [{"image": f"{s}.jpg", "level1": l1, "level2": l2}
                                   for s, l1, l2 in (("a", 1, 1), ("b", 1, 1), ("c", 0, 1), ("z", 0, 0))])
    write(tmp_path / "colors.csv", [{"image": "a.jpg", "category": "top", "color": "red", "color_2": ""},
                                    {"image": "a.jpg", "category": "bottom", "color": "blue", "color_2": ""}])
    write(tmp_path / "l1.csv", [{"photo": "a", "category": "top", "predicted": True, "iou": 0.5, "precision": 0.9,
                                 "recall": 0.5, "passed": False},
                                {"photo": "b", "category": "top", "predicted": True, "iou": 0.9, "precision": 0.9,
                                 "recall": 0.9, "passed": True}])
    return tmp_path


def args(tmp, *extra):
    return [str(tmp / "run"), "--labels", str(tmp / "labels"), "--index", str(tmp / "index.csv"),
            "--color-labels", str(tmp / "colors.csv"), "--level1", str(tmp / "l1.csv"), *extra]


def test_matching_is_one_to_one_and_ignores_predicted_category(run):
    rows, extra = m2.score_run(run / "run", run / "labels", {"a", "b", "c"})
    r = {(x["image"], x["category"]): x for x in rows}
    assert len(rows) == 5 and extra == 1                          # a__2 is the extra prediction
    assert r[("a.jpg", "top")]["iou"] == 1.0 and r[("a.jpg", "top")]["category_ok"] is True
    assert r[("a.jpg", "bottom")]["iou"] == 1.0 and r[("a.jpg", "bottom")]["category_ok"] is False
    merged = sorted(r[("b.jpg", c)]["iou"] for c in ("top", "bottom"))
    assert merged[0] == 0.0 and 0 < merged[1] < 1                 # the merged mask counts once
    assert r[("c.jpg", "top")]["iou"] == 0.0 and r[("c.jpg", "top")]["found"] is False


def test_only_predicted_drops_unrun_images(run):
    rows, _ = m2.score_run(run / "run", run / "labels", {"a", "b", "c"}, only_predicted=True)
    assert {x["image"] for x in rows} == {"a.jpg", "b.jpg"}


def test_summary_and_confusion(run):
    rows, _ = m2.score_run(run / "run", run / "labels", {"a", "b", "c"})
    s = {x["category"]: x for x in m2.summarize(rows)}
    assert s["all"]["n"] == 5 and s["top"]["n"] == 3 and "dress" not in s
    assert s["bottom"]["category_acc"] == 0.0                     # the found pants were called "dress"
    conf = {c["labeled"]: c for c in m2.category_confusion(rows)}
    assert conf["bottom"]["dress"] == 1 and conf["top"]["top"] >= 1


def test_cli_colors_and_level1_comparison(run):
    out = m2.main(args(run, "--save"))
    assert out["extra"] == 1
    assert out["color"]["n_scored"] == 2                          # a top (red: right) + a bottom (navy: wrong)
    assert out["color"]["top1_acc"] == 0.5
    l1, l2 = out["l1_vs_l2"]
    assert l1["n"] == l2["n"] == 2 and l1["mean_iou"] == pytest.approx(0.7)
    for name in ("l2_garment_scores.csv", "l2_summary.csv", "l2_category_confusion.csv", "l2_vs_l1.csv"):
        assert (run / "run" / name).exists()


def test_no_predictions_folder_is_an_error(tmp_path, run):
    (run / "empty").mkdir()
    with pytest.raises(SystemExit):
        m2.main([str(run / "empty"), "--labels", str(run / "labels"), "--index", str(run / "index.csv"),
                 "--only-predicted"])
    assert math.isnan(m2._mean([]))
