"""Tests for wardrobe.evaluation.failure_analysis (owner: Arun). Synthetic rows + tests/fixtures images."""
import csv
import json
import shutil
from pathlib import Path

import pytest

from wardrobe.common.types import BBox
from wardrobe.evaluation import failure_analysis as fa

FIX = Path(__file__).parent / "fixtures"


@pytest.mark.parametrize("args, expected", [
    (("face", None, 0, 0, 0), "no_face"),
    (("", False, 0.9, 0.9, 0.9), "wrong_face"),           # a wrong face beats a lucky mask
    (("mask", True, 0, 0, 0), "no_garment"),
    (("", True, 0.8, 0.9, 0.9), "pass"),
    (("", True, 0.5, 0.95, 0.5), "missing_parts"),
    (("", True, 0.5, 0.5, 0.95), "extra_background"),
    (("", True, 0.3, 0.5, 0.5), "both"),
    (("", None, 0.65, 0.8, 0.8), "borderline"),          # no reference face: judged on the mask only
])
def test_classify(args, expected):
    assert fa.classify(*args) == expected


def test_face_is_right():
    ref = BBox(100, 50, 60, 60)
    assert fa.face_is_right(BBox(110, 60, 40, 40), ref) is True
    assert fa.face_is_right(BBox(100, 400, 40, 40), ref) is False
    assert fa.face_is_right(None, ref) is None and fa.face_is_right(ref, None) is None


def test_breakdown_and_face_size_table():
    rows = [{"image": f"i{k}.jpg", "category": c, "iou": v, "face_size": s}
            for k, (c, v, s) in enumerate([("pass", 0.8, 10), ("pass", 0.9, 30), ("no_face", 0.0, 5),
                                           ("missing_parts", 0.5, 20), ("pass", 0.75, 40), ("no_face", 0, 6)])]
    t = {r["category"]: r for r in fa.breakdown(rows)}
    assert t["pass"]["n"] == 3 and t["pass"]["share"] == 0.5 and t["both"]["n"] == 0
    sizes = fa.face_size_table(rows, {r["image"]: 100 for r in rows})
    assert sum(s["n"] for s in sizes) == 6
    assert sizes[0]["no_face_rate"] == 1.0           # the two tiny faces are the misses


def test_confusion_image_shape():
    img = fa.confusion_image([{"color": "red", "pred_1": "red"}, {"color": "navy", "pred_1": "black"}])
    assert img.ndim == 3 and img.shape[0] > 100


def test_cli_on_a_tiny_run(tmp_path):
    """One fixture photo through the whole CLI: tables + example figures are written."""
    raw, labels, run = tmp_path / "raw", tmp_path / "labels", tmp_path / "run"
    for d in (raw, labels, run / "masks"):
        d.mkdir(parents=True)
    shutil.copy(FIX / "person.png", raw / "p.png")
    shutil.copy(FIX / "mask_top.png", labels / "p__top.png")
    shutil.copy(FIX / "rough_mask_top.png", run / "masks" / "p__top.png")
    face = json.loads((FIX / "face_box.json").read_text())

    def write(path, rows):
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    write(run / "l1_details.csv", [{"photo": "p.png", "failed_step": "", **{f"face_{k}": face[k] for k in "xywh"},
                                    **{f"torso_{k}": "" for k in "xywh"}, "mask_pixels": 1, "seconds": 1}])
    write(run / "per_garment_scores.csv", [{"photo": "p", "category": "top", "predicted": True, "iou": 0.6,
                                            "precision": 0.95, "recall": 0.62, "passed": False}])
    write(run / "l1_predictions.csv", [{"photo": "p.png", "found": 1, "color_1": "red", "color_2": "", "color_3": ""}])
    write(tmp_path / "index.csv", [{"image": "p.png", "split": "train", **{f"face_{k}": face[k] for k in "xywh"}}])

    rows = fa.main(["--run", str(run), "--index", str(tmp_path / "index.csv"), "--raw", str(raw),
                    "--labels", str(labels)])
    assert [r["category"] for r in rows] == ["missing_parts"]
    out = run / "failure_analysis"
    assert (out / "breakdown.csv").exists() and (out / "examples_missing_parts.jpg").exists()
