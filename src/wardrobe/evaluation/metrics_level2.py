"""Level 2 metrics: per-garment IoU / pass rate, category accuracy, color accuracy, and Level 1 vs Level 2."""
# Owner: Arun
# Level: 2
# In:   a run folder from scripts/run_level2.py (masks/<stem>__<i>_<category>.png + l2_predictions.csv)
#       + data/labels (<stem>__<category>.png) + data/dataset_index.csv + data/color_labels.csv
#       + optionally outputs/level1/per_garment_scores.csv (for the Level 1 vs Level 2 table)
# Out:  printed tables; with --save: l2_garment_scores.csv, l2_summary.csv, l2_category_confusion.csv,
#       l2_color_scores.csv, l2_vs_l1.csv in the run folder
# Mock: synthetic run folders in tests/test_metrics_level2.py
#
# Usage:  python -m wardrobe.evaluation.metrics_level2 outputs/level2 --save
#         python -m wardrobe.evaluation.metrics_level2 outputs/level2 --only-predicted   # after a --limit run
#
# Definitions (put these in the report):
#   scored garments  every labeled garment (data/labels) of the images in the Level 2 test set. An image with
#                    no prediction counts as missed (IoU 0), like Level 1. --only-predicted scores only images
#                    with at least one predicted garment (for partial runs).
#   matching         predicted masks are matched one-to-one to labeled garments by IoU (Hungarian assignment),
#                    ignoring the predicted category, so one mask covering top + pants is credited only once.
#   segmentation     IoU / precision / recall of the matched mask (0 if none); pass = IoU >= pass_iou.
#   category acc.    over garments that were found (matched IoU >= FOUND_IOU): predicted category == label.
#                    So a well-segmented pair of pants called "dress" is a category error, not a mask error.
#   extra garments   predicted masks matched to no label. Not errors: the dataset labels only some garments.
#   color            same scoring as Level 1 (evaluation.color_accuracy) on the matched garment's colors.
#   L1 vs L2         tops on images in both test sets: mean IoU and pass rate of each level on the same images.

from __future__ import annotations

import argparse
import csv
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Optional

import numpy as np
from scipy.optimize import linear_sum_assignment

from wardrobe.common.types import CATEGORIES, LABEL_MASK_PATTERN
from wardrobe.evaluation.color_accuracy import per_color, score_colors
from wardrobe.evaluation.mask_metrics import DEFAULT_PASS_IOU, load_mask, score_mask

FOUND_IOU = 0.5                  # a labeled garment counts as "found" (for category scoring) above this IoU
PRED_MASK_PATTERN = r"^(?P<stem>.+)__(?P<index>\d+)_(?P<category>top|bottom|dress)\.png$"
GARMENT_COLUMNS = ("image", "category", "pred_index", "pred_category", "iou", "precision", "recall", "passed",
                   "found", "category_ok")


def _read(path) -> list[dict]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def _write(path: Path, rows: list[dict], cols) -> None:
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(cols))
        w.writeheader()
        w.writerows(rows)


def _mean(xs) -> float:
    return round(float(np.mean(xs)), 4) if len(xs) else float("nan")


def predicted_masks(mask_dir: Path) -> dict[str, list[dict]]:
    """{stem: [{"index", "category", "path"}]} from run_level2's masks/ folder."""
    out = defaultdict(list)
    for p in sorted(Path(mask_dir).glob("*.png")):
        m = re.match(PRED_MASK_PATTERN, p.name)
        if m:
            out[m["stem"]].append({"index": int(m["index"]), "category": m["category"], "path": p})
    return out


def label_masks(labels_dir: Path, stems: Optional[set[str]] = None) -> dict[str, list[dict]]:
    """{stem: [{"category", "path"}]} for the hand-labeled masks."""
    out = defaultdict(list)
    for p in sorted(Path(labels_dir).glob("*.png")):
        m = re.match(LABEL_MASK_PATTERN, p.name)
        if m and (stems is None or m["stem"] in stems):
            out[m["stem"]].append({"category": m["category"], "path": p})
    return out


def match_image(labels: list[dict], preds: list[dict], pass_iou: float) -> tuple[list[dict], int]:
    """One image: one-to-one match of predicted masks to labeled garments (max total IoU).
    Returns (one row per labeled garment, number of unmatched predictions)."""
    lab_masks = [load_mask(l["path"]) for l in labels]
    pred_masks = [load_mask(p["path"]) for p in preds]
    scores = [[score_mask(pm, lm, pass_iou) for pm in pred_masks] for lm in lab_masks]
    assigned = {}
    if pred_masks:
        ious = np.array([[s["iou"] for s in row] for row in scores])
        for li, pi in zip(*linear_sum_assignment(-ious)):
            if ious[li, pi] > 0:
                assigned[li] = pi
    rows = []
    for li, lab in enumerate(labels):
        pi = assigned.get(li)
        s = scores[li][pi] if pi is not None else {"iou": 0.0, "precision": 0.0, "recall": 0.0, "passed": False}
        found = s["iou"] >= FOUND_IOU
        pred_cat = preds[pi]["category"] if pi is not None else ""
        rows.append({"category": lab["category"], "pred_index": preds[pi]["index"] if pi is not None else "",
                     "pred_category": pred_cat, **s, "found": found,
                     "category_ok": (pred_cat == lab["category"]) if found else ""})
    return rows, len(preds) - len(assigned)


def score_run(run: Path, labels_dir: Path, stems: set[str], pass_iou: float = DEFAULT_PASS_IOU,
              only_predicted: bool = False) -> tuple[list[dict], int]:
    """(per labeled garment rows, total extra predictions) over the given image stems."""
    preds = predicted_masks(run / "masks")
    if only_predicted:
        stems = stems & set(preds)
    rows, extra = [], 0
    for stem, labels in sorted(label_masks(labels_dir, stems).items()):
        r, e = match_image(labels, preds.get(stem, []), pass_iou)
        rows += [{"image": f"{stem}.jpg", **x} for x in r]
        extra += e
    return rows, extra


def summarize(rows: list[dict]) -> list[dict]:
    """One row per category + "all": n, mean IoU / precision / recall, pass rate, found rate, category accuracy."""
    out = []
    for cat in (*CATEGORIES, "all"):
        rs = [r for r in rows if cat == "all" or r["category"] == cat]
        if not rs:
            continue
        found = [r for r in rs if r["found"]]
        out.append({"category": cat, "n": len(rs), "mean_iou": _mean([r["iou"] for r in rs]),
                    "precision": _mean([r["precision"] for r in rs]), "recall": _mean([r["recall"] for r in rs]),
                    "pass_rate": _mean([r["passed"] for r in rs]), "found_rate": _mean([r["found"] for r in rs]),
                    "category_acc": _mean([r["category_ok"] for r in found])})
    return out


def category_confusion(rows: list[dict]) -> list[dict]:
    """Labeled category (rows) x predicted category (columns) over found garments."""
    c = Counter((r["category"], r["pred_category"]) for r in rows if r["found"])
    return [{"labeled": a, **{b: c[(a, b)] for b in CATEGORIES}} for a in CATEGORIES]


def color_scores(rows: list[dict], pred_rows: list[dict], color_labels: list[dict]) -> tuple[dict, list[dict]]:
    """Color accuracy of the matched garment for every color-labeled garment that was found."""
    by_key = {(r["photo"], r["garment_index"]): r for r in pred_rows}
    summary_rows, all_rows = [], []
    for cat in CATEGORIES:
        preds = []
        for r in rows:
            if r["category"] != cat or not r["found"]:
                continue
            p = by_key.get((r["image"], str(r["pred_index"])), {})
            preds.append({"photo": r["image"], "found": "1",
                          **{f"color_{i}": p.get(f"color_{i}", "") for i in (1, 2, 3)}})
        _, scored = score_colors(preds, color_labels, cat)
        all_rows += scored
    n = len(all_rows)
    two = [r for r in all_rows if r["color_2"]]
    summary = {"n_scored": n,
               "top1_acc": _mean([r["top1"] for r in all_rows]), "top3_hit": _mean([r["top3"] for r in all_rows]),
               "n_two_color": len(two), "color2_recall": _mean([r["color2_hit"] for r in two])}
    return summary, all_rows


def level1_vs_level2(rows: list[dict], l1_scores: list[dict], l1_stems: set[str]) -> list[dict]:
    """Tops on images in both levels' test sets (and scored by both runs)."""
    l1 = {r["photo"]: r for r in l1_scores if r["category"] == "top"}
    l2 = {Path(r["image"]).stem: r for r in rows if r["category"] == "top"}
    common = sorted(set(l1) & set(l2) & l1_stems)
    if not common:
        return []
    out = []
    for name, src in (("Level 1", {s: l1[s] for s in common}), ("Level 2", {s: l2[s] for s in common})):
        vals = list(src.values())
        out.append({"level": name, "n": len(common), "mean_iou": _mean([float(v["iou"]) for v in vals]),
                    "precision": _mean([float(v["precision"]) for v in vals]),
                    "recall": _mean([float(v["recall"]) for v in vals]),
                    "pass_rate": _mean([str(v["passed"]) in ("True", "1") for v in vals])})
    better = sum(float(l2[s]["iou"]) > float(l1[s]["iou"]) + 0.05 for s in common)
    worse = sum(float(l2[s]["iou"]) < float(l1[s]["iou"]) - 0.05 for s in common)
    out[1]["l2_better_by_0.05"], out[1]["l2_worse_by_0.05"] = better, worse
    return out


def main(argv=None) -> dict:
    root = Path(__file__).resolve().parents[3]
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", help="run_level2 output folder (masks/ + l2_predictions.csv)")
    p.add_argument("--labels", default=str(root / "data/labels"))
    p.add_argument("--index", default=str(root / "data/dataset_index.csv"))
    p.add_argument("--color-labels", default=str(root / "data/color_labels.csv"))
    p.add_argument("--level1", default=str(root / "outputs/level1/per_garment_scores.csv"),
                   help="Level 1 per_garment_scores.csv for the L1 vs L2 table (skipped if missing)")
    p.add_argument("--pass-iou", type=float, default=DEFAULT_PASS_IOU)
    p.add_argument("--only-predicted", action="store_true", help="score only images with >= 1 prediction")
    p.add_argument("--save", action="store_true", help="write the tables as CSVs into the run folder")
    args = p.parse_args(argv)

    run = Path(args.run)
    index = _read(args.index)
    l2_stems = {Path(r["image"]).stem for r in index if r["level2"] == "1"}
    l1_stems = {Path(r["image"]).stem for r in index if r["level1"] == "1"}
    rows, extra = score_run(run, Path(args.labels), l2_stems, args.pass_iou, args.only_predicted)
    if not rows:
        raise SystemExit(f"no labeled garments to score in {run} (did run_level2 write masks/?)")
    summary = summarize(rows)
    confusion = category_confusion(rows)

    print(f"Level 2: {len({r['image'] for r in rows})} images, {len(rows)} labeled garments, "
          f"{extra} extra predicted garments (not labeled, not counted)")
    print(f"\n  {'category':<8} {'n':>4} {'IoU':>6} {'prec':>6} {'recall':>6} {'pass':>6} {'found':>6} {'cat acc':>8}")
    for s in summary:
        print(f"  {s['category']:<8} {s['n']:>4} {s['mean_iou']:>6.3f} {s['precision']:>6.3f} {s['recall']:>6.3f} "
              f"{s['pass_rate']:>6.1%} {s['found_rate']:>6.1%} {s['category_acc']:>8.1%}")
    print("\n  category confusion (found garments; rows = labeled, columns = predicted)")
    print("  " + " " * 8 + "".join(f"{c:>8}" for c in CATEGORIES))
    for c in confusion:
        print(f"  {c['labeled']:<8}" + "".join(f"{c[k]:>8}" for k in CATEGORIES))

    pred_path = run / "l2_predictions.csv"
    color_summary, color_rows = ({}, [])
    if pred_path.exists() and Path(args.color_labels).exists():
        color_summary, color_rows = color_scores(rows, _read(pred_path), _read(args.color_labels))
        print(f"\n  color ({color_summary['n_scored']} labeled garments found): top-1 {color_summary['top1_acc']:.3f}"
              f"   top-3 {color_summary['top3_hit']:.3f}   color_2 recall {color_summary['color2_recall']:.3f}"
              f" (n={color_summary['n_two_color']})")
        for t in per_color(color_rows):
            if t["called"]:
                print(f"    {t['color']:<7} {t['top1']}/{t['n']} right, wrong ones called: {t['called']}")

    vs = level1_vs_level2(rows, _read(args.level1), l1_stems) if Path(args.level1).exists() else []
    if vs:
        print(f"\n  Level 1 vs Level 2 on the same {vs[0]['n']} tops:")
        for v in vs:
            print(f"    {v['level']}: IoU {v['mean_iou']:.3f}  precision {v['precision']:.3f}  "
                  f"recall {v['recall']:.3f}  pass {v['pass_rate']:.1%}")
        print(f"    Level 2 better on {vs[1]['l2_better_by_0.05']}, worse on {vs[1]['l2_worse_by_0.05']} "
              f"(IoU difference > 0.05)")

    if args.save:
        _write(run / "l2_garment_scores.csv", rows, GARMENT_COLUMNS)
        _write(run / "l2_summary.csv", summary, ("category", "n", "mean_iou", "precision", "recall", "pass_rate",
                                                 "found_rate", "category_acc"))
        _write(run / "l2_category_confusion.csv", confusion, ("labeled", *CATEGORIES))
        if color_rows:
            _write(run / "l2_color_scores.csv", color_rows, list(color_rows[0]))
        if vs:
            _write(run / "l2_vs_l1.csv", vs, list(vs[1]))
        print(f"\nsaved tables to {run}/")
    return {"summary": summary, "extra": extra, "color": color_summary, "l1_vs_l2": vs}


if __name__ == "__main__":
    main()
