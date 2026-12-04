"""Objective mask score: IoU against the hand-labeled mask, and pass/fail at IoU >= threshold."""
# Owner: Arun
# Level: 1, 2 (used by metrics_level1 and metrics_level2)
# In:   predicted mask + label mask (or two folders of <photo_stem>__<category>.png)
# Out:  iou, precision, recall, passed
# Mock: tests/fixtures/mask_top.png vs rough_mask_top.png (IoU < 1); mask_top vs itself (IoU = 1)
#
# Usage (one mask):   score_mask(pred, label)  -> {"iou": 0.87, "precision": 0.87, "recall": 1.0, "passed": True}
# Usage (folders):    python -m wardrobe.evaluation.mask_metrics outputs/level1/masks [--labels data/labels]
#   Predicted masks must be saved with the same names as the labels: <photo_stem>__<category>.png (0/255).
#
# precision = how much of the prediction is really garment (low -> skin/background leaked in)
# recall    = how much of the garment was found            (low -> missing sleeve/leg)

from __future__ import annotations

import argparse
import re
from pathlib import Path

import cv2
import numpy as np

from wardrobe.common.types import LABEL_MASK_PATTERN

DEFAULT_PASS_IOU = 0.7          # config.yaml evaluation.pass_iou


def load_mask(path: str | Path) -> np.ndarray:
    """0/255 PNG -> bool (H, W). Temporary until common.io_utils (Chloe) is merged."""
    m = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if m is None:
        raise FileNotFoundError(path)
    return m > 127


def _check(pred: np.ndarray, label: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    pred, label = np.asarray(pred).astype(bool), np.asarray(label).astype(bool)
    if pred.shape != label.shape:
        raise ValueError(f"mask shapes differ: pred {pred.shape} vs label {label.shape} "
                         "(was the photo resized or rotated after labeling?)")
    return pred, label


def iou(pred: np.ndarray, label: np.ndarray) -> float:
    """Intersection over union. Both empty -> 1.0 (nothing to find, nothing found)."""
    pred, label = _check(pred, label)
    union = np.logical_or(pred, label).sum()
    return 1.0 if union == 0 else float(np.logical_and(pred, label).sum() / union)


def precision_recall(pred: np.ndarray, label: np.ndarray) -> tuple[float, float]:
    """Share of predicted pixels that are garment, share of garment pixels that were predicted."""
    pred, label = _check(pred, label)
    tp = np.logical_and(pred, label).sum()
    precision = float(tp / pred.sum()) if pred.sum() else (1.0 if not label.any() else 0.0)
    recall = float(tp / label.sum()) if label.sum() else 1.0
    return precision, recall


def score_mask(pred: np.ndarray, label: np.ndarray, pass_iou: float = DEFAULT_PASS_IOU) -> dict:
    """All scores for one garment: iou, precision, recall, passed (iou >= pass_iou)."""
    value = iou(pred, label)
    precision, recall = precision_recall(pred, label)
    return {"iou": round(value, 4), "precision": round(precision, 4), "recall": round(recall, 4),
            "passed": value >= pass_iou}


def score_folder(pred_dir: str | Path, labels_dir: str | Path, pass_iou: float = DEFAULT_PASS_IOU,
                 category: str | None = None, stems: set[str] | None = None) -> list[dict]:
    """Score every label mask against the prediction with the same name.
    A label with no prediction counts as a miss (empty prediction, IoU 0), so failures aren't silently skipped.
    category / stems: only score labels of that category / of those photo stems (e.g. one level's test set)."""
    pred_dir, labels_dir = Path(pred_dir), Path(labels_dir)
    rows = []
    for label_path in sorted(labels_dir.glob("*.png")):
        m = re.match(LABEL_MASK_PATTERN, label_path.name)
        if not m or (category and m["category"] != category) or (stems is not None and m["stem"] not in stems):
            continue
        label = load_mask(label_path)
        pred_path = pred_dir / label_path.name
        pred = load_mask(pred_path) if pred_path.exists() else np.zeros_like(label)
        rows.append({"photo": m["stem"], "category": m["category"], "predicted": pred_path.exists(),
                     **score_mask(pred, label, pass_iou)})
    return rows


def summarize(rows: list[dict]) -> dict:
    """Mean IoU / precision / recall and success rate (share passed) over scored garments."""
    if not rows:
        return {"n": 0, "mean_iou": float("nan"), "mean_precision": float("nan"),
                "mean_recall": float("nan"), "success_rate": float("nan")}
    mean = lambda key: round(float(np.mean([r[key] for r in rows])), 4)   # noqa: E731
    return {"n": len(rows), "mean_iou": mean("iou"), "mean_precision": mean("precision"),
            "mean_recall": mean("recall"), "success_rate": mean("passed")}


def test_set_stems(index_csv: str | Path, level: int) -> set[str]:
    """Photo stems in one level's test set (data/dataset_index.csv from scripts/import_dataset.py)."""
    import csv
    with open(index_csv, newline="") as f:
        return {Path(r["image"]).stem for r in csv.DictReader(f) if r[f"level{level}"] == "1"}


def main():
    parser = argparse.ArgumentParser(description="Score predicted masks against hand-labeled masks (IoU).")
    parser.add_argument("pred_dir", help="folder of predicted <photo_stem>__<category>.png masks")
    parser.add_argument("--labels", default="data/labels", help="folder of label masks (default data/labels)")
    parser.add_argument("--pass-iou", type=float, default=DEFAULT_PASS_IOU)
    parser.add_argument("--category", choices=["top", "bottom", "dress"], help="only score this category")
    parser.add_argument("--index", help="data/dataset_index.csv: only score photos in --level's test set")
    parser.add_argument("--level", type=int, choices=[1, 2], default=1)
    parser.add_argument("--quiet", action="store_true", help="summary only, no per-garment lines")
    parser.add_argument("--save", help="folder to save per_garment_scores.csv + summary_scores.csv")
    args = parser.parse_args()

    stems = test_set_stems(args.index, args.level) if args.index else None
    rows = score_folder(args.pred_dir, args.labels, args.pass_iou, category=args.category, stems=stems)
    for r in ([] if args.quiet else rows):
        print(f"{r['photo']:40s} {r['category']:7s} IoU={r['iou']:.3f}  P={r['precision']:.3f}  "
              f"R={r['recall']:.3f}  {'PASS' if r['passed'] else 'FAIL'}{'' if r['predicted'] else '  (no prediction)'}")
    s = summarize(rows)
    if args.save:
        from wardrobe.common.io_utils import write_rows
        write_rows(Path(args.save) / "per_garment_scores.csv", rows,
                   ("photo", "category", "predicted", "iou", "precision", "recall", "passed"))
        write_rows(Path(args.save) / "summary_scores.csv", [{**s, "pass_iou": args.pass_iou}],
                   ("n", "mean_iou", "mean_precision", "mean_recall", "success_rate", "pass_iou"))
        print(f"saved {Path(args.save) / 'per_garment_scores.csv'} and summary_scores.csv")
    print(f"\n{s['n']} garments | mean IoU {s['mean_iou']} | precision {s['mean_precision']} | "
          f"recall {s['mean_recall']} | success rate (IoU >= {args.pass_iou}) {s['success_rate']}")


if __name__ == "__main__":
    main()
