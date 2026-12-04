"""Level 1 metrics: mask IoU (labeled subset), success rate, color accuracy, reviewer agreement."""
# Owner: Chloe
# Level: 1
# In:   L1 masks + label masks + L1 predictions CSV + review CSV + garment log
# Out:  metrics dict
# Mock: tests/fixtures/l1_predictions.csv + review_example.csv + garment_log_example.csv + mask_*.png
#
# Definitions (put these in the report):
#   IoU / success rate: L1 photos with a hand-labeled top mask. found=0 or a
#     missing predicted mask counts as IoU 0 (a failure), not skipped.
#   color top-1 / top-3: photos with found=1; truth = garment log "color".
#   color_2 recall: patterned garments (color_2 not blank) with found=1;
#     hit if the log's color_2 is anywhere in color_1..color_3.
#   reviews: level-1 rows only. Kappa pairs the two reviews of each
#     (photo, garment_index), ordered by reviewer name.

from __future__ import annotations

import argparse
import warnings
from collections import defaultdict
from pathlib import Path
from typing import Optional, Union

import numpy as np
from sklearn.metrics import cohen_kappa_score

from wardrobe.common import io_utils
from wardrobe.common.config import load_config
from wardrobe.common.types import COLOR_NAMES, L1_PRED_COLUMNS, REVIEW_COLUMNS
from wardrobe.evaluation import dataset

PathLike = Union[str, Path]
NAN = float("nan")
SUMMARY_COLUMNS = ("metric", "value")
PER_PHOTO_COLUMNS = ("photo", "found", "iou", "color_top1", "color_top3")
PRED_COLOR_COLUMNS = ("color_1", "color_2", "color_3")


def as_bool(value: str) -> bool:
    """CSV 0/1 (or true/false) -> bool. Blank or anything else is an error."""
    v = str(value).strip().lower()
    if v in ("1", "true", "yes"):
        return True
    if v in ("0", "false", "no"):
        return False
    raise ValueError(f"expected 0/1, got {value!r}")


def _rate(hits: int, n: int) -> float:
    return hits / n if n else NAN


def iou(pred: np.ndarray, truth: np.ndarray) -> float:
    """Intersection over union of two bool masks (both empty -> 1.0)."""
    if pred.shape != truth.shape:
        raise ValueError(f"mask shapes differ: {pred.shape} vs {truth.shape}")
    union = np.logical_or(pred, truth).sum()
    if union == 0:
        return 1.0
    return float(np.logical_and(pred, truth).sum() / union)


# ---------------------------------------- TODO 1: mean IoU + success rate

def _mask_metrics(truth, found, per_photo, labels_dir, pred_mask_dir, pass_iou, template):
    if labels_dir is None or pred_mask_dir is None:
        return {"n_labeled": 0, "mean_iou": NAN, "success_rate": NAN}
    scores = []
    for row in dataset.labeled_rows(list(truth.values()), labels_dir):
        photo, stem = row["photo"], Path(row["photo"]).stem
        label = io_utils.load_mask(Path(labels_dir) / f"{stem}__{row['category']}.png")
        pred_path = Path(pred_mask_dir) / template.format(stem=stem)
        if found[photo] and pred_path.exists():
            score = iou(io_utils.load_mask(pred_path), label)
        else:
            if found[photo]:
                warnings.warn(f"{photo}: found=1 but no mask at {pred_path}; scoring IoU 0")
            score = 0.0
        per_photo[photo]["iou"] = round(score, 4)
        scores.append(score)
    n = len(scores)
    return {
        "n_labeled": n,
        "mean_iou": float(np.mean(scores)) if n else NAN,
        "success_rate": _rate(sum(s >= pass_iou for s in scores), n),
    }


# ------------------------- TODO 2 + 3: color top-1 / top-3, color_2 recall

def _color_metrics(preds, truth, per_photo):
    n = top1 = top3 = c2_n = c2_hits = 0
    for r in preds:
        if not as_bool(r["found"]):
            continue
        predicted = [r[c].strip() for c in PRED_COLOR_COLUMNS if r[c].strip()]
        unknown = [c for c in predicted if c not in COLOR_NAMES]
        if unknown:
            raise ValueError(f"{r['photo']}: colors not in COLOR_NAMES: {unknown}")
        t = truth[r["photo"]]
        hit1 = bool(predicted) and predicted[0] == t["color"]
        hit3 = t["color"] in predicted
        n, top1, top3 = n + 1, top1 + hit1, top3 + hit3
        per_photo[r["photo"]].update(color_top1=int(hit1), color_top3=int(hit3))
        if t["color_2"]:
            c2_n += 1
            c2_hits += t["color_2"] in predicted
    return {
        "n_found": n,
        "color_top1_acc": _rate(top1, n),
        "color_top3_hit": _rate(top3, n),
        "n_patterned": c2_n,
        "color2_recall": _rate(c2_hits, c2_n),
    }


# --------------------------------- TODO 4: pass/fail rate + Cohen's kappa

def _review_metrics(reviews, level=1):
    rows = [r for r in reviews if r["level"].strip() == str(level)]
    by_item = defaultdict(list)
    for r in rows:
        by_item[(r["photo"], r["garment_index"])].append(r)

    a, b = [], []
    for (photo, gi), rs in sorted(by_item.items()):
        if len(rs) > 2:
            raise ValueError(f"{photo} garment {gi}: {len(rs)} reviews, expected 2")
        if len(rs) == 2:
            rs.sort(key=lambda r: r["reviewer"])
            a.append(as_bool(rs[0]["passed"]))
            b.append(as_bool(rs[1]["passed"]))

    kappa = NAN
    if len(a) >= 2 and len(set(a + b)) > 1:     # undefined if every review agrees
        kappa = float(cohen_kappa_score(a, b))
    return {
        "n_reviews": len(rows),
        "review_pass_rate": _rate(sum(as_bool(r["passed"]) for r in rows), len(rows)),
        "n_review_pairs": len(a),
        "review_agreement": _rate(sum(x == y for x, y in zip(a, b)), len(a)),
        "cohen_kappa": kappa,
    }


# ---------------------------------------------------------------- all

def compute_metrics(
    pred_csv: PathLike,
    review_csv: PathLike,
    garment_log: PathLike,
    labels_dir: Optional[PathLike] = None,
    pred_mask_dir: Optional[PathLike] = None,
    pass_iou: Optional[float] = None,
    pred_mask_template: str = "{stem}.png",
) -> tuple[dict, list[dict]]:
    """Returns (metrics dict, per-photo rows). IoU is skipped (NaN) without mask dirs.
    pass_iou defaults to evaluation.pass_iou in config.yaml (0.7)."""
    if pass_iou is None:
        pass_iou = load_config()["evaluation"]["pass_iou"]
    preds = io_utils.read_rows(pred_csv, L1_PRED_COLUMNS)
    photos = [r["photo"] for r in preds]
    if len(set(photos)) != len(photos):
        raise ValueError(f"{Path(pred_csv).name} has duplicate photos")
    found = {r["photo"]: as_bool(r["found"]) for r in preds}

    table = dataset.build_table(photos, garment_log)
    truth = {r["photo"]: r for r in dataset.l1_rows(table)}
    no_top = sorted(set(photos) - set(truth))
    if no_top:
        raise ValueError(f"L1 predictions for photos with no top: {no_top}")

    per_photo = {p: {"photo": p, "found": int(found[p]), "iou": "",
                     "color_top1": "", "color_top3": ""} for p in photos}
    metrics = {}
    metrics.update(_mask_metrics(truth, found, per_photo, labels_dir,
                                 pred_mask_dir, pass_iou, pred_mask_template))
    metrics.update(_color_metrics(preds, truth, per_photo))
    metrics.update(_review_metrics(io_utils.read_rows(review_csv, REVIEW_COLUMNS)))
    return metrics, list(per_photo.values())


# ------------------------------------------ TODO 5: python -m entry point

def main(argv=None) -> dict:
    p = argparse.ArgumentParser(description="Level 1 metrics")
    p.add_argument("--pred", default="tests/fixtures/l1_predictions.csv")
    p.add_argument("--reviews", default="tests/fixtures/review_example.csv")
    p.add_argument("--garment-log", default="tests/fixtures/garment_log_example.csv")
    p.add_argument("--labels", default=None, help="folder of <stem>__top.png labels")
    p.add_argument("--pred-masks", default=None, help="folder of predicted L1 masks")
    p.add_argument("--mask-template", default="{stem}.png")
    p.add_argument("--pass-iou", type=float, default=None, help="default: config evaluation.pass_iou")
    p.add_argument("--out", default="outputs")
    args = p.parse_args(argv)

    metrics, per_photo = compute_metrics(
        args.pred, args.reviews, args.garment_log, args.labels,
        args.pred_masks, args.pass_iou, args.mask_template,
    )
    print("Level 1 metrics")
    for k, v in metrics.items():
        print(f"  {k:<18} {v:.3f}" if isinstance(v, float) else f"  {k:<18} {v}")

    out = Path(args.out)
    io_utils.write_rows(out / "metrics_level1.csv",
                        [{"metric": k, "value": v} for k, v in metrics.items()],
                        SUMMARY_COLUMNS)
    io_utils.write_rows(out / "l1_per_photo.csv", per_photo, PER_PHOTO_COLUMNS)
    print(f"saved {out / 'metrics_level1.csv'} and {out / 'l1_per_photo.csv'}")
    return metrics


if __name__ == "__main__":
    main()
