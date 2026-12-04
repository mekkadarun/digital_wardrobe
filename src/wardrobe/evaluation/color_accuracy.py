"""Color accuracy: predicted color names vs the hand-checked labels in data/color_labels.csv."""
# Owner: Arun
# Level: 1, 2
# In:   predictions CSV (photo, found, color_1..color_3) + data/color_labels.csv (image, category, color, color_2)
# Out:  top-1 accuracy, top-3 hit rate, color_2 recall, per-color breakdown, common confusions
#
# Usage:  python -m wardrobe.evaluation.color_accuracy outputs/level1/l1_predictions.csv
#         python -m wardrobe.evaluation.color_accuracy outputs/level1_nowb/l1_predictions.csv --save
#
# Definitions (put these in the report):
#   scored     = labeled garments of --category whose photo is in the predictions CSV with found=1
#                (a missed garment is a segmentation failure, already counted by mask_metrics)
#   top-1      = the most common predicted color (color_1) equals the label's color
#   top-3      = the label's color is anywhere in color_1..color_3
#   color_2    = for two-color garments: the label's color_2 is anywhere in color_1..color_3

from __future__ import annotations

import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path

from wardrobe.common.types import COLOR_NAMES

PRED_COLORS = ("color_1", "color_2", "color_3")
SCORE_COLUMNS = ("image", "category", "color", "color_2", "pred_1", "pred_2", "pred_3", "top1", "top3", "color2_hit")


def _read(path) -> list[dict]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def score_colors(pred_rows: list[dict], label_rows: list[dict], category: str = "top") -> tuple[dict, list[dict]]:
    """Returns (summary, per-garment rows). Rows only for labeled garments the pipeline found."""
    preds = {r["photo"]: r for r in pred_rows}
    labels = [r for r in label_rows if r["category"] == category and r["color"]]
    rows, missed, not_run = [], 0, 0
    for lab in labels:
        p = preds.get(lab["image"])
        if p is None:
            not_run += 1
            continue
        if str(p["found"]).strip() != "1":
            missed += 1
            continue
        got = [p[c].strip() for c in PRED_COLORS if p.get(c, "").strip()]
        bad = [c for c in got if c not in COLOR_NAMES]
        if bad:
            raise ValueError(f"{lab['image']}: colors not in COLOR_NAMES: {bad}")
        got += [""] * (3 - len(got))
        c2 = lab.get("color_2", "").strip()
        rows.append({"image": lab["image"], "category": category, "color": lab["color"], "color_2": c2,
                     "pred_1": got[0], "pred_2": got[1], "pred_3": got[2],
                     "top1": int(got[0] == lab["color"]), "top3": int(lab["color"] in got),
                     "color2_hit": (int(c2 in got) if c2 else "")})
    n = len(rows)
    two = [r for r in rows if r["color_2"]]
    summary = {
        "n_labeled": len(labels), "n_not_run": not_run, "n_missed": missed, "n_scored": n,
        "top1_acc": sum(r["top1"] for r in rows) / n if n else float("nan"),
        "top3_hit": sum(r["top3"] for r in rows) / n if n else float("nan"),
        "n_two_color": len(two),
        "color2_recall": sum(r["color2_hit"] for r in two) / len(two) if two else float("nan"),
    }
    return summary, rows


def per_color(rows: list[dict]) -> list[dict]:
    """One row per true color, in COLOR_NAMES order: n, top-1, top-3, and what it was called when wrong."""
    by = defaultdict(list)
    for r in rows:
        by[r["color"]].append(r)
    out = []
    for c in COLOR_NAMES:
        rs = by.get(c, [])
        if not rs:
            continue
        wrong = Counter(r["pred_1"] for r in rs if not r["top1"])
        out.append({"color": c, "n": len(rs), "top1": sum(r["top1"] for r in rs), "top3": sum(r["top3"] for r in rs),
                    "called": ", ".join(f"{k} x{v}" for k, v in wrong.most_common())})
    return out


def main(argv=None) -> dict:
    root = Path(__file__).resolve().parents[3]
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("pred", help="predictions CSV with photo, found, color_1..color_3")
    p.add_argument("--labels", default=str(root / "data/color_labels.csv"))
    p.add_argument("--category", default="top")
    p.add_argument("--save", action="store_true", help="write color_scores.csv + color_by_color.csv next to pred")
    args = p.parse_args(argv)

    summary, rows = score_colors(_read(args.pred), _read(args.labels), args.category)
    table = per_color(rows)
    print(f"Color accuracy ({args.category}): {summary['n_scored']} scored of {summary['n_labeled']} labeled "
          f"({summary['n_missed']} garment not found, {summary['n_not_run']} photo not in predictions)")
    print(f"  top-1 {summary['top1_acc']:.3f}   top-3 {summary['top3_hit']:.3f}   "
          f"color_2 recall {summary['color2_recall']:.3f} (n={summary['n_two_color']})")
    print(f"\n  {'color':<7} {'n':>3} {'top1':>5} {'top3':>5}  wrong top-1 called")
    for t in table:
        print(f"  {t['color']:<7} {t['n']:>3} {t['top1']:>5} {t['top3']:>5}  {t['called']}")

    if args.save:
        out = Path(args.pred).parent
        for name, data, cols in (("color_scores.csv", rows, SCORE_COLUMNS),
                                 ("color_by_color.csv", table, ("color", "n", "top1", "top3", "called"))):
            with open(out / name, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=cols)
                w.writeheader()
                w.writerows(data)
        print(f"\nsaved {out / 'color_scores.csv'} and {out / 'color_by_color.csv'}")
    return summary


if __name__ == "__main__":
    main()
