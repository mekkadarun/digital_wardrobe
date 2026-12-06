"""Level 1 failure analysis: why each image failed, how often, example figures, and color confusions."""
# Owner: Arun
# Level: 1
# In:   a run folder from scripts/run_level1.py, scored with mask_metrics --save (and color_accuracy --save)
#       + data/dataset_index.csv (MediaPipe reference face) + data/raw + data/labels
# Out:  <run>/failure_analysis/: breakdown.csv, per_image.csv, face_size.csv, color_confusion.png,
#       examples_<category>.jpg (photo + boxes | mask vs truth | cutout + colors), best.jpg
#
# Usage:  python -m wardrobe.evaluation.failure_analysis                  # outputs/level1
#         python -m wardrobe.evaluation.failure_analysis --run outputs/level1_gw --n 6
#
# Categories (each image gets the first that applies; put these in the report):
#   no_face           Haar found no usable face (pipeline stops)
#   wrong_face        Haar's face center is outside MediaPipe's reference face box (box lands on the wrong spot)
#   no_garment        face ok, but the mask was too small to count (< 10% of the torso box)
#   pass              IoU >= pass_iou
#   missing_parts     recall < 0.7, precision ok: sleeves / half a jacket / lower part cut off
#   extra_background  precision < 0.7, recall ok: background, skin, or pants leaked in
#   both              precision and recall both < 0.7
#   borderline        precision and recall both >= 0.7, but IoU just under pass_iou
# (The proposal planned a breakdown by setting: indoor / dim / sitting ... The public dataset has no setting
#  labels, so failures are broken down by pipeline step and by face size instead.)

from __future__ import annotations

import argparse
import csv
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from wardrobe.common import visualization as vis
from wardrobe.common.io_utils import load_image, load_mask, save_image
from wardrobe.common.types import COLOR_NAMES, BBox

CATEGORIES = ("pass", "no_face", "wrong_face", "no_garment", "missing_parts", "extra_background", "both",
              "borderline")
PR_OK = 0.7                      # precision / recall below this is called "low"
PER_IMAGE_COLUMNS = ("image", "split", "category", "iou", "precision", "recall", "face_size")


def _read(path: Path) -> list[dict]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def _write(path: Path, rows: list[dict], cols) -> None:
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(cols))
        w.writeheader()
        w.writerows(rows)


def _box(row: dict, prefix: str) -> Optional[BBox]:
    vals = [row.get(f"{prefix}_{k}", "") for k in "xywh"]
    return BBox(*map(int, vals)) if all(v != "" for v in vals) else None


def face_is_right(face: Optional[BBox], ref: Optional[BBox]) -> Optional[bool]:
    """True if face's center falls inside the reference box; None if either is missing."""
    if face is None or ref is None:
        return None
    cx, cy = face.x + face.w / 2, face.y + face.h / 2
    return ref.x <= cx <= ref.x + ref.w and ref.y <= cy <= ref.y + ref.h


def classify(failed_step: str, face_ok: Optional[bool], iou: float, precision: float, recall: float,
             pass_iou: float = 0.7) -> str:
    """One failure category per image (see the table at the top of this file)."""
    if failed_step == "face":
        return "no_face"
    if face_ok is False:
        return "wrong_face"
    if failed_step:
        return "no_garment"
    if iou >= pass_iou:
        return "pass"
    low_p, low_r = precision < PR_OK, recall < PR_OK
    return "both" if low_p and low_r else "missing_parts" if low_r else "extra_background" if low_p else "borderline"


def analyze(details: list[dict], scores: list[dict], index: dict[str, dict], pass_iou: float = 0.7) -> list[dict]:
    """Per-image rows: category + scores + reference face size (face width / image width)."""
    score = {s["photo"]: s for s in scores}
    rows = []
    for d in details:
        img = d["photo"]
        s = score.get(Path(img).stem)
        if s is None:
            continue
        ref = _box(index[img], "face") if img in index else None
        cat = classify(d["failed_step"], face_is_right(_box(d, "face"), ref),
                       float(s["iou"]), float(s["precision"]), float(s["recall"]), pass_iou)
        rows.append({"image": img, "split": index.get(img, {}).get("split", ""), "category": cat,
                     "iou": float(s["iou"]), "precision": float(s["precision"]), "recall": float(s["recall"]),
                     "face_size": ref.w if ref else ""})
    return rows


def breakdown(rows: list[dict]) -> list[dict]:
    n = len(rows)
    by = defaultdict(list)
    for r in rows:
        by[r["category"]].append(r["iou"])
    return [{"category": c, "n": len(by[c]), "share": round(len(by[c]) / n, 3) if n else 0,
             "mean_iou": round(float(np.mean(by[c])), 3) if by[c] else ""} for c in CATEGORIES]


def face_size_table(rows: list[dict], image_widths: dict[str, int]) -> list[dict]:
    """Haar miss rate and pass rate by reference face width / image width, split into thirds of the images."""
    sized = [(r["face_size"] / image_widths[r["image"]], r) for r in rows
             if r["face_size"] != "" and r["image"] in image_widths]
    if not sized:
        return []
    b = np.percentile([x for x, _ in sized], [100 / 3, 200 / 3])
    names = (f"smallest third (< {b[0]:.0%} of width)", f"middle third ({b[0]:.0%}-{b[1]:.0%})",
             f"largest third (>= {b[1]:.0%})")
    by = defaultdict(list)
    for rel, r in sized:
        by[names[int(rel >= b[0]) + int(rel >= b[1])]].append(r)
    out = []
    for name in names:
        rs = by.get(name, [])
        if rs:
            out.append({"face_size": name, "n": len(rs),
                        "no_face_rate": round(sum(r["category"] == "no_face" for r in rs) / len(rs), 3),
                        "pass_rate": round(sum(r["category"] == "pass" for r in rs) / len(rs), 3),
                        "mean_iou": round(float(np.mean([r["iou"] for r in rs])), 3)})
    return out


def confusion_image(color_rows: list[dict], cell: int = 44) -> np.ndarray:
    """Labeled color (rows) vs predicted color_1 (columns), counts in cells; diagonal = correct."""
    names = [c for c in COLOR_NAMES if any(r["color"] == c or r["pred_1"] == c for r in color_rows)]
    idx = {c: i for i, c in enumerate(names)}
    m = np.zeros((len(names), len(names)), int)
    for r in color_rows:
        if r["pred_1"] in idx:
            m[idx[r["color"]], idx[r["pred_1"]]] += 1
    pad, n = 80, len(names)
    img = np.full((pad + n * cell + 30, pad + n * cell + 10, 3), 255, np.uint8)
    rowmax = np.maximum(m.sum(1, keepdims=True), 1)
    for i in range(n):
        for j in range(n):
            x, y = pad + j * cell, pad + i * cell
            frac = m[i, j] / rowmax[i, 0]
            col = (255 - 180 * frac, 255 - 120 * frac, 255) if i != j else (255 - 150 * frac, 255, 255 - 150 * frac)
            cv2.rectangle(img, (x, y), (x + cell, y + cell), tuple(int(v) for v in col), -1)
            cv2.rectangle(img, (x, y), (x + cell, y + cell), (210, 210, 210), 1)
            if m[i, j]:
                cv2.putText(img, str(m[i, j]), (x + cell // 2 - 6, y + cell // 2 + 6), cv2.FONT_HERSHEY_SIMPLEX,
                            0.55, (0, 0, 0), 1, cv2.LINE_AA)
    for i, c in enumerate(names):
        cv2.putText(img, c, (4, pad + i * cell + cell // 2 + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1,
                    cv2.LINE_AA)
        tmp = np.full((cell, pad - 4, 3), 255, np.uint8)
        cv2.putText(tmp, c, (2, cell // 2 + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
        img[4:pad, pad + i * cell:pad + (i + 1) * cell] = cv2.rotate(tmp, cv2.ROTATE_90_COUNTERCLOCKWISE)[:pad - 4]
    cv2.putText(img, "rows: labeled color   columns: predicted color_1", (pad, pad + n * cell + 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (80, 80, 80), 1, cv2.LINE_AA)
    return img


def example_rows(rows, details, index, preds, raw, labels, masks, height=300) -> dict[str, np.ndarray]:
    """{image name: garment_view row} for the given per-image rows."""
    det = {d["photo"]: d for d in details}
    out = {}
    for r in rows:
        img_name, stem = r["image"], Path(r["image"]).stem
        image = load_image(raw / img_name)
        mpath, tpath = masks / f"{stem}__top.png", labels / f"{stem}__top.png"
        p = preds.get(img_name, {})
        colors = [p.get(f"color_{i}", "") for i in (1, 2, 3)]
        title = f"{img_name}  {r['category']}  IoU {r['iou']:.2f}  P {r['precision']:.2f}  R {r['recall']:.2f}"
        out[img_name] = vis.garment_view(
            image, load_mask(mpath) if mpath.exists() else None, load_mask(tpath) if tpath.exists() else None,
            face=_box(det[img_name], "face"), torso=_box(det[img_name], "torso"),
            ref_face=_box(index.get(img_name, {}), "face"), colors=[c for c in colors if c], title=title,
            height=height)
    return out


def main(argv=None) -> list[dict]:
    root = Path(__file__).resolve().parents[3]
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", default=str(root / "outputs/level1"), help="run_level1 output folder (scored)")
    p.add_argument("--index", default=str(root / "data/dataset_index.csv"))
    p.add_argument("--raw", default=str(root / "data/raw"))
    p.add_argument("--labels", default=str(root / "data/labels"))
    p.add_argument("--n", type=int, default=4, help="example images per category")
    p.add_argument("--pass-iou", type=float, default=0.7)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)

    run, out = Path(args.run), Path(args.run) / "failure_analysis"
    if not (run / "per_garment_scores.csv").exists():
        raise SystemExit(f"{run / 'per_garment_scores.csv'} missing: run mask_metrics with --save first (README)")
    out.mkdir(parents=True, exist_ok=True)
    details = _read(run / "l1_details.csv")
    index = {r["image"]: r for r in _read(Path(args.index))}
    preds = {r["photo"]: r for r in _read(run / "l1_predictions.csv")}
    rows = analyze(details, _read(run / "per_garment_scores.csv"), index, args.pass_iou)

    widths = {}
    for r in rows:
        if r["face_size"] != "":
            widths[r["image"]] = cv2.imread(str(Path(args.raw) / r["image"]), cv2.IMREAD_REDUCED_GRAYSCALE_2).shape[1] * 2
    table, sizes = breakdown(rows), face_size_table(rows, widths)
    _write(out / "per_image.csv", rows, PER_IMAGE_COLUMNS)
    _write(out / "breakdown.csv", table, ("category", "n", "share", "mean_iou"))
    _write(out / "face_size.csv", sizes, ("face_size", "n", "no_face_rate", "pass_rate", "mean_iou"))

    print(f"Level 1 failure analysis: {len(rows)} images ({run})")
    for t in table:
        print(f"  {t['category']:<17} {t['n']:>4}  {t['share']:>6.1%}   mean IoU {t['mean_iou']}")
    print("\n  by reference face size (MediaPipe face width / image width):")
    for s in sizes:
        print(f"  {s['face_size']:<34} n={s['n']:<4} no face {s['no_face_rate']:.0%}   pass {s['pass_rate']:.0%}")

    # example figures: a seeded random sample per category (representative, not cherry-picked) + the best passes
    rng = random.Random(args.seed)
    kw = dict(details=details, index=index, preds=preds, raw=Path(args.raw), labels=Path(args.labels),
              masks=run / "masks")
    for cat in CATEGORIES:
        rs = [r for r in rows if r["category"] == cat]
        if rs:
            pick = rng.sample(rs, min(args.n, len(rs)))
            save_image(out / f"examples_{cat}.jpg", vis.grid(list(example_rows(pick, **kw).values()), cols=1))
    best = sorted((r for r in rows if r["category"] == "pass"), key=lambda r: -r["iou"])[:args.n]
    if best:
        save_image(out / "best.jpg", vis.grid(list(example_rows(best, **kw).values()), cols=1))

    if (run / "color_scores.csv").exists():
        color_rows = _read(run / "color_scores.csv")
        save_image(out / "color_confusion.png", confusion_image(color_rows))
        wrong = Counter((r["color"], r["pred_1"]) for r in color_rows if r["top1"] == "0")
        print("\n  most common color mistakes (labeled -> predicted):",
              ", ".join(f"{a}->{b} x{n}" for (a, b), n in wrong.most_common(6)) or "none")
    else:
        print("\n  (no color_scores.csv: run color_accuracy --save for the color confusion matrix)")
    print(f"\nsaved to {out}/")
    return rows


if __name__ == "__main__":
    main()
