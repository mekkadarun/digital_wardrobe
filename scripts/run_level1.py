"""CLI: run the Level 1 pipeline on one image or a folder; writes cutouts + L1 predictions CSV."""
# Owner: Arun
# Level: 1
#
# Usage:  python scripts/run_level1.py                            # the Level 1 test set from data/dataset_index.csv
#         python scripts/run_level1.py --limit 20                 # quick try on the first 20
#         python scripts/run_level1.py --white-balance none --output outputs/level1_nowb   # color ablation (TA #2)
#         python scripts/run_level1.py --input some_photo.jpg     # one image
#         python scripts/run_level1.py --workers 12               # parallel (default: CPU count - 2)
#
# Writes to --output (default outputs/level1/):
#   masks/<stem>__top.png      predicted mask (same names as data/labels/, so mask_metrics can score them)
#   cutouts/<stem>.png         garment on white
#   l1_predictions.csv         L1_PRED_COLUMNS (photo, found, color_1..3)
#   l1_details.csv             per photo: which step failed, face/torso boxes, mask size, seconds (failure analysis)
# Then score:  python -m wardrobe.evaluation.mask_metrics outputs/level1/masks --category top --index data/dataset_index.csv --level 1

import argparse
import copy
import csv
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

from wardrobe.common import io_utils
from wardrobe.common.config import load_config
from wardrobe.common.types import L1_PRED_COLUMNS
from wardrobe.level1.pipeline import run_level1

REPO_ROOT = Path(__file__).resolve().parents[1]
DETAIL_COLUMNS = ("photo", "failed_step", "face_x", "face_y", "face_w", "face_h",
                  "torso_x", "torso_y", "torso_w", "torso_h", "mask_pixels", "seconds")


def box_fields(prefix, box):
    return {f"{prefix}_{k}": (getattr(box, k) if box else "") for k in ("x", "y", "w", "h")}


def photo_list(args) -> list[Path]:
    src = Path(args.input)
    if src.is_file():
        return [src]
    index = Path(args.index)
    if not args.all and index.exists():
        with open(index, newline="") as f:
            names = [r["image"] for r in csv.DictReader(f) if r["level1"] == "1"]
        return [src / n for n in names]
    return io_utils.list_photos(src)


def _one(job):
    """Run Level 1 on one photo in a worker; save its outputs; return (prediction row, detail row)."""
    path, cfg, out = job
    t0 = time.time()
    r = run_level1(path, cfg)
    g = r.garment
    failed = "face" if r.face is None else "torso" if r.torso is None else "mask" if g is None else ""
    if g is not None:
        io_utils.save_mask(out / "masks" / f"{path.stem}__top.png", g.mask)
        io_utils.save_cutout(out / "cutouts" / f"{path.stem}.png", g.cutout)
    colors = (g.colors if g else []) + ["", "", ""]
    pred = {"photo": path.name, "found": int(g is not None), "color_1": colors[0], "color_2": colors[1],
            "color_3": colors[2]}
    detail = {"photo": path.name, "failed_step": failed, **box_fields("face", r.face), **box_fields("torso", r.torso),
              "mask_pixels": int(g.mask.sum()) if g else 0, "seconds": round(time.time() - t0, 2)}
    return pred, detail


def _init_worker():
    """One thread per worker: k-means / numpy / OpenCV thread pools x workers would thrash the CPU."""
    import cv2
    from threadpoolctl import threadpool_limits
    cv2.setNumThreads(1)
    threadpool_limits(1)          # env vars are too late here: numpy/sklearn already started their pools


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", default=str(REPO_ROOT / "data/raw"), help="image file or folder")
    p.add_argument("--index", default=str(REPO_ROOT / "data/dataset_index.csv"), help="use its level1 test set")
    p.add_argument("--all", action="store_true", help="every image in --input, ignoring the index")
    p.add_argument("--output", default=str(REPO_ROOT / "outputs/level1"))
    p.add_argument("--limit", type=int, default=0, help="only the first N photos (0 = all)")
    p.add_argument("--white-balance", choices=["none", "gray_world"], help="override config level1.white_balance")
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    args = p.parse_args(argv)

    cfg = copy.deepcopy(load_config())
    if args.white_balance:
        cfg["level1"]["white_balance"] = args.white_balance
    photos = photo_list(args)[: args.limit or None]
    if not photos:
        sys.exit(f"no photos found in {args.input}")
    out = Path(args.output)

    jobs = [(path, cfg, out) for path in photos]
    preds, details, t_start = [], [], time.time()
    with Pool(args.workers, initializer=_init_worker) if args.workers > 1 else _Serial() as pool:
        for i, (pred, detail) in enumerate(pool.imap(_one, jobs), 1):     # imap keeps input order
            preds.append(pred)
            details.append(detail)
            if i % 25 == 0 or i == len(photos):
                print(f"  {i}/{len(photos)}  ({time.time() - t_start:.0f}s)", flush=True)

    io_utils.write_rows(out / "l1_predictions.csv", preds, L1_PRED_COLUMNS)
    io_utils.write_rows(out / "l1_details.csv", details, DETAIL_COLUMNS)
    n = len(details)
    fails = {s: sum(d["failed_step"] == s for d in details) for s in ("face", "torso", "mask")}
    print(f"[done] {n} photos -> {out}")
    print(f"       garment found: {n - sum(fails.values())}/{n} | failed at face: {fails['face']}, "
          f"torso: {fails['torso']}, mask: {fails['mask']}")


class _Serial:
    """Stand-in for Pool when --workers 1 (easier to debug)."""
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def imap(self, fn, jobs):
        return map(fn, jobs)


if __name__ == "__main__":
    main()
