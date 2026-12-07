"""CLI: run the Level 2 pipeline on one image or a folder; writes cutouts + L2 predictions CSV."""
# Owner: Chloe
# Level: 2
#
# Usage (from the repo root, with PYTHONPATH=src):
#   python scripts/run_level2.py --input tests/fixtures/real/ --output outputs/level2
#   python scripts/run_level2.py --input data/photos/arun_g01_indoor_01.jpg
#
# Writes to --output:
#   cutouts/<photo_stem>__<i>_<category>.png   Garment.cutout (BGR on white)
#   masks/<photo_stem>__<i>_<category>.png     Garment.mask (0/255)
#   l2_predictions.csv                         L2_PRED_COLUMNS
#   l2_failures.txt                            photos the pipeline crashed on
#
# Assumes Avery's pipeline exposes  pipeline.run(image_path) -> list[Garment].

from __future__ import annotations

import argparse
import sys
import traceback
from pathlib import Path

from wardrobe.common import io_utils
from wardrobe.common.types import L2_PRED_COLUMNS
from wardrobe.level2 import pipeline


def garment_row(photo: str, index: int, garment) -> dict:
    colors = list(garment.colors[:3]) + [""] * (3 - len(garment.colors[:3]))
    return {
        "photo": photo,
        "garment_index": index,
        "category": garment.category,
        "color_1": colors[0],
        "color_2": colors[1],
        "color_3": colors[2],
    }


# ------------------------------------------- TODO 1: argparse --input --output

def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run the Level 2 pipeline")
    p.add_argument("--input", required=True, help="one photo or a folder of photos")
    p.add_argument("--output", default="outputs/level2", help="folder for results")
    p.add_argument("--stop-on-error", action="store_true",
                   help="crash on the first failing photo instead of skipping it")
    return p.parse_args(argv)


# --------------------------------------------- TODO 2: write L2_PRED_COLUMNS

def main(argv=None) -> int:
    args = parse_args(argv)
    inp, out = Path(args.input), Path(args.output)
    photos = [inp] if inp.is_file() else io_utils.list_photos(inp)
    if not photos:
        print(f"no photos found in {inp}")
        return 1

    rows, failures = [], []
    for n, path in enumerate(photos, start=1):
        try:
            garments = pipeline.run(path)
        except Exception as e:
            if args.stop_on_error:
                raise
            failures.append(f"{path.name}: {type(e).__name__}: {e}")
            print(f"[{n}/{len(photos)}] {path.name}: FAILED ({type(e).__name__}: {e})")
            traceback.print_exc(limit=2)
            continue

        for i, g in enumerate(garments):
            name = f"{path.stem}__{i}_{g.category}.png"
            io_utils.save_cutout(out / "cutouts" / name, g.cutout)
            io_utils.save_mask(out / "masks" / name, g.mask)
            rows.append(garment_row(path.name, i, g))
        cats = ", ".join(f"{g.category}/{g.colors[0] if g.colors else '?'}" for g in garments)
        print(f"[{n}/{len(photos)}] {path.name}: {len(garments)} garment(s) {cats}")

    io_utils.write_rows(out / "l2_predictions.csv", rows, L2_PRED_COLUMNS)
    (out / "l2_failures.txt").write_text("\n".join(failures) + "\n" if failures else "",
                                         encoding="utf-8")
    print(f"\n{len(photos) - len(failures)}/{len(photos)} photos ok, {len(rows)} garments")
    print(f"saved {out / 'l2_predictions.csv'}")
    if failures:
        print(f"{len(failures)} failed, see {out / 'l2_failures.txt'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())