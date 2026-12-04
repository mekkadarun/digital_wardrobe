"""Turn the downloaded Roboflow export into our format: images, 0/255 label masks, a test-set index, and a color-tagging sheet."""
# Owner: Arun
# Level: 1, 2 (evaluation data)
#
# Usage:  python scripts/download_dataset.py      # first: data/roboflow/
#         python scripts/import_dataset.py        # -> data/raw/, data/labels/, data/dataset_index.csv, data/color_labels.csv
#         python scripts/import_dataset.py --color-subset 40 --seed 0
#
# What it does
#   1. Class mapping: shirt + jacket -> top, pants -> bottom, dress -> dress (Roboflow's parent class is dropped).
#      Several polygons of one category in an image (jacket over a shirt) merge into one mask.
#   2. Images are renamed rf_<split>_<NNNN>.jpg (originals are kept in the index), masks are
#      data/labels/rf_<split>_<NNNN>__<category>.png, the names mask_metrics/metrics_level1 already read.
#   3. Faces are counted with MediaPipe (independent of our Haar detector, so Haar misses count as L1 failures):
#        level1 = exactly 1 face + a labeled top + no dress      level2 = exactly 1 face
#   4. data/color_labels.csv: one row per labeled garment of a random, category-balanced subset, with the color
#      columns blank, to fill in by hand (COLOR_NAMES only). Never overwritten once it exists.
# Only some garments in each image are labeled, so metrics score labeled garments only.

from __future__ import annotations

import argparse
import json
import random
import shutil
import sys
from collections import defaultdict
from pathlib import Path
from typing import Callable, Optional

import cv2
import numpy as np

from wardrobe.common import io_utils
from wardrobe.common.types import CATEGORIES, COLOR_LABEL_COLUMNS, DATASET_INDEX_COLUMNS
from wardrobe.evaluation.labels import polygons_per_category, rasterize

REPO_ROOT = Path(__file__).resolve().parents[1]

CLASS_MAP = {"shirt": "top", "jacket": "top", "pants": "bottom", "dress": "dress"}
SPLITS = ("train", "valid", "test")


# ------------------------------------------------------------------ COCO -> our categories

def remap_coco(coco: dict, class_map: dict[str, str] = CLASS_MAP) -> dict:
    """Copy of a COCO dict whose categories are top/bottom/dress. Unmapped classes with no annotations
    (Roboflow's parent class) are dropped; an unmapped class that IS used is an error."""
    used = {a["category_id"] for a in coco["annotations"]}
    new_ids = {}
    for c in coco["categories"]:
        name = class_map.get(c["name"].strip().lower())
        if name is None:
            if c["id"] in used:
                raise ValueError(f"class '{c['name']}' is used but has no mapping in CLASS_MAP")
            continue
        new_ids[c["id"]] = CATEGORIES.index(name)
    categories = [{"id": i, "name": n} for i, n in enumerate(CATEGORIES)]
    annotations = [{**a, "category_id": new_ids[a["category_id"]]} for a in coco["annotations"]]
    return {"images": coco["images"], "categories": categories, "annotations": annotations}


# ------------------------------------------------------------------ faces

def mediapipe_face_counter() -> Callable[[np.ndarray], list[tuple[int, int, int, int]]]:
    """Return a function: BGR image -> list of face boxes (x, y, w, h) from MediaPipe's full-range detector."""
    import mediapipe as mp
    detector = mp.solutions.face_detection.FaceDetection(model_selection=1, min_detection_confidence=0.6)

    def faces(image: np.ndarray):
        h, w = image.shape[:2]
        result = detector.process(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        boxes = []
        for d in result.detections or []:
            b = d.location_data.relative_bounding_box
            boxes.append((int(b.xmin * w), int(b.ymin * h), int(b.width * w), int(b.height * h)))
        return boxes
    return faces


# ------------------------------------------------------------------ import

def import_split(split_dir: Path, split: str, raw_dir: Path, labels_dir: Path,
                 count_faces: Callable, start_index: int = 1) -> list[dict]:
    """Import one split folder (images + _annotations.coco.json). Returns its index rows."""
    coco = remap_coco(json.loads((split_dir / "_annotations.coco.json").read_text()))
    groups = polygons_per_category(coco)                      # {(file_name, category): {...}}
    by_file: dict[str, dict[str, dict]] = defaultdict(dict)
    for (file_name, category), g in groups.items():
        by_file[file_name][category] = g

    rows = []
    for i, img in enumerate(sorted(coco["images"], key=lambda im: im["file_name"]), start=start_index):
        file_name = img["file_name"]
        stem = f"rf_{split}_{i:04d}"
        image = io_utils.load_image(split_dir / file_name)
        if image.shape[:2] != (img["height"], img["width"]):
            raise ValueError(f"{file_name}: image is {image.shape[:2]}, annotations say {(img['height'], img['width'])}")
        raw_dir.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(split_dir / file_name, raw_dir / f"{stem}.jpg")   # exact bytes, no re-encoding

        cats = sorted(by_file.get(file_name, {}))
        for cat in cats:
            g = by_file[file_name][cat]
            io_utils.save_mask(labels_dir / f"{stem}__{cat}.png", rasterize(g["polygons"], g["height"], g["width"]))

        faces = count_faces(image)
        face = faces[0] if len(faces) == 1 else ("", "", "", "")
        one_face = len(faces) == 1
        rows.append({
            "image": f"{stem}.jpg", "split": split, "source_file": file_name, "categories": ";".join(cats),
            "n_faces": len(faces), "face_x": face[0], "face_y": face[1], "face_w": face[2], "face_h": face[3],
            "level1": int(one_face and "top" in cats and "dress" not in cats),
            "level2": int(one_face and bool(cats)),
        })
    return rows


def color_subset(rows: list[dict], n: int, seed: int = 0) -> list[dict]:
    """Category-balanced random pick of n test-set images -> one blank color row per labeled garment."""
    pool = [r for r in rows if r["level2"]]
    by_combo = defaultdict(list)
    for r in pool:
        by_combo[r["categories"]].append(r)
    rng = random.Random(seed)
    for group in by_combo.values():
        rng.shuffle(group)
    picked = []
    while len(picked) < min(n, len(pool)):                 # round-robin over combos (top, bottom;top, dress, ...)
        for combo in sorted(by_combo):
            if by_combo[combo] and len(picked) < n:
                picked.append(by_combo[combo].pop())
    picked.sort(key=lambda r: r["image"])
    return [{"image": r["image"], "category": c, "color": "", "color_2": ""}
            for r in picked for c in r["categories"].split(";")]


def main(argv: Optional[list[str]] = None, count_faces: Optional[Callable] = None) -> list[dict]:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--src", default="data/roboflow")
    p.add_argument("--raw", default="data/raw")
    p.add_argument("--labels", default="data/labels")
    p.add_argument("--index", default="data/dataset_index.csv")
    p.add_argument("--colors", default="data/color_labels.csv")
    p.add_argument("--color-subset", type=int, default=40, help="images to put in the color-tagging sheet")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)
    path = lambda s: Path(s) if Path(s).is_absolute() else REPO_ROOT / s     # noqa: E731

    src = path(args.src)
    splits = [s for s in SPLITS if (src / s / "_annotations.coco.json").exists()]
    if not splits:
        sys.exit(f"No Roboflow COCO export in {src}. Run scripts/download_dataset.py first.")
    count_faces = count_faces or mediapipe_face_counter()

    rows = []
    for split in splits:
        print(f"[import] {split} ...", flush=True)
        rows += import_split(src / split, split, path(args.raw), path(args.labels), count_faces)
    io_utils.write_rows(path(args.index), rows, DATASET_INDEX_COLUMNS)

    colors_path = path(args.colors)
    if colors_path.exists():
        print(f"[keep ] {args.colors} already exists (holds hand-tagged colors), not overwritten")
    else:
        io_utils.write_rows(colors_path, color_subset(rows, args.color_subset, args.seed), COLOR_LABEL_COLUMNS)
        print(f"[write] {args.colors}: fill in color (and color_2 for patterned items) using COLOR_NAMES")

    n1, n2 = sum(r["level1"] for r in rows), sum(r["level2"] for r in rows)
    print(f"[done ] {len(rows)} images -> {args.raw}, masks -> {args.labels}, index -> {args.index}")
    print(f"        Level 1 test set: {n1} images | Level 2 test set: {n2} images")
    return rows


if __name__ == "__main__":
    main()
