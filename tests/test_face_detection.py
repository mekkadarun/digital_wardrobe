"""Tests for wardrobe.level1.face_detection (owner: Arun).
Haar can't see the drawn fixture face, so the real-face test uses the dataset if it's been imported (skipped otherwise)."""
import csv
from pathlib import Path

import numpy as np
import pytest

from wardrobe.common.io_utils import load_image
from wardrobe.common.types import BBox
from wardrobe.common.types import BBox
from wardrobe.level1.face_detection import detect_face, detect_faces, pick_face

ROOT = Path(__file__).resolve().parents[1]
FIX = Path(__file__).parent / "fixtures"
INDEX = ROOT / "data" / "dataset_index.csv"


def test_blank_image_has_no_face():
    assert detect_face(np.full((480, 640, 3), 200, np.uint8)) is None


def test_pick_face_ignores_low_detections():
    hand = BBox(100, 500, 80, 80)          # largest, but low in the image (a hand / fabric pattern)
    head = BBox(110, 60, 50, 50)
    assert pick_face([hand, head], image_height=800) == head
    assert pick_face([hand], image_height=800) is None
    assert pick_face([], image_height=800) is None


def test_finds_real_faces_near_mediapipe_reference():
    if not INDEX.exists():
        pytest.skip("dataset not imported (run scripts/import_dataset.py)")
    with open(INDEX, newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["level1"] == "1"][:20]
    rows = [r for r in rows if (ROOT / "data" / "raw" / r["image"]).exists()]
    if not rows:
        pytest.skip("dataset images missing")
    hits = 0
    for r in rows:
        face = detect_face(load_image(ROOT / "data" / "raw" / r["image"]))
        if face is None:
            continue
        ref_cx = int(r["face_x"]) + int(r["face_w"]) / 2
        ref_cy = int(r["face_y"]) + int(r["face_h"]) / 2
        hits += (face.x <= ref_cx <= face.x + face.w) and (face.y <= ref_cy <= face.y + face.h)
    assert hits >= 0.6 * len(rows)          # Haar is weaker than MediaPipe, but should get most frontal faces
