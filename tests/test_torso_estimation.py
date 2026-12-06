"""Tests for wardrobe.level1.torso_estimation (owner: Arun). Uses only tests/fixtures."""
import json
from pathlib import Path

from wardrobe.common.types import BBox
from wardrobe.level1.torso_estimation import estimate_torso

FIX = Path(__file__).parent / "fixtures"


def box(name):
    d = json.loads((FIX / name).read_text())
    return BBox(d["x"], d["y"], d["w"], d["h"])


def test_fixture_face_gives_fixture_torso():
    assert estimate_torso(box("face_box.json"), (640, 480)) == box("torso_box.json")


def test_starts_at_chin_and_is_centered():
    t = estimate_torso(BBox(100, 50, 40, 60), (1000, 1000), width_faces=2.0, height_faces=4.0)
    assert t == BBox(80, 110, 80, 240)


def test_clipped_to_image():
    t = estimate_torso(BBox(5, 300, 40, 60), (400, 200))          # near the left and bottom edges
    assert t.x == 0 and t.y == 360 and t.y + t.h == 400 and t.x + t.w <= 200


def test_face_at_bottom_edge_gives_none():
    assert estimate_torso(BBox(50, 340, 40, 60), (400, 200)) is None
