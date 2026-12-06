"""Tests for scripts/import_dataset.py (owner: Arun). Builds a tiny fake Roboflow export; no dataset or MediaPipe needed."""
import importlib.util
import json
import shutil
from pathlib import Path

import pytest

from wardrobe.common import io_utils
from wardrobe.common.types import COLOR_LABEL_COLUMNS, DATASET_INDEX_COLUMNS

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("import_dataset", ROOT / "scripts" / "import_dataset.py")
imp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(imp)

FIX = Path(__file__).parent / "fixtures"


def rect(x0, y0, x1, y1):
    return [[x0, y0, x1, y0, x1, y1, x0, y1]]


def fake_export(tmp_path):
    """3 images: shirt+jacket+pants (1 face), dress (1 face), pants only (no face). 480x640 like person.png."""
    split = tmp_path / "roboflow" / "train"
    split.mkdir(parents=True)
    for name in ("a.jpg", "b.jpg", "c.jpg"):
        shutil.copy(FIX / "person.png", split / name)        # cv2 reads by content, the extension doesn't matter
    coco = {
        "categories": [{"id": 0, "name": "Parent_Project"}, {"id": 1, "name": "dress"}, {"id": 2, "name": "jacket"},
                       {"id": 3, "name": "pants"}, {"id": 4, "name": "shirt"}],
        "images": [{"id": i, "file_name": n, "height": 640, "width": 480} for i, n in enumerate(("a.jpg", "b.jpg", "c.jpg"))],
        "annotations": [
            {"id": 1, "image_id": 0, "category_id": 4, "segmentation": rect(150, 170, 330, 300)},   # shirt
            {"id": 2, "image_id": 0, "category_id": 2, "segmentation": rect(140, 290, 340, 370)},   # jacket -> same top
            {"id": 3, "image_id": 0, "category_id": 3, "segmentation": rect(170, 370, 310, 610)},   # pants
            {"id": 4, "image_id": 1, "category_id": 1, "segmentation": rect(150, 170, 330, 500)},   # dress
            {"id": 5, "image_id": 2, "category_id": 3, "segmentation": rect(170, 370, 310, 610)},   # pants, no face
        ],
    }
    (split / "_annotations.coco.json").write_text(json.dumps(coco))
    return tmp_path


def fake_faces(image):
    return [(205, 65, 70, 90)]       # one face everywhere ...


def run(tmp_path, faces=fake_faces, extra=()):
    args = ["--src", str(tmp_path / "roboflow"), "--raw", str(tmp_path / "raw"), "--labels", str(tmp_path / "labels"),
            "--index", str(tmp_path / "index.csv"), "--colors", str(tmp_path / "colors.csv"), *extra]
    return imp.main(args, count_faces=faces)


def test_remap_drops_parent_and_merges_top():
    out =imp.remap_coco({"categories": [{"id": 0, "name": "P"}, {"id": 4, "name": "shirt"}, {"id": 2, "name": "jacket"}],
                          "images": [], "annotations": [{"id": 1, "image_id": 0, "category_id": 4},
                                                        {"id": 2, "image_id": 0, "category_id": 2}]})
    assert [c["name"] for c in out["categories"]] == ["top", "bottom", "dress"]
    assert {a["category_id"] for a in out["annotations"]} == {0}          # shirt and jacket both -> top


def test_unmapped_class_in_use_is_an_error():
    with pytest.raises(ValueError, match="no mapping"):
        imp.remap_coco({"categories": [{"id": 1, "name": "hat"}], "images": [],
                        "annotations": [{"id": 1, "image_id": 0, "category_id": 1}]})


def test_import_writes_images_masks_and_index(tmp_path):
    fake_export(tmp_path)
    no_face_for_c = lambda img, calls=iter([1, 1, 0]): [(205, 65, 70, 90)] * next(calls)   # noqa: E731
    rows = run(tmp_path, faces=no_face_for_c)

    assert sorted(p.name for p in (tmp_path / "raw").iterdir()) == ["rf_train_0001.jpg", "rf_train_0002.jpg", "rf_train_0003.jpg"]
    assert sorted(p.name for p in (tmp_path / "labels").iterdir()) == [
        "rf_train_0001__bottom.png", "rf_train_0001__top.png", "rf_train_0002__dress.png", "rf_train_0003__bottom.png"]

    top = io_utils.load_mask(tmp_path / "labels" / "rf_train_0001__top.png")
    assert top.shape == (640, 480) and top[200, 200] and top[330, 145]   # shirt and jacket parts are one mask

    index = io_utils.read_rows(tmp_path / "index.csv", DATASET_INDEX_COLUMNS)
    by_img = {r["image"]: r for r in index}
    a, b, c = by_img["rf_train_0001.jpg"], by_img["rf_train_0002.jpg"], by_img["rf_train_0003.jpg"]
    assert a["source_file"] == "a.jpg" and a["categories"] == "bottom;top" and a["face_w"] == "70"
    assert (a["level1"], a["level2"]) == ("1", "1")
    assert (b["level1"], b["level2"]) == ("0", "1")        # dress: Level 2 only
    assert (c["level1"], c["level2"], c["n_faces"], c["face_x"]) == ("0", "0", "0", "")   # no face: neither
    assert len(rows) == 3


def test_color_sheet_is_blank_and_never_overwritten(tmp_path):
    fake_export(tmp_path)
    run(tmp_path, extra=["--color-subset", "10"])
    sheet = io_utils.read_rows(tmp_path / "colors.csv", COLOR_LABEL_COLUMNS)
    assert {(r["image"], r["category"]) for r in sheet} == {
        ("rf_train_0001.jpg", "bottom"), ("rf_train_0001.jpg", "top"), ("rf_train_0002.jpg", "dress"),
        ("rf_train_0003.jpg", "bottom")}
    assert all(r["color"] == "" for r in sheet)

    (tmp_path / "colors.csv").write_text("image,category,color,color_2\nrf_train_0001.jpg,top,red,\n")
    run(tmp_path)                                           # second import must keep the hand-tagged sheet
    assert "red" in (tmp_path / "colors.csv").read_text()


def test_color_subset_balances_categories():
    rows = [{"image": f"i{k}.jpg", "categories": c, "level2": 1}
            for k, c in enumerate(["top"] * 20 + ["dress"] * 5 + ["bottom;top"] * 5)]
    picked = {r["image"] for r in imp.color_subset(rows, 6)}
    cats = [next(r["categories"] for r in rows if r["image"] == i) for i in picked]
    assert sorted(set(cats)) == ["bottom;top", "dress", "top"] and len(picked) == 6


def test_missing_export_exits(tmp_path):
    with pytest.raises(SystemExit):
        run(tmp_path)
