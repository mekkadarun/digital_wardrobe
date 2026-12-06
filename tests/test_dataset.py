"""Tests for wardrobe.evaluation.dataset (owner: Chloe; per-person ID tests added by Arun). Uses only tests/fixtures."""
from pathlib import Path

import pytest

from wardrobe.evaluation import dataset

FIX = Path(__file__).parent / "fixtures"
LOG = FIX / "garment_log_example.csv"


def good_names():
    return [n for n in dataset.load_filenames(FIX / "sample_filenames.txt") if n != "bad-name.jpg"]


def test_parse_filename():
    assert dataset.parse_filename("arun_g02-g05_outdoor_03.jpg") == {
        "person": "arun", "garment_ids": ["g02", "g05"], "setting": "outdoor", "index": 3}
    for bad in ("bad-name.jpg", "bob_g01_indoor_01.jpg", "arun_g01_beach_01.jpg"):
        with pytest.raises(ValueError):
            dataset.parse_filename(bad)


def test_garment_ids_are_per_person():
    log = dataset.load_garment_log(LOG)           # arun g01 and chloe g01 both exist
    assert log[("arun", "g01")]["category"] == "top"
    assert log[("chloe", "g01")]["category"] == "dress"


def test_duplicate_id_for_same_person_is_an_error(tmp_path):
    p = tmp_path / "log.csv"
    p.write_text(LOG.read_text() + "arun,g01,top,blue,,second arun g01\n")
    with pytest.raises(ValueError, match="duplicate garment_id 'g01' for arun"):
        dataset.load_garment_log(p)


def test_build_table_uses_the_photos_owner():
    table = dataset.build_table(good_names(), LOG)
    rows = {(r["photo"], r["garment_id"]): r for r in table}
    assert rows[("arun_g01_indoor_01.jpg", "g01")]["category"] == "top"        # arun's g01, not chloe's
    assert rows[("arun_g01-g04_indoor_03.jpg", "g04")]["person"] == "arun"
    assert rows[("chloe_g03-g05-g09_busy_01.jpg", "g05")]["color"] == "black"
    assert len([r for r in table if r["photo"] == "chloe_g03-g05-g09_busy_01.jpg"]) == 3


def test_garment_from_someone_elses_log_is_an_error():
    with pytest.raises(ValueError, match="not in avery's garment log"):
        dataset.build_table(["avery_g01_indoor_01.jpg"], LOG)                 # g01 exists, but not for avery


def test_bad_name_is_reported():
    with pytest.raises(ValueError, match="bad-name.jpg"):
        dataset.build_table(dataset.load_filenames(FIX / "sample_filenames.txt"), LOG)


def test_l1_rows_are_tops_without_a_dress():
    rows = dataset.l1_rows(dataset.build_table(good_names(), LOG))
    assert rows and all(r["category"] == "top" for r in rows)
