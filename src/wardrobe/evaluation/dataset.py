"""Read the garment log and parse file names like arun_g02-g05_outdoor_03.jpg."""
# Owner: Chloe
# In:   data/ folder
# Out:  table of one row per (photo, garment): person, garment_id, setting, category, color, color_2
# Mock: tests/fixtures/sample_filenames.txt + garment_log_example.csv
#
# "Table" = list of plain dicts (the same shape io_utils.read_rows/write_rows use),
# so no new types leave this module. Each row also has "photo" so rows can be
# grouped by photo and joined to the prediction / review CSVs.
# Problems are collected and raised together, so one run shows every bad name/row.

from __future__ import annotations

import re
from collections import Counter
from pathlib import Path
from typing import Iterable, Union

from wardrobe.common import io_utils
from wardrobe.common.types import (
    CATEGORIES,
    COLOR_NAMES,
    FILENAME_PATTERN,
    GARMENT_LOG_COLUMNS,
    LABEL_MASK_PATTERN,
    PEOPLE,
    SETTINGS,
)

PathLike = Union[str, Path]

TABLE_COLUMNS = ("photo", "person", "garment_id", "setting", "category", "color", "color_2")

_FILENAME_RE = re.compile(FILENAME_PATTERN)
_LABEL_RE = re.compile(LABEL_MASK_PATTERN)


# ------------------------------------------- TODO 1: parse file names

def parse_filename(name: str) -> dict:
    """Split '<person>_<garments>_<setting>_<NN>.jpg' into its parts.

    Returns {"person", "garment_ids", "setting", "index"}; raises ValueError.
    """
    m = _FILENAME_RE.match(name)
    if m is None:
        raise ValueError(f"{name}: doesn't match <person>_<gNN-gNN>_<setting>_<NN>.jpg")
    if m["person"] not in PEOPLE:
        raise ValueError(f"{name}: unknown person '{m['person']}'")
    if m["setting"] not in SETTINGS:
        raise ValueError(f"{name}: unknown setting '{m['setting']}'")
    return {
        "person": m["person"],
        "garment_ids": m["garments"].split("-"),
        "setting": m["setting"],
        "index": int(m["index"]),
    }


def load_filenames(txt_path: PathLike) -> list[str]:
    """Read file names from a .txt (one per line; blanks and # lines skipped)."""
    lines = Path(txt_path).read_text(encoding="utf-8").splitlines()
    return [ln.strip() for ln in lines if ln.strip() and not ln.startswith("#")]


# --------------------------------------- TODO 2: join with garment log

def load_garment_log(path: PathLike) -> dict[tuple[str, str], dict[str, str]]:
    """Load garment_log.csv as {(person, garment_id): row}, checking every value.

    Garment IDs are per person (everyone has a g01), so the key includes the person.
    """
    rows = io_utils.read_rows(path, GARMENT_LOG_COLUMNS)
    log: dict[tuple[str, str], dict[str, str]] = {}
    errors = []
    for line, raw in enumerate(rows, start=2):          # line 1 is the header
        row = {k: v.strip() for k, v in raw.items()}
        gid = row["garment_id"]
        key = (row["person"], gid)
        problems = []
        if not re.fullmatch(r"g\d{2}", gid):
            problems.append(f"bad garment_id '{gid}'")
        elif key in log:
            problems.append(f"duplicate garment_id '{gid}' for {row['person']}")
        if row["person"] not in PEOPLE:
            problems.append(f"unknown person '{row['person']}'")
        if row["category"] not in CATEGORIES:
            problems.append(f"unknown category '{row['category']}'")
        if row["color"] not in COLOR_NAMES:
            problems.append(f"bad color '{row['color']}'")
        if row["color_2"] and row["color_2"] not in COLOR_NAMES:
            problems.append(f"bad color_2 '{row['color_2']}'")
        if problems:
            errors.append(f"line {line}: " + "; ".join(problems))
        else:
            log[key] = row
    if errors:
        raise ValueError(f"{Path(path).name} has errors:\n  " + "\n  ".join(errors))
    return log


def build_table(photos: Union[PathLike, Iterable[str]], garment_log_path: PathLike) -> list[dict]:
    """One row per (photo, garment), columns = TABLE_COLUMNS.

    `photos` is a folder of .jpg files or a list of file names
    (e.g. load_filenames("tests/fixtures/sample_filenames.txt")).
    "person" is who is in the photo (from the file name).
    """
    if isinstance(photos, (str, Path)) and Path(photos).is_dir():
        names = [p.name for p in io_utils.list_photos(photos)]
    else:
        names = list(photos)

    log = load_garment_log(garment_log_path)
    table, errors = [], []
    for name in names:
        try:
            info = parse_filename(name)
        except ValueError as e:
            errors.append(str(e))
            continue
        person = info["person"]
        missing = [g for g in info["garment_ids"] if (person, g) not in log]
        if missing:
            errors.append(f"{name}: garments not in {person}'s garment log: {missing}")
            continue
        for gid in info["garment_ids"]:
            g = log[(person, gid)]
            table.append({
                "photo": name,
                "person": info["person"],
                "garment_id": gid,
                "setting": info["setting"],
                "category": g["category"],
                "color": g["color"],
                "color_2": g["color_2"],
            })
    if errors:
        raise ValueError("Dataset problems:\n  " + "\n  ".join(errors))
    return table


# ------------------------------------------------------- TODO 3: subsets

def l1_rows(table: list[dict]) -> list[dict]:
    """L1 subset: the top in each photo that has a top and no dress."""
    dress_photos = {r["photo"] for r in table if r["category"] == "dress"}
    return [r for r in table if r["category"] == "top" and r["photo"] not in dress_photos]


def labeled_rows(table: list[dict], labels_dir: PathLike = "data/labels") -> list[dict]:
    """Rows that have a hand-labeled mask data/labels/<stem>__<category>.png."""
    labeled = set()
    for p in Path(labels_dir).glob("*.png"):
        m = _LABEL_RE.match(p.name)
        if m:
            labeled.add((m["stem"], m["category"]))
    return [r for r in table if (Path(r["photo"]).stem, r["category"]) in labeled]


def person_rows(table: list[dict], person: str) -> list[dict]:
    """Rows for one person's photos."""
    if person not in PEOPLE:
        raise ValueError(f"unknown person '{person}', expected one of {PEOPLE}")
    return [r for r in table if r["person"] == person]


def photos_in(rows: list[dict]) -> list[str]:
    """Unique photo names in a table or subset, sorted."""
    return sorted({r["photo"] for r in rows})


def summarize(table: list[dict]) -> dict[str, Counter]:
    """Counts for the report: photos per person / setting, garments per category."""
    photos = {r["photo"]: r for r in table}             # one row per photo
    return {
        "photos_per_person": Counter(r["person"] for r in photos.values()),
        "photos_per_setting": Counter(r["setting"] for r in photos.values()),
        "garments_per_category": Counter(r["category"] for r in table),
    }
