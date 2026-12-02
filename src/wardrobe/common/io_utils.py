"""Read and write images, masks, CSVs, and cutouts."""
# Owner: Chloe
# In:   file paths
# Out:  image / mask (see types.py conventions)
#
# Conventions (from types.py):
#   image  = np.ndarray, uint8, shape (H, W, 3), BGR (OpenCV order)
#   mask   = np.ndarray, bool,  shape (H, W), same H, W as its image
#   mask on disk = single-channel PNG, 0 = background, 255 = garment
#   cutout = BGR image, garment on white, cropped to mask bbox (Garment.cutout)

from __future__ import annotations

import csv
from pathlib import Path
from typing import Iterable, Mapping, Sequence, Union

import cv2
import numpy as np

PathLike = Union[str, Path]

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


# ---------------------------------------------------------------- images

def load_image(path: PathLike) -> np.ndarray:
    """Load a color image as BGR uint8 (H, W, 3).

    cv2.IMREAD_COLOR also applies the phone's EXIF rotation, so portrait
    photos come out upright.
    """
    path = Path(path)
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    return image


def save_image(path: PathLike, image: np.ndarray) -> None:
    """Save a BGR (or grayscale / BGRA) image. Creates parent folders."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), image):
        raise IOError(f"Could not write image: {path}")


# ----------------------------------------------------------------- masks

def load_mask(path: PathLike) -> np.ndarray:
    """Load a 0/255 PNG mask as a bool array (H, W)."""
    path = Path(path)
    raw = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if raw is None:
        raise FileNotFoundError(f"Could not read mask: {path}")
    return raw > 127  # threshold so slightly-off values still work


def save_mask(path: PathLike, mask: np.ndarray) -> None:
    """Save a bool mask (H, W) as a 0/255 PNG."""
    path = Path(path)
    if path.suffix.lower() != ".png":
        raise ValueError(f"Masks must be saved as .png (lossless): {path}")
    mask = np.asarray(mask, dtype=bool)
    if mask.ndim != 2:
        raise ValueError(f"Mask must be 2D (H, W), got shape {mask.shape}")
    save_image(path, mask.astype(np.uint8) * 255)


# --------------------------------------------------------------- folders

def list_photos(folder: PathLike, recursive: bool = False) -> list[Path]:
    """Return sorted image paths in a folder (sorted = same order every run)."""
    folder = Path(folder)
    if not folder.is_dir():
        raise NotADirectoryError(f"Not a folder: {folder}")
    pattern = "**/*" if recursive else "*"
    return sorted(
        p for p in folder.glob(pattern)
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )


# ------------------------------------------------------------------- CSVs

def write_rows(
    path: PathLike,
    rows: Iterable[Mapping[str, object]],
    columns: Sequence[str],
) -> None:
    """Write dict rows to a CSV with a fixed column order.

    Pass one of the *_COLUMNS lists from types.py as `columns`.
    Raises if a row is missing a column or has an extra one, so typos
    show up immediately instead of as blank cells.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = list(columns)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns, extrasaction="raise")
        writer.writeheader()
        for i, row in enumerate(rows):
            missing = [c for c in columns if c not in row]
            if missing:
                raise KeyError(f"Row {i} is missing columns: {missing}")
            writer.writerow(row)


def read_rows(
    path: PathLike, columns: Sequence[str] | None = None
) -> list[dict[str, str]]:
    """Read a CSV into a list of dicts (all values come back as strings).

    Pass a *_COLUMNS tuple as `columns` to fail fast if the header is wrong.
    Note: bool columns (found, passed, is_owner) are 1/0 in the fixtures and
    blanks come back as "", so convert where you use them
    (metrics_level1.as_bool handles 1/0 and True/False).
    """
    path = Path(path)
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if columns is not None and tuple(reader.fieldnames or ()) != tuple(columns):
            raise ValueError(
                f"{path.name} header {reader.fieldnames} != expected {list(columns)}"
            )
        return list(reader)


# ---------------------------------------------------------------- cutouts

def save_cutout(path: PathLike, cutout: np.ndarray) -> None:
    """Save a Garment.cutout (BGR, garment on white) as a PNG.

    PNG, not JPG: JPG compression smears the garment's edge colors into the
    white background, which skews color and L3 descriptors.
    """
    path = Path(path)
    if path.suffix.lower() != ".png":
        raise ValueError(f"Cutouts must be saved as .png (lossless): {path}")
    if cutout.dtype != np.uint8 or cutout.ndim != 3 or cutout.shape[2] != 3:
        raise ValueError(
            f"Cutout must be uint8 BGR (H, W, 3), got {cutout.dtype} {cutout.shape}"
        )
    save_image(path, cutout)


def load_cutout(path: PathLike) -> np.ndarray:
    """Load a cutout PNG as BGR uint8 (H, W, 3)."""
    return load_image(path)
