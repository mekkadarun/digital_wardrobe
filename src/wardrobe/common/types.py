"""Shared data contracts: the only types passed between modules. Change only via a PR approved by all 4."""
# Owner: All (no solo edits; changes need all 3)
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, Optional

if TYPE_CHECKING:
    import numpy as np

# ---- Conventions (everyone follows these) ----
# image:  np.ndarray uint8 (H, W, 3), BGR channel order (OpenCV default)
# mask:   np.ndarray bool (H, W), same H, W as its image
# coords: pixels, origin top-left, always (x, y) order
# pose:   MediaPipe 33-landmark order, np.ndarray float (33, 3) = x_px, y_px, visibility [0..1]
#         "left" = the person's left (appears on the image right when facing the camera)

# ---- Vocabularies (garment_log.csv and code must use exactly these strings) ----
Category = Literal["top", "bottom", "dress"]
CATEGORIES = ("top", "bottom", "dress")
COLOR_NAMES = ("black", "white", "gray", "red", "orange", "yellow", "green",
               "blue", "navy", "purple", "pink", "brown", "beige")
SETTINGS = ("indoor", "outdoor", "dim", "busy", "sitting", "turned", "far")
PEOPLE = ("arun", "avery", "chloe")

# Photo file names: <person>_<garments>_<setting>_<NN>.jpg, garments = every visible garment joined by "-"
#   e.g. arun_g02-g05_outdoor_03.jpg (top g02 + pants g05), chloe_g07_indoor_01.jpg (dress g07)
FILENAME_PATTERN = r"^(?P<person>[a-z]+)_(?P<garments>g\d{2}(?:-g\d{2})*)_(?P<setting>[a-z]+)_(?P<index>\d{2})\.jpg$"

# ---- CSV columns (pipelines write these, evaluation reads these) ----
GARMENT_LOG_COLUMNS = ("person", "garment_id", "category", "color", "color_2", "description")
#   color_2: second color for patterned garments (blank if solid)
REVIEW_COLUMNS = ("photo", "level", "garment_index", "reviewer", "passed", "note")   # 2 reviewers per photo
L1_PRED_COLUMNS = ("photo", "found", "color_1", "color_2", "color_3")
L2_PRED_COLUMNS = ("photo", "garment_index", "category", "color_1", "color_2", "color_3")

# Public dataset (scripts/import_dataset.py writes these)
DATASET_INDEX_COLUMNS = ("image", "split", "source_file", "categories", "n_faces",
                         "face_x", "face_y", "face_w", "face_h", "level1", "level2")
#   categories: labeled garments joined by ";" (e.g. "bottom;top"); face_*: MediaPipe reference face box (blank if != 1 face)
#   level1/level2: 1 if the image is in that level's test set
COLOR_LABEL_COLUMNS = ("image", "category", "color", "color_2")
#   hand-tagged color ground truth for the color subset; color/color_2 from COLOR_NAMES (color_2 blank if solid)

# Hand-labeled masks (objective eval subset): data/labels/<photo_stem>__<category>.png, 0/255 PNG
LABEL_MASK_PATTERN = r"^(?P<stem>.+)__(?P<category>top|bottom|dress)\.png$"


@dataclass
class BBox:
    """Axis-aligned box in pixels."""
    x: int
    y: int
    w: int
    h: int


@dataclass
class Pose:
    """One person's skeleton."""
    keypoints: "np.ndarray"          # (33, 3) see conventions


@dataclass
class PointPrompts:
    """SAM point prompts for one garment region."""
    points: "np.ndarray"             # (N, 2) int, (x, y)
    labels: "np.ndarray"             # (N,) int, 1 = positive, 0 = negative
    region: Literal["upper", "lower"]


@dataclass
class Garment:
    """One extracted garment (output of L1 and L2)."""
    mask: "np.ndarray"               # bool (H, W) in source image coords
    cutout: "np.ndarray"             # BGR image, garment on white, cropped to mask bbox
    category: Category               # always "top" in L1
    colors: list[str]                # 1-3 names from COLOR_NAMES, most dominant first
    color_fractions: list[float]     # share of garment pixels for each color
    color_lab: list[tuple[float, float, float]]   # white-balanced LAB centroid per color
    source: str                      # source photo file name


@dataclass
class Level1Result:
    face: Optional[BBox]
    torso: Optional[BBox]
    garment: Optional[Garment]       # None if extraction failed

