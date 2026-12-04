"""Level 1 end to end: photo in, T-shirt cutout + main color out."""
# Owner: Arun (integration)
# Level: 1
# In:   image (BGR) or image path
# Out:  Level1Result
#
# Usage:  result = run_level1(image_bgr)          # settings from config.yaml (level1 section)
#         result.garment.colors, result.garment.mask, result.garment.cutout
#
# Steps: face (Haar) -> torso box (proportions) -> GrabCut (seeded by the torso, face = background)
#        -> refinement (skin removal + morphology) -> white balance -> color names.
# Any step that fails leaves the later fields None, so failures can be counted per step.

from __future__ import annotations

from pathlib import Path
from typing import Callable, Optional, Union

import numpy as np

from wardrobe.common.color import dominant_colors
from wardrobe.common.config import load_config
from wardrobe.common.io_utils import load_image
from wardrobe.common.types import BBox, Garment, Level1Result
from wardrobe.common.white_balance import white_balance
from wardrobe.level1.face_detection import detect_face
from wardrobe.level1.grabcut_segmentation import grabcut_segment
from wardrobe.level1.refinement import refine_mask
from wardrobe.level1.torso_estimation import estimate_torso

MIN_GARMENT_FRACTION = 0.1     # a mask under 10% of the torso box is treated as "nothing found"


def make_cutout(image: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Garment on white, cropped to the mask's bounding box (Garment.cutout)."""
    ys, xs = np.nonzero(mask)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    crop = np.full((y1 - y0, x1 - x0, 3), 255, np.uint8)
    m = mask[y0:y1, x0:x1]
    crop[m] = image[y0:y1, x0:x1][m]
    return crop


def run_level1(image: Union[np.ndarray, str, Path], cfg: Optional[dict] = None, source: str = "",
               face_detector: Callable[[np.ndarray], Optional[BBox]] = detect_face) -> Level1Result:
    """Run Level 1 on one photo. face_detector can be swapped (e.g. in tests, where Haar can't see a drawn face)."""
    if not isinstance(image, np.ndarray):
        source = source or Path(image).name
        image = load_image(image)
    c = (cfg or load_config())["level1"]

    face = face_detector(image)
    if face is None:
        return Level1Result(face=None, torso=None, garment=None)
    torso = estimate_torso(face, image.shape, c["torso_width_faces"], c["torso_height_faces"])
    if torso is None:
        return Level1Result(face=face, torso=None, garment=None)

    rough = grabcut_segment(image, torso, face, iters=c["grabcut_iters"])
    mask = refine_mask(image, rough, face=face, k=c["kmeans_k"], morph_kernel=c["morph_kernel"]) if rough.any() else rough
    if mask.sum() < MIN_GARMENT_FRACTION * torso.w * torso.h:
        return Level1Result(face=face, torso=torso, garment=None)

    balanced = white_balance(image, method=c["white_balance"], mask=~mask)   # cast from non-garment pixels
    colors, fractions, labs = dominant_colors(balanced, mask, k=c["kmeans_k"], top_k=c["color_top_k"],
                                              min_fraction=c["color_min_fraction"])
    garment = Garment(mask=mask, cutout=make_cutout(image, mask), category="top", colors=colors,
                      color_fractions=fractions, color_lab=labs, source=source)
    return Level1Result(face=face, torso=torso, garment=garment)
