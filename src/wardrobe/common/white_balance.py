"""White balance correction so lighting doesn't shift color names (run before color.py)."""
# Owner: Avery
# In:   image
# Out:  corrected image (same shape)
# Mock: tests/fixtures/person_tinted.png -> should look like person.png (background near (140,170,150) BGR)

# Usage:  out = white_balance(img)                                    # gray-world
#         out = white_balance(img, method=cfg["level1"]["white_balance"])   # "none" | "gray_world"
#         out = white_balance(img, mask=person_mask)                  # estimate the cast from masked pixels only
#
# Gray-world assumes the average scene color is neutral gray, so each channel is scaled
# until its mean equals the overall mean. Pixels that are nearly black or blown out are
# ignored when estimating the cast, because they carry no reliable color information.

from __future__ import annotations

import numpy as np

METHODS = ("none", "gray_world")

_LOW, _HIGH = 10, 245          # ignore near-black / near-white pixels when estimating the cast
_MAX_GAIN = 3.0                # never amplify one channel more than this (avoids wild corrections)


def gray_world(image: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
    """Gray-world white balance. image: uint8 (H, W, 3) BGR -> uint8 (H, W, 3) BGR.

    mask (optional, bool (H, W)): only these pixels are used to estimate the color cast.
    The gains are still applied to the whole image.
    """
    img = np.asarray(image)
    if img.ndim != 3 or img.shape[2] != 3:
        raise ValueError(f"expected (H, W, 3) image, got {img.shape}")

    pix = img.astype(np.float64)
    valid = np.ones(img.shape[:2], dtype=bool) if mask is None else (np.asarray(mask) > 0)
    # drop clipped pixels unless that would leave almost nothing to estimate from
    not_clipped = np.all((img > _LOW) & (img < _HIGH), axis=2)
    if (valid & not_clipped).sum() >= 0.01 * valid.size:
        valid &= not_clipped
    if not valid.any():
        return img.copy()

    means = pix[valid].mean(axis=0)               # per-channel mean (B, G, R)
    if np.any(means <= 0):
        return img.copy()

    gains = np.clip(means.mean() / means, 1.0 / _MAX_GAIN, _MAX_GAIN)
    return np.clip(pix * gains, 0, 255).round().astype(np.uint8)


def white_balance(image: np.ndarray, method: str = "gray_world",
                  mask: np.ndarray | None = None) -> np.ndarray:
    """Apply the configured white balance. method: "none" returns an unchanged copy
    (used to report color accuracy with and without correction)."""
    if method in (None, "none"):
        return np.asarray(image).copy()
    if method == "gray_world":
        return gray_world(image, mask)
    raise ValueError(f"unknown white balance method {method!r}, expected one of {METHODS}")
