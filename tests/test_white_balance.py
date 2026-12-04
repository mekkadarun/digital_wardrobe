"""Tests for white_balance.py (owner: Avery). Uses only tests/fixtures, no other module needed."""

from pathlib import Path

import cv2
import numpy as np
import pytest

from wardrobe.common.white_balance import gray_world, white_balance

FIX = Path(__file__).parent / "fixtures"


def _load(name):
    img = cv2.imread(str(FIX / name))
    assert img is not None, f"missing fixture {name}"
    return img


def _cast(img):
    """How far the channel means are from each other (0 = perfectly neutral)."""
    m = img.reshape(-1, 3).astype(float).mean(0)
    return m.max() - m.min()


def test_output_shape_and_dtype():
    img = _load("person_tinted.png")
    out = gray_world(img)
    assert out.shape == img.shape and out.dtype == np.uint8


def test_tinted_fixture_loses_its_cast():
    tinted = _load("person_tinted.png")
    out = gray_world(tinted)
    assert _cast(out) < 0.4 * _cast(tinted)


def test_tinted_is_closer_to_person_than_before():
    person, tinted = _load("person.png"), _load("person_tinted.png")
    before = np.abs(tinted.astype(float) - person).mean()
    after = np.abs(gray_world(tinted).astype(float) - person).mean()
    assert after < before


def test_background_close_to_expected():
    """Mock note: corrected background should be near (140, 170, 150) BGR."""
    out = gray_world(_load("person_tinted.png"))
    bg = out[:20, :20].reshape(-1, 3).mean(0)
    assert np.abs(bg - np.array([140, 170, 150])).max() < 35


def test_neutral_image_is_unchanged():
    img = np.full((50, 50, 3), 120, np.uint8)
    assert np.array_equal(gray_world(img), img)


def test_synthetic_cast_is_removed():
    gray = np.full((60, 60, 3), 128.0)
    tinted = np.clip(gray * np.array([0.7, 1.0, 1.3]), 0, 255).astype(np.uint8)   # BGR cast
    out = gray_world(tinted)
    assert _cast(out) <= 1.5


def test_mask_limits_estimation_but_not_application():
    img = np.zeros((40, 40, 3), np.uint8)
    img[:, :20] = (100, 128, 156)                # tinted half
    img[:, 20:] = (200, 50, 50)                  # very different half, to be ignored
    mask = np.zeros((40, 40), bool)
    mask[:, :20] = True
    out = gray_world(img, mask)
    assert _cast(out[:, :20]) <= 1.5
    assert not np.array_equal(out[:, 20:], img[:, 20:])


def test_does_not_modify_input():
    img = _load("person_tinted.png")
    before = img.copy()
    gray_world(img)
    assert np.array_equal(img, before)


def test_method_none_returns_copy():
    img = _load("person_tinted.png")
    out = white_balance(img, "none")
    assert np.array_equal(out, img) and out is not img


def test_dispatch_gray_world_matches():
    img = _load("person_tinted.png")
    assert np.array_equal(white_balance(img, "gray_world"), gray_world(img))


def test_unknown_method_raises():
    with pytest.raises(ValueError):
        white_balance(_load("person.png"), "retinex")


def test_bad_shape_raises():
    with pytest.raises(ValueError):
        gray_world(np.zeros((10, 10), np.uint8))
