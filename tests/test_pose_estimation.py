"""Tests for pose_estimation.py (owner: Avery). Logic tests need no model; real-model tests skip without it."""

import json
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from wardrobe.common.config import load_config
from wardrobe.common.types import Pose

pytest.importorskip("mediapipe")
from wardrobe.level2.pose_estimation import (  # noqa: E402
    estimate_pose, landmarks_to_keypoints, load_pose_landmarker)

FIX = Path(__file__).parent / "fixtures"


def _image():
    img = cv2.imread(str(FIX / "person.png"))
    assert img is not None, "missing fixture person.png"
    return img


class FakeLandmarker:
    def __init__(self, poses):
        self.poses = poses
        self.last_image = None

    def detect(self, mp_image):
        self.last_image = mp_image
        return SimpleNamespace(pose_landmarks=self.poses)


def _lms(n=33, x=0.5, y=0.25, vis=0.9):
    return [SimpleNamespace(x=x, y=y, visibility=vis) for _ in range(n)]


# ---- logic tests (no model needed) ----

def test_landmarks_to_keypoints_scales_to_pixels():
    kp = landmarks_to_keypoints(_lms(x=0.5, y=0.25, vis=0.8), width=400, height=800)
    assert kp.shape == (33, 3)
    assert np.allclose(kp[0], [200, 200, 0.8])


def test_missing_visibility_becomes_zero():
    kp = landmarks_to_keypoints([SimpleNamespace(x=0.1, y=0.1, visibility=None)], 100, 100)
    assert kp[0, 2] == 0


def test_estimate_pose_returns_pose_in_pixels():
    img = _image()
    h, w = img.shape[:2]
    fake = FakeLandmarker([_lms(x=0.5, y=0.5)])
    pose = estimate_pose(img, landmarker=fake)
    assert isinstance(pose, Pose)
    assert pose.keypoints.shape == (33, 3)
    assert np.allclose(pose.keypoints[0, :2], [w / 2, h / 2])
    assert fake.last_image.width == w and fake.last_image.height == h


def test_no_person_returns_none():
    assert estimate_pose(_image(), landmarker=FakeLandmarker([])) is None


def test_wrong_landmark_count_returns_none():
    assert estimate_pose(_image(), landmarker=FakeLandmarker([_lms(n=10)])) is None


def test_bad_image_raises():
    with pytest.raises(ValueError):
        estimate_pose(np.zeros((10, 10), dtype=np.uint8), landmarker=FakeLandmarker([]))


def test_fixture_keypoints_follow_the_contract():
    kp = np.array(json.loads((FIX / "keypoints.json").read_text())["keypoints"], float)
    assert kp.shape == (33, 3)
    assert kp[11, 0] > kp[12, 0], "left shoulder (11) is on the image right"


# ---- real model (skipped without the .task file) ----

@pytest.fixture(scope="module")
def real_landmarker():
    model = Path(load_config()["level2"]["pose_model"])
    if not model.is_file():
        pytest.skip(f"pose model not found: {model}")
    return load_pose_landmarker()


def test_real_model_finds_fixture_person_or_none(real_landmarker):
    img = _image()
    h, w = img.shape[:2]
    pose = estimate_pose(img, landmarker=real_landmarker)
    if pose is None:
        pytest.skip("MediaPipe found no person in the synthetic fixture")
    assert pose.keypoints.shape == (33, 3)
    assert np.isfinite(pose.keypoints).all()
    assert ((pose.keypoints[:, 2] >= 0) & (pose.keypoints[:, 2] <= 1)).all()
    assert pose.keypoints[11, 0] > pose.keypoints[12, 0]
    assert -w <= pose.keypoints[:, 0].min() and pose.keypoints[:, 0].max() <= 2 * w
