"""Tests for prompt_generation.py (owner: Avery). Pure numpy: no model or dataset needed."""

import json
from pathlib import Path

import numpy as np
import pytest

from wardrobe.common.types import PointPrompts, Pose
from wardrobe.level2.prompt_generation import generate_prompts

FIX = Path(__file__).parent / "fixtures"


def _pose():
    kp = np.array(json.loads((FIX / "keypoints.json").read_text())["keypoints"], dtype=float)
    return Pose(keypoints=kp)


def _fixture(name):
    d = json.loads((FIX / name).read_text())
    return np.array(d["points"]), np.array(d["labels"])


def _by_region(prompts):
    return {p.region: p for p in prompts}


def test_returns_upper_then_lower():
    prompts = generate_prompts(_pose())
    assert [p.region for p in prompts] == ["upper", "lower"]
    for p in prompts:
        assert isinstance(p, PointPrompts)
        assert p.points.shape[1] == 2 and p.points.dtype.kind == "i"
        assert len(p.points) == len(p.labels)
        assert set(p.labels.tolist()) <= {0, 1}
        assert (p.labels == 1).any() and (p.labels == 0).any()


@pytest.mark.parametrize("region, name", [("upper", "prompts_upper.json"), ("lower", "prompts_lower.json")])
def test_close_to_reference_prompts(region, name):
    got = _by_region(generate_prompts(_pose()))[region]
    ref_pts, ref_labels = _fixture(name)
    assert sorted(got.labels.tolist()) == sorted(ref_labels.tolist())
    # every reference point has a generated point of the same label within 15 px
    for pt, lab in zip(ref_pts, ref_labels):
        same = got.points[got.labels == lab]
        assert np.min(np.linalg.norm(same - pt, axis=1)) <= 15, (region, pt)


def test_positives_inside_body_negatives_on_face_and_hands():
    kp = _pose().keypoints
    upper = _by_region(generate_prompts(_pose()))["upper"]
    pos = upper.points[upper.labels == 1]
    assert pos[:, 0].min() >= kp[12, 0] and pos[:, 0].max() <= kp[11, 0]      # between the shoulders
    assert pos[:, 1].min() > kp[11, 1] and pos[:, 1].max() < kp[23, 1]        # between shoulders and hips
    neg = upper.points[upper.labels == 0]
    assert np.any(np.linalg.norm(neg - kp[0, :2], axis=1) < 3)                # nose


def test_hidden_legs_give_only_upper():
    pose = _pose()
    pose.keypoints[23:, 2] = 0.1          # hips, knees, ankles unseen
    # upper needs the hips too, so nothing is returned
    assert generate_prompts(pose) == []
    pose = _pose()
    pose.keypoints[25:, 2] = 0.1          # knees and ankles unseen
    assert [p.region for p in generate_prompts(pose)] == ["upper"]


def test_hidden_torso_gives_only_lower():
    pose = _pose()
    pose.keypoints[11:13, 2] = 0.0        # shoulders unseen
    assert [p.region for p in generate_prompts(pose)] == ["lower"]


def test_hidden_hand_is_skipped_not_guessed():
    pose = _pose()
    pose.keypoints[[15, 17, 19, 21], 2] = 0.0   # one whole hand unseen
    upper = _by_region(generate_prompts(pose))["upper"]
    assert (upper.labels == 0).sum() == 2        # nose + the other hand


def test_points_outside_image_are_dropped():
    prompts = generate_prompts(_pose(), image_shape=(480, 640, 3))
    for p in prompts:
        assert p.points[:, 0].min() >= 0 and p.points[:, 0].max() < 640
        assert p.points[:, 1].min() >= 0 and p.points[:, 1].max() < 480
    # a photo cropped above the knees loses the lower positives, hence the lower prompt
    cropped = generate_prompts(_pose(), image_shape=(380, 480, 3))
    assert [p.region for p in cropped] == ["upper"]


def test_bad_shape_raises():
    with pytest.raises(ValueError):
        generate_prompts(Pose(keypoints=np.zeros((10, 3))))
