"""Tests for sam_segmentation.py (owner: Avery). Uses only tests/fixtures, no other module needed."""

import cv2, json, numpy as np, pytest
from pathlib import Path
from wardrobe.common.types import PointPrompts
from wardrobe.common.config import load_config
from wardrobe.level2.sam_segmentation import SamSegmenter, sam_segment, sam_segment_all


FIX = Path(__file__).parent / "fixtures"


def _image():
    img = cv2.imread(str(FIX / "person.png"))
    assert img is not None, "missing fixture person.png"
    return img


def _prompts(name):
    d = json.loads((FIX / name).read_text())
    return PointPrompts(np.array(d["points"]), np.array(d["labels"]), d["region"])


class FakePredictor:
    """Stands in for SamPredictor: returns 3 candidate masks, the middle one scores highest."""

    def __init__(self, h, w):
        self.h, self.w = h, w
        self.set_image_calls = 0
        self.predict_calls = 0
        self.last_rgb = None
        self.last_points = None
        self.last_labels = None

    def set_image(self, rgb):
        self.set_image_calls += 1
        self.last_rgb = rgb

    def predict(self, point_coords, point_labels, multimask_output):
        self.predict_calls += 1
        self.last_points, self.last_labels = point_coords, point_labels
        masks = np.zeros((3, self.h, self.w), dtype=bool)
        masks[1, 10:20, 10:20] = True          # the "best" mask: 100 pixels
        masks[0, :5, :5] = True
        masks[2, :8, :8] = True
        return masks, np.array([0.2, 0.9, 0.5]), None


def _fake_segmenter(img):
    fake = FakePredictor(*img.shape[:2])
    seg = SamSegmenter(predictor=fake)
    seg.set_image(img)
    return seg, fake


# ---- logic tests (no SAM needed) ----

def test_predict_before_set_image_raises():
    seg = SamSegmenter(predictor=FakePredictor(10, 10))
    with pytest.raises(RuntimeError):
        seg.predict(_prompts("prompts_upper.json"))


def test_set_image_passes_rgb_to_predictor():
    img = _image()
    _, fake = _fake_segmenter(img)
    assert fake.set_image_calls == 1
    assert np.array_equal(fake.last_rgb, cv2.cvtColor(img, cv2.COLOR_BGR2RGB))


def test_predict_picks_highest_scoring_mask():
    img = _image()
    seg, _ = _fake_segmenter(img)
    mask = seg.predict(_prompts("prompts_upper.json"))
    assert mask.dtype == bool
    assert mask.shape == img.shape[:2]
    assert mask.sum() == 100


def test_no_positive_point_returns_empty_without_calling_sam():
    img = _image()
    seg, fake = _fake_segmenter(img)
    p = PointPrompts(np.array([[50, 50], [60, 60]]), np.array([0, 0]), "upper")
    mask = seg.predict(p)
    assert mask.shape == img.shape[:2] and not mask.any()
    assert fake.predict_calls == 0


def test_empty_and_mismatched_prompts_return_empty():
    img = _image()
    seg, fake = _fake_segmenter(img)
    empty = PointPrompts(np.zeros((0, 2)), np.zeros((0,)), "upper")
    mismatched = PointPrompts(np.array([[50, 50], [60, 60]]), np.array([1]), "upper")
    assert not seg.predict(empty).any()
    assert not seg.predict(mismatched).any()
    assert fake.predict_calls == 0


def test_out_of_bounds_points_are_dropped():
    img = _image()
    h, w = img.shape[:2]
    seg, fake = _fake_segmenter(img)
    p = PointPrompts(np.array([[50, 50], [w + 5, 50], [-1, 10], [50, h]]),
                     np.array([1, 1, 0, 0]), "upper")
    seg.predict(p)
    assert fake.last_points.shape == (1, 2)
    assert fake.last_labels.tolist() == [1]


def test_only_positive_point_out_of_bounds_returns_empty():
    img = _image()
    h, w = img.shape[:2]
    seg, fake = _fake_segmenter(img)
    p = PointPrompts(np.array([[w + 5, 50], [50, 50]]), np.array([1, 0]), "upper")
    mask = seg.predict(p)
    assert not mask.any()
    assert fake.predict_calls == 0


def test_sam_segment_all_embeds_image_once():
    img = _image()
    fake = FakePredictor(*img.shape[:2])
    seg = SamSegmenter(predictor=fake)
    prompts = [_prompts("prompts_upper.json"), _prompts("prompts_lower.json")]
    masks = sam_segment_all(img, prompts, segmenter=seg)
    assert len(masks) == 2
    assert fake.set_image_calls == 1
    assert fake.predict_calls == 2


def test_sam_segment_uses_given_segmenter():
    img = _image()
    fake = FakePredictor(*img.shape[:2])
    mask = sam_segment(img, _prompts("prompts_upper.json"), segmenter=SamSegmenter(predictor=fake))
    assert mask.shape == img.shape[:2]
    assert fake.set_image_calls == 1


# ---- real SAM (skipped without segment_anything or the checkpoint) ----

@pytest.fixture(scope="module")
def real_segmenter():
    pytest.importorskip("segment_anything")
    pytest.importorskip("torch")
    ckpt = Path(load_config()["level2"]["sam_checkpoint"])
    if not ckpt.is_file():
        pytest.skip(f"SAM checkpoint not found: {ckpt}")
    seg = SamSegmenter()
    seg.set_image(_image())
    return seg


@pytest.mark.parametrize("name", ["prompts_upper.json", "prompts_lower.json"])
def test_real_sam_mask(real_segmenter, name):
    img = _image()
    p = _prompts(name)
    mask = real_segmenter.predict(p)
    assert mask.dtype == bool
    assert mask.shape == img.shape[:2]
    assert mask.any(), "SAM returned an empty mask"
    assert mask.mean() < 0.9, "mask covers almost the whole image"
    x, y = p.points[np.flatnonzero(p.labels == 1)[0]]
    assert mask[int(y), int(x)], "mask should contain the first positive point"