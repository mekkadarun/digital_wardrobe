"""Tests for sam_segmentation.py (owner: Avery). Uses only tests/fixtures, no other module needed."""

import cv2, json, numpy as np
from wardrobe.common.types import PointPrompts
from wardrobe.level2.sam_segmentation import sam_segment

img = cv2.imread("tests/fixtures/person.png")
d = json.load(open("tests/fixtures/prompts_upper.json"))
p = PointPrompts(np.array(d["points"]), np.array(d["labels"]), d["region"])
mask = sam_segment(img, p)
print(mask.shape, mask.sum())