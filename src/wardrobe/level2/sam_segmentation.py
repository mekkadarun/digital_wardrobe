"""Load SAM and predict one mask per set of point prompts."""
# Owner: Avery
# Level: 2
# In:   image + PointPrompts
# Out:  mask
# Mock: tests/fixtures/person.png + prompts_upper.json / prompts_lower.json

from __future__ import annotations

from typing import Optional

import cv2
import numpy as np

from wardrobe.common.config import load_config
from wardrobe.common.types import PointPrompts

_PREDICTOR = None   # loaded once per process (the checkpoint is large)


def _pick_device() -> str:
    import torch
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_sam(model_type: Optional[str] = None, checkpoint: Optional[str] = None):
    """Return a cached segment_anything SamPredictor. Settings default to config.yaml."""
    global _PREDICTOR
    if _PREDICTOR is not None:
        return _PREDICTOR

    from segment_anything import SamPredictor, sam_model_registry

    cfg = load_config()["level2"]
    model_type = model_type or cfg["sam_model_type"]
    checkpoint = checkpoint or cfg["sam_checkpoint"]
    if not checkpoint or not __import__("pathlib").Path(checkpoint).is_file():
        raise FileNotFoundError(
            f"SAM checkpoint not found: {checkpoint}. "
            "Run: python scripts/download_models.py --only sam"
        )

    sam = sam_model_registry[model_type](checkpoint=str(checkpoint))
    sam.to(device=_pick_device())
    sam.eval()
    _PREDICTOR = SamPredictor(sam)
    return _PREDICTOR


class SamSegmenter:
    """Embed a photo once, then predict a mask for each PointPrompts (upper, lower, ...)."""

    def __init__(self, predictor=None):
        self.predictor = predictor or load_sam()
        self._shape: Optional[tuple[int, int]] = None

    def set_image(self, image: np.ndarray) -> None:
        """image: BGR uint8 (H, W, 3). The expensive image embedding happens here, once per photo."""
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        self.predictor.set_image(rgb)
        self._shape = image.shape[:2]

    def predict(self, prompts: PointPrompts) -> np.ndarray:
        """Highest-scoring SAM mask for one set of prompts. bool (H, W); all-False if no
        positive point or no mask comes back."""
        if self._shape is None:
            raise RuntimeError("Call set_image() before predict().")
        h, w = self._shape
        empty = np.zeros((h, w), dtype=bool)

        points = np.asarray(prompts.points, dtype=np.float32).reshape(-1, 2)
        labels = np.asarray(prompts.labels, dtype=np.int32).reshape(-1)
        if len(points) == 0 or len(points) != len(labels) or not (labels == 1).any():
            return empty

        # Drop points that fall outside the image
        inside = (points[:, 0] >= 0) & (points[:, 0] < w) & (points[:, 1] >= 0) & (points[:, 1] < h)
        points, labels = points[inside], labels[inside]
        if not (labels == 1).any():
            return empty

        masks, scores, _ = self.predictor.predict(
            point_coords=points,
            point_labels=labels,
            multimask_output=True,   # 3 candidates; keep the best-scoring one
        )
        if masks is None or len(masks) == 0:
            return empty
        return masks[int(np.argmax(scores))].astype(bool)


def sam_segment(image: np.ndarray, prompts: PointPrompts,
                segmenter: Optional[SamSegmenter] = None) -> np.ndarray:
    """One-shot helper: mask for one PointPrompts. For several regions in the same photo,
    use SamSegmenter directly so the image is embedded only once."""
    seg = segmenter or SamSegmenter()
    seg.set_image(image)
    return seg.predict(prompts)


def sam_segment_all(image: np.ndarray, prompts_list: list[PointPrompts],
                    segmenter: Optional[SamSegmenter] = None) -> list[np.ndarray]:
    """Masks for every PointPrompts in one photo, with set_image called once."""
    seg = segmenter or SamSegmenter()
    seg.set_image(image)
    return [seg.predict(p) for p in prompts_list]