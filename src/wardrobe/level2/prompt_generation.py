"""Turn keypoints into SAM point prompts: positive on torso and legs, negative on face and hands."""
# Owner: Avery
# Level: 2
# In:   Pose
# Out:  list[PointPrompts] (upper, lower)
# Mock: tests/fixtures/keypoints.json -> compare with prompts_upper.json / prompts_lower.json

from __future__ import annotations

from typing import Optional

import numpy as np

from wardrobe.common.types import Pose, PointPrompts

# MediaPipe Pose landmark indices
NOSE = 0
L_SHOULDER, R_SHOULDER = 11, 12
L_WRIST, R_WRIST = 15, 16
L_PINKY, R_PINKY = 17, 18
L_INDEX, R_INDEX = 19, 20
L_THUMB, R_THUMB = 21, 22
L_HIP, R_HIP = 23, 24
L_KNEE, R_KNEE = 25, 26
L_ANKLE, R_ANKLE = 27, 28

LEFT_HAND = (L_WRIST, L_PINKY, L_INDEX, L_THUMB)
RIGHT_HAND = (R_WRIST, R_PINKY, R_INDEX, R_THUMB)

MIN_VISIBILITY = 0.5      # a keypoint below this is treated as not seen
PELVIS_DROP = 0.17        # pelvis point: this fraction of the hip->knee distance below the hips
THIGH_AT = 0.65           # thigh point: this fraction of the way from hip to knee
SHIN_AT = 0.5             # shin point: halfway from knee to ankle


def _visible(kp: np.ndarray, idx, min_vis: float) -> bool:
    return all(kp[i, 2] >= min_vis for i in idx)


def _lerp(a: np.ndarray, b: np.ndarray, t: float) -> np.ndarray:
    return a + (b - a) * t


def _hand_center(kp: np.ndarray, idx, min_vis: float) -> Optional[np.ndarray]:
    """Mean of the hand's visible keypoints (wrist, pinky, index, thumb), or None if none are seen."""
    pts = [kp[i, :2] for i in idx if kp[i, 2] >= min_vis]
    return np.mean(pts, axis=0) if pts else None


def _negatives(kp: np.ndarray, min_vis: float, face: bool = True) -> list[np.ndarray]:
    """Face (upper body only: it is far from the legs) and both hands: skin SAM must not include."""
    neg = []
    if face and kp[NOSE, 2] >= min_vis:
        neg.append(kp[NOSE, :2])
    for hand in (RIGHT_HAND, LEFT_HAND):
        c = _hand_center(kp, hand, min_vis)
        if c is not None:
            neg.append(c)
    return neg


def _upper_positives(kp: np.ndarray, min_vis: float) -> list[np.ndarray]:
    """Torso: the centerline and both sides, a quarter / half / three quarters of the way
    from the shoulders down to the hips."""
    if not _visible(kp, (L_SHOULDER, R_SHOULDER, L_HIP, R_HIP), min_vis):
        return []
    sh_mid = (kp[L_SHOULDER, :2] + kp[R_SHOULDER, :2]) / 2
    hip_mid = (kp[L_HIP, :2] + kp[R_HIP, :2]) / 2
    mid_y = (sh_mid[1] + hip_mid[1]) / 2
    return [
        _lerp(sh_mid, hip_mid, 0.25),
        np.array([kp[R_HIP, 0], mid_y]),     # sides: x of each hip, halfway down the torso
        np.array([kp[L_HIP, 0], mid_y]),
        _lerp(sh_mid, hip_mid, 0.75),
    ]


def _lower_positives(kp: np.ndarray, min_vis: float) -> list[np.ndarray]:
    """Legs: a pelvis point, then a point on each thigh (hip -> knee) and, if the ankle
    is seen, each shin (knee -> ankle)."""
    if not _visible(kp, (L_HIP, R_HIP), min_vis):
        return []
    hip_mid = (kp[L_HIP, :2] + kp[R_HIP, :2]) / 2
    pts = []
    any_leg = False
    for hip, knee, ankle in ((R_HIP, R_KNEE, R_ANKLE), (L_HIP, L_KNEE, L_ANKLE)):
        if kp[knee, 2] < min_vis:
            continue
        any_leg = True
        pts.append(_lerp(kp[hip, :2], kp[knee, :2], THIGH_AT))
        if kp[ankle, 2] >= min_vis:
            pts.append(_lerp(kp[knee, :2], kp[ankle, :2], SHIN_AT))
    if not any_leg:
        return []
    # pelvis point, placed using the first visible thigh length
    knee_y = np.mean([kp[k, 1] for k in (R_KNEE, L_KNEE) if kp[k, 2] >= min_vis])
    pelvis = np.array([hip_mid[0], hip_mid[1] + PELVIS_DROP * (knee_y - hip_mid[1])])
    return [pelvis] + pts


def _build(region: str, positives: list[np.ndarray], negatives: list[np.ndarray],
           image_shape: Optional[tuple[int, int]]) -> Optional[PointPrompts]:
    if not positives:
        return None
    points = np.array(positives + negatives, dtype=np.float64)
    labels = np.array([1] * len(positives) + [0] * len(negatives), dtype=np.int32)
    points = np.rint(points).astype(np.int32)
    if image_shape is not None:
        h, w = image_shape[:2]
        # Drop points outside the photo (a positive off-image is useless to SAM)
        inside = (points[:, 0] >= 0) & (points[:, 0] < w) & (points[:, 1] >= 0) & (points[:, 1] < h)
        points, labels = points[inside], labels[inside]
        if not (labels == 1).any():
            return None
    return PointPrompts(points=points, labels=labels, region=region)


def generate_prompts(pose: Pose, image_shape: Optional[tuple[int, int]] = None,
                     min_visibility: float = MIN_VISIBILITY) -> list[PointPrompts]:
    """SAM point prompts for the upper and lower body from one Pose.

    - upper: positives on the torso between shoulders and hips
    - lower: positives on the legs between hips and ankles
    - upper: negatives on the face and hands; lower: negatives on the hands,
      so SAM does not grow into skin

    A region whose keypoints are not visible (cropped photo, hidden legs) is left out, so
    the result has 0, 1 or 2 items, always in the order (upper, lower).
    image_shape: (H, W[, C]) of the photo; if given, points outside it are dropped.
    """
    kp = np.asarray(pose.keypoints, dtype=np.float64)
    if kp.shape != (33, 3):
        raise ValueError(f"pose.keypoints must have shape (33, 3), got {kp.shape}")

    prompts = [
        _build("upper", _upper_positives(kp, min_visibility),
               _negatives(kp, min_visibility, face=True), image_shape),
        _build("lower", _lower_positives(kp, min_visibility),
               _negatives(kp, min_visibility, face=False), image_shape),
    ]
    return [p for p in prompts if p is not None]


if __name__ == "__main__":
    # Quick try:  python -m wardrobe.level2.prompt_generation photo.jpg [out.jpg]
    import sys

    from wardrobe.common.io_utils import load_image, save_image
    from wardrobe.common.visualization import draw_prompts
    from wardrobe.level2.pose_estimation import estimate_pose

    if len(sys.argv) < 2:
        sys.exit("usage: python -m wardrobe.level2.prompt_generation <image> [output.jpg]")
    img = load_image(sys.argv[1])
    pose = estimate_pose(img)
    if pose is None:
        sys.exit("no person found")
    found = generate_prompts(pose, img.shape)
    out = img
    for p in found:
        print(p.region, p.points.tolist(), p.labels.tolist())
        out = draw_prompts(out, p)
    if len(sys.argv) > 2:
        save_image(sys.argv[2], out)
