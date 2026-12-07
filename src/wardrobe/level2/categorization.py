"""Label each mask top, bottom, or dress based on the body regions it covers."""
# Owner: Chloe
# Level: 2
# In:   list of masks + Pose
# Out:  list of (mask, Category)
# Mock: tests/fixtures/mask_top.png, mask_bottom.png, mask_dress.png + keypoints.json
#
# How it works (image y only, so it assumes a roughly upright person):
#   hip line = mean y of the hips (landmarks 23, 24)
#   torso    = shoulders (11, 12) down to the hip line
#   leg      = hip line down to the ankles (27, 28)
#   For each mask's largest connected piece, measure how far it reaches ABOVE
#   the hip line (fraction of torso) and BELOW it (fraction of leg).
#     reaches up only   -> top
#     reaches down only -> bottom
#     one piece reaching both -> dress
#   SAM's upper and lower prompts often both return the same dress, so
#   overlapping dresses are merged and tops/bottoms inside a dress are dropped.
#   Known limit: sitting photos (thighs horizontal) don't reach "down" in y.

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional, Union

import cv2
import numpy as np

from wardrobe.common.types import CATEGORIES, Category, Pose

SHOULDERS = (11, 12)
HIPS = (23, 24)
KNEES = (25, 26)
ANKLES = (27, 28)

MIN_VISIBILITY = 0.5   # ignore landmarks MediaPipe isn't confident about
UP_REACH = 0.6         # a top reaches >= 60% of the way from hips to shoulders
DOWN_REACH = 0.3       # a bottom/dress reaches >= 30% of the way from hips to ankles
DRESS_OVERLAP = 0.5    # a mask with >= 50% of its pixels inside a dress is a duplicate


# ------------------------------------------------------------- pose -> lines

def _mean_y(kp: np.ndarray, idxs: tuple[int, ...]) -> Optional[float]:
    ys = [kp[i, 1] for i in idxs if kp[i, 2] >= MIN_VISIBILITY]
    return float(np.mean(ys)) if ys else None


def body_lines(pose: Pose) -> dict[str, float]:
    """Shoulder / hip y, torso and leg length in pixels, with fallbacks for hidden joints."""
    kp = np.asarray(pose.keypoints, dtype=float)
    if kp.shape != (33, 3):
        raise ValueError(f"pose keypoints must be (33, 3), got {kp.shape}")

    shoulder_y = _mean_y(kp, SHOULDERS)
    if shoulder_y is None:
        raise ValueError("shoulders not visible; can't place body regions")

    hip_y = _mean_y(kp, HIPS)
    if hip_y is None:  # typical adult: torso ~1.6x shoulder width
        hip_y = shoulder_y + 1.6 * abs(kp[11, 0] - kp[12, 0])
    torso = hip_y - shoulder_y

    ankle_y = _mean_y(kp, ANKLES)
    if ankle_y is None:
        knee_y = _mean_y(kp, KNEES)
        ankle_y = hip_y + 2 * (knee_y - hip_y) if knee_y is not None else hip_y + 1.2 * torso
    leg = ankle_y - hip_y

    if torso <= 0 or leg <= 0:
        raise ValueError("pose isn't upright (hips above shoulders or ankles above hips)")
    return {"shoulder_y": shoulder_y, "hip_y": hip_y, "torso": torso, "leg": leg}


# ---------------------------------------------------------- one mask -> label

def _largest_piece(mask: np.ndarray) -> np.ndarray:
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    if n <= 1:
        return mask.astype(bool)
    biggest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return labels == biggest


def reach(mask: np.ndarray, lines: dict[str, float]) -> tuple[float, float]:
    """(up, down): how far the largest piece extends above / below the hip line."""
    ys = np.nonzero(_largest_piece(mask))[0]
    if ys.size == 0:
        return 0.0, 0.0
    top_y, bottom_y = np.percentile(ys, [1, 99])     # ignore a few stray pixels
    up = (lines["hip_y"] - top_y) / lines["torso"]
    down = (bottom_y - lines["hip_y"]) / lines["leg"]
    return max(float(up), 0.0), max(float(down), 0.0)


def classify_mask(mask: np.ndarray, lines: dict[str, float]) -> Category:
    up, down = reach(mask, lines)
    if up >= UP_REACH and down >= DOWN_REACH:
        return "dress"
    if up >= UP_REACH:
        return "top"
    if down >= DOWN_REACH:
        return "bottom"
    # small mask that reaches neither: go by which side of the hip line it's on
    ys = np.nonzero(mask)[0]
    return "top" if np.mean(ys < lines["hip_y"]) >= 0.5 else "bottom"


# ------------------------------------------------------------ all masks

def _inside(a: np.ndarray, b: np.ndarray) -> float:
    """Share of a's pixels that are also in b."""
    return float(np.logical_and(a, b).sum() / max(a.sum(), 1))


def categorize(masks: list[np.ndarray], pose: Pose) -> list[tuple[np.ndarray, Category]]:
    """Label each mask; merge duplicate dresses. Output sorted top, bottom, dress."""
    lines = body_lines(pose)
    labeled = [(m.astype(bool), classify_mask(m, lines)) for m in masks if m.any()]

    dresses: list[np.ndarray] = []
    for m, c in labeled:
        if c != "dress":
            continue
        for i, d in enumerate(dresses):
            if _inside(m, d) >= DRESS_OVERLAP or _inside(d, m) >= DRESS_OVERLAP:
                dresses[i] = d | m
                break
        else:
            dresses.append(m)

    out = [(m, c) for m, c in labeled
           if c != "dress" and not any(_inside(m, d) >= DRESS_OVERLAP for d in dresses)]
    out += [(d, "dress") for d in dresses]
    return sorted(out, key=lambda mc: CATEGORIES.index(mc[1]))


# ---------------------------------------------------------- fixtures / test

def load_pose(json_path: Union[str, Path]) -> Pose:
    """Load a keypoints.json fixture ({"keypoints": 33 x [x, y, vis]}) as a Pose."""
    data = json.loads(Path(json_path).read_text(encoding="utf-8"))
    return Pose(keypoints=np.asarray(data["keypoints"], dtype=float))


if __name__ == "__main__":
    from wardrobe.common import io_utils

    fx = Path("tests/fixtures")
    pose = load_pose(fx / "keypoints.json")
    lines = body_lines(pose)
    ok = True
    for expected in CATEGORIES:
        mask = io_utils.load_mask(fx / f"mask_{expected}.png")
        got = classify_mask(mask, lines)
        up, down = reach(mask, lines)
        ok &= got == expected
        print(f"mask_{expected}.png -> {got:<6} (up {up:.2f}, down {down:.2f})"
              f"{'' if got == expected else '   <-- WRONG'}")
    print("all correct" if ok else "some masks were misclassified")