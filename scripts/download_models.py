"""Download the pretrained weights into models/ (SAM checkpoint + MediaPipe pose model)."""
# Owner: Arun
# Level: 2
#
# Usage:  python scripts/download_models.py            # download everything that's missing
#         python scripts/download_models.py --only pose
#         python scripts/download_models.py --force    # re-download even if the file exists
# FaceNet weights (Level 3) are not needed here: facenet-pytorch downloads them on first use.

import argparse
import sys
import urllib.request
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = REPO_ROOT / "configs" / "config.yaml"

# Official download links
SAM_URLS = {
    "vit_b": "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth",   # ~375 MB (default)
    "vit_l": "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_l_0b3195.pth",   # ~1.2 GB
    "vit_h": "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth",   # ~2.6 GB
}
POSE_URL = ("https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
            "pose_landmarker_full/float16/latest/pose_landmarker_full.task")          # ~9 MB


_last_pct = -1


def show_progress(block_num, block_size, total_size):
    """Print a one-line progress indicator for urlretrieve (updates once per whole percent)."""
    global _last_pct
    done = block_num * block_size
    if total_size <= 0:
        return
    pct = min(100, int(100 * done / total_size))
    if pct != _last_pct:
        _last_pct = pct
        print(f"\r  {pct:3d}%  ({done / 1e6:.0f} / {total_size / 1e6:.0f} MB)", end="", flush=True)


def download(url, dest, force=False):
    """Download url to dest unless it already exists. Writes to a .part file first so a
    failed download never leaves a broken file behind."""
    dest = Path(dest)
    if dest.exists() and dest.stat().st_size > 0 and not force:
        print(f"[skip] {dest.relative_to(REPO_ROOT)} already exists")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    print(f"[get ] {url}\n    -> {dest.relative_to(REPO_ROOT)}")
    global _last_pct
    _last_pct = -1
    try:
        urllib.request.urlretrieve(url, tmp, reporthook=show_progress)
        print()
        tmp.replace(dest)
    except BaseException:
        print()
        tmp.unlink(missing_ok=True)
        raise
    print(f"[done] {dest.relative_to(REPO_ROOT)} ({dest.stat().st_size / 1e6:.0f} MB)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", choices=["sam", "pose"], help="download just one model")
    parser.add_argument("--force", action="store_true", help="re-download even if the file exists")
    args = parser.parse_args()

    cfg = yaml.safe_load(CONFIG_PATH.read_text())["level2"]
    sam_type = cfg["sam_model_type"]
    if sam_type not in SAM_URLS:
        sys.exit(f"Unknown level2.sam_model_type '{sam_type}' in config.yaml (use one of {list(SAM_URLS)})")

    jobs = {
        "sam": (SAM_URLS[sam_type], REPO_ROOT / cfg["sam_checkpoint"]),
        "pose": (POSE_URL, REPO_ROOT / cfg["pose_model"]),
    }
    for name, (url, dest) in jobs.items():
        if args.only in (None, name):
            download(url, dest, force=args.force)


if __name__ == "__main__":
    main()
