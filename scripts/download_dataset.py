"""Download the public garment dataset (Roboflow Universe, COCO polygons) into data/roboflow/."""
# Owner: Arun
# Level: 1, 2 (evaluation data)
#
# Usage:  export ROBOFLOW_API_KEY=...          # your own free key: roboflow.com -> Settings -> API Keys
#         python scripts/download_dataset.py   # -> data/roboflow/{train,valid,test}/ images + _annotations.coco.json
#         python scripts/download_dataset.py --force   # re-download even if data/roboflow/ is already filled
#
# The key is read from the environment only: never put it in code, configs, or git.
# Uses Roboflow's REST API with the standard library (the `roboflow` pip package pulls in a second OpenCV).
# Dataset: https://universe.roboflow.com/naeem-khan/eye_and_600_combine_dataset/dataset/2 (cite it in the report)

import argparse
import json
import os
import shutil
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
API = "https://api.roboflow.com"

DEFAULTS = {"workspace": "naeem-khan", "project": "eye_and_600_combine_dataset", "version": 2, "format": "coco"}


def get_json(url):
    """GET a Roboflow API URL and return the parsed JSON. Errors never print the URL (it holds the key)."""
    try:
        with urllib.request.urlopen(url, timeout=60) as r:
            return json.load(r)
    except urllib.error.HTTPError as e:
        body = e.read().decode(errors="replace")[:300]
        if e.code in (401, 403):
            sys.exit(f"Roboflow refused the API key (HTTP {e.code}). Check ROBOFLOW_API_KEY. {body}")
        sys.exit(f"Roboflow API error HTTP {e.code}: {body}")
    except urllib.error.URLError as e:
        sys.exit(f"Could not reach Roboflow: {e.reason}")


def export_link(args, key, max_wait_s=900):
    """Ask Roboflow for the export zip link, waiting while it builds the export on its side."""
    url = f"{API}/{args.workspace}/{args.project}/{args.version}/{args.format}?" + urllib.parse.urlencode({"api_key": key})
    start = time.time()
    while True:
        resp = get_json(url)
        link = (resp.get("export") or {}).get("link")
        if link:
            return link
        if time.time() - start > max_wait_s:
            sys.exit(f"Export still not ready after {max_wait_s // 60} min. Last response: {str(resp)[:300]}")
        progress = resp.get("progress")
        print(f"  Roboflow is preparing the export{f' ({progress:.0%})' if isinstance(progress, float) else ''}... ",
              flush=True)
        time.sleep(10)


def download(link, dest):
    """Stream the zip to dest (via a .part file, so a failed download leaves nothing broken)."""
    tmp = dest.with_name(dest.name + ".part")
    last = -1
    try:
        with urllib.request.urlopen(link, timeout=120) as r, open(tmp, "wb") as f:
            total = int(r.headers.get("Content-Length") or 0)
            done = 0
            while chunk := r.read(1 << 20):
                f.write(chunk)
                done += len(chunk)
                pct = int(100 * done / total) if total else -1
                if pct != last:
                    last = pct
                    size = f"{done / 1e6:.0f} / {total / 1e6:.0f} MB" if total else f"{done / 1e6:.0f} MB"
                    print(f"\r  {max(pct, 0):3d}%  ({size})", end="", flush=True)
        print()
        tmp.replace(dest)
    except BaseException:
        print()
        tmp.unlink(missing_ok=True)
        raise


def safe_extract(zip_path, out_dir):
    """Unzip, refusing any member that would land outside out_dir (zip-slip)."""
    out_dir = out_dir.resolve()
    with zipfile.ZipFile(zip_path) as z:
        for m in z.infolist():
            target = (out_dir / m.filename).resolve()
            if out_dir not in target.parents and target != out_dir:
                sys.exit(f"Refusing unsafe path in zip: {m.filename}")
        z.extractall(out_dir)


def summarize(out_dir):
    """Print images and annotation counts per split, and whether labels are polygons (needed for IoU)."""
    for ann in sorted(out_dir.rglob("_annotations.coco.json")):
        coco = json.loads(ann.read_text())
        anns = coco.get("annotations", [])
        polys = sum(1 for a in anns if isinstance(a.get("segmentation"), list) and a["segmentation"]
                    and len(a["segmentation"][0]) >= 6)
        cats = [c["name"] for c in coco.get("categories", [])]
        print(f"  {ann.parent}: {len(coco.get('images', []))} images, "
              f"{len(anns)} labels ({polys} polygons), classes {cats}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k, v in DEFAULTS.items():
        p.add_argument(f"--{k}", type=type(v), default=v)
    p.add_argument("--out", default="data/roboflow")
    p.add_argument("--force", action="store_true", help="re-download even if --out already has files")
    args = p.parse_args()

    key = os.environ.get("ROBOFLOW_API_KEY", "").strip()
    if not key:
        sys.exit("Set your key first:  export ROBOFLOW_API_KEY=...   (roboflow.com -> Settings -> API Keys)")

    out_dir = (REPO_ROOT / args.out).resolve()
    if out_dir.exists() and any(out_dir.iterdir()) and not args.force:
        print(f"[skip] {out_dir} already has files (use --force to re-download)")
        summarize(out_dir)
        return
    if out_dir.exists() and args.force:
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[get ] {args.workspace}/{args.project} v{args.version} ({args.format})")
    link = export_link(args, key)
    zip_path = out_dir / "dataset.zip"
    download(link, zip_path)
    safe_extract(zip_path, out_dir)
    zip_path.unlink()
    print(f"[done] {out_dir}")
    summarize(out_dir)


if __name__ == "__main__":
    main()
