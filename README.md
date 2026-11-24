# Digital Wardrobe - EECE 5639 (Fall 2026)

Build a clothing catalog from personal photos.
Arun Mekkad, Asmita Sharma, Avery Liu, Chloe Kessinger

## Setup

```bash
python -m venv .venv && source .venv/bin/activate   # Python 3.10-3.12
pip install -r requirements.txt
pip install -e .
python scripts/download_models.py                    # SAM + pose model -> models/
```

## Schedule

| Dates | Goal | Done when |
|---|---|---|
| Tue 11/24 - Fri 11/27 | **Level 1** (Thu 11/26 is Thanksgiving, light day) | L1 runs on all T-shirt photos; IoU, color, and kappa table made. Tag `level1` in git. |
| Sat 11/28 - Thu 12/3 | **Level 2**, with Level 3 modules built against the test files | L2 runs on all photos; L1 vs L2 comparison done |
| Fri 12/4 | **Level 3 JOIN** (extra credit; drop it if L2 isn't solid) | wardrobe built for at least one person |
| Sat 12/5 - Mon 12/7 | run all metrics, failure analysis, slides, rehearsal | slides final |
| Tue 12/8 | **Presentation** | |
| by Fri 12/18 | **Report** | |

## How we work in parallel

1. **Contracts first.** [`src/wardrobe/common/types.py`](src/wardrobe/common/types.py) defines every object passed between
   modules (`BBox`, `Pose`, `PointPrompts`, `Garment`, ...), the image/mask/coordinate conventions, the
   allowed category/color/setting words, and every CSV's columns. Code to these and nothing else.
   Changing `types.py` needs a PR approved by all four of us.
2. **Every file has a header:** `Owner`, `Level` (only on files that belong to one level), `In`, `Out`, and `Mock`.
   `Mock` says which file in [`tests/fixtures/`](tests/fixtures/) lets you build and test it **without waiting for anyone**.
3. **Only edit files you own.** Need a change in someone else's file? Ask them or open an issue.
4. **Git:** one branch per module (`asmita/face-detection`), open a PR into `main`, merge after one review.
   Never commit photos or model weights.
5. **A module is done** when `tests/test_<module>.py` passes on the test files and one teammate has approved the PR.
6. **Short text check-in every day:** what you merged, and anything blocking you.
7. **Pipelines and evaluation talk through CSVs** (`*_COLUMNS` in `types.py`), so metrics can be finished
   before any pipeline runs. **Integration files** (`level*/pipeline.py`) just connect finished modules.

## Who owns what

| Level | Asmita | Avery | Arun | Chloe |
|---|---|---|---|---|
| **1** | `face_detection`, `torso_estimation`, **`level1/pipeline`**, `run_level1`, `review_tool` | `grabcut_segmentation` | `refinement` | `evaluation/dataset`, `metrics_level1`, real fixture set |
| **Shared** | `common/visualization` | `common/config`, `common/morphology`, `common/white_balance` | `common/color`, `evaluation/mask_metrics` | `common/io_utils`, `evaluation/labels`, `download_models` |
| **2** | `pose_estimation`, `prompt_generation` | `sam_segmentation`, **`level2/pipeline`** | `metrics_level2` | `categorization`, `run_level2` |
| **3** | `failure_analysis` (all levels), `owner_identification` | `representative`, **`level3/pipeline`** | `features`, `clustering`, `query`, `run_level3`, `query_item` | `wardrobe`, `metrics_level3` |

**Bold** = integration (JOIN step).

## Work order (11/24 to 12/8)

Work down your own list from top to bottom.

- **Every normal step** only needs `types.py` and the files in `tests/fixtures/` (the header's `Mock:` line).
  It never waits for anyone, so the dates are targets, not hand-offs.
- **JOIN steps** connect other people's finished files. Each JOIN lists what it waits for, and
  those files are scheduled to be merged before it.
- **Before `config.py` / `io_utils.py` are merged** (first few hours of day 1), use `cv2.imread` and
  hard-coded numbers, and switch over later.

**Day 1 for everyone (Tue 11/24):** 30-minute video call to agree on `types.py`, git setup, install
`requirements.txt`, then start your list. Your **data is due Wed 11/25** too (see "Adding data").

### Asmita

| # | Target | File | Test with |
|---|---|---|---|
| 1 | Tue 11/24 - Wed 11/25 | `level1/face_detection.py` | your own photos |
| 2 | Wed 11/25 | `level1/torso_estimation.py` | `face_box.json` -> `torso_box.json` |
| 3 | Wed 11/25 | `common/visualization.py` | `person.png` + `face_box.json`, `keypoints.json`, `prompts_*.json` |
| 4 | Thu 11/26 | **JOIN** `level1/pipeline.py` | waits for: face_detection, torso, grabcut, white_balance, refinement, color, morphology, config, io_utils |
| 5 | Thu 11/26 | `scripts/run_level1.py` | your pipeline on `real/` |
| 6 | Fri 11/27 | `evaluation/review_tool.py` | `cutouts/`, then the real L1 outputs |
| 7 | Sat 11/28 - Sun 11/29 | `level2/pose_estimation.py` | your own photos |
| 8 | Mon 11/30 | `level2/prompt_generation.py` | `keypoints.json` -> compare with `prompts_*.json` |
| 9 | Tue 12/1 | `evaluation/failure_analysis.py` | `review_example.csv` + `sample_filenames.txt` (rerun on real reviews 12/5) |
| 10 | Wed 12/2 - Thu 12/3 | `level3/owner_identification.py` | team selfies + everyone's photos pooled together |

### Avery

| # | Target | File | Test with |
|---|---|---|---|
| 1 | Tue 11/24 (first) | `common/config.py` | `configs/config.yaml` |
| 2 | Tue 11/24 | `common/morphology.py` | `rough_mask_top.png` |
| 3 | Wed 11/25 | `level1/grabcut_segmentation.py` | `person.png` + `torso_box.json` + `face_box.json`, compare with `mask_top.png` |
| 4 | Wed 11/25 | `common/white_balance.py` | `person_tinted.png` |
| 5 | Thu 11/26 - Fri 11/27 | tune GrabCut + white balance | real T-shirt photos (failures from Asmita's run) |
| 6 | Sat 11/28 - Mon 11/30 | `level2/sam_segmentation.py` | `person.png` + `prompts_*.json` (download the SAM checkpoint by hand until `download_models` is merged) |
| 7 | Tue 12/1 | **JOIN** `level2/pipeline.py` | waits for: pose, prompts, SAM, categorization, morphology, white_balance, color |
| 8 | Wed 12/2 | fix L2 failures | Chloe's `run_level2` outputs on real photos |
| 9 | Thu 12/3 | `level3/representative.py` | `cutouts/` grouped by `cutouts.csv` |
| 10 | Fri 12/4 (if L2 is solid) | **JOIN** `level3/pipeline.py` | waits for: owner ID, L2 pipeline, features, clustering, representative, wardrobe |

### Arun

| # | Target | File | Test with |
|---|---|---|---|
| 1 | Tue 11/24 - Wed 11/25 | `common/color.py` | `person.png` + masks, `cutouts/g03_*` (striped), `person_tinted.png` |
| 2 | Wed 11/25 | `level1/refinement.py` | `person.png` + `rough_mask_top.png` -> `mask_top.png` |
| 3 | Thu 11/26 | `evaluation/mask_metrics.py` | `mask_top.png` vs `rough_mask_top.png` |
| 4 | Fri 11/27 | tune color names | real T-shirt photos vs `garment_log.csv` |
| 5 | Sat 11/28 - Sun 11/29 | `evaluation/metrics_level2.py` | `l2_predictions.csv` + `review_example.csv` + `garment_log_example.csv` |
| 6 | Mon 11/30 - Tue 12/1 | `level3/features.py` | `cutouts/` |
| 7 | Tue 12/1 - Wed 12/2 | `level3/clustering.py` | `cutouts/` + `cutouts.csv` (expect 6 clusters) |
| 8 | Thu 12/3 | run L2 metrics, make the L1 vs L2 table | real L2 outputs + labels |
| 9 | Thu 12/3 - Fri 12/4 | `level3/query.py` | hold one cutout out and query it |
| 10 | Fri 12/4 | `scripts/run_level3.py`, `scripts/query_item.py` | `cutouts/` (call your own modules until the L3 pipeline is ready) |

### Chloe

| # | Target | File | Test with |
|---|---|---|---|
| 1 | Tue 11/24 (first) | `common/io_utils.py` | any fixture image / mask / CSV |
| 2 | Tue 11/24 - Wed 11/25 | real fixture set in `tests/fixtures/real/` | see `tests/fixtures/real/README.md` |
| 3 | Wed 11/25 | `evaluation/dataset.py` | `sample_filenames.txt` + `garment_log_example.csv` |
| 4 | Wed 11/25 | `evaluation/labels.py` | your labeled real photo |
| 5 | Thu 11/26 | `evaluation/metrics_level1.py` | `l1_predictions.csv` + `review_example.csv` + `mask_*.png` |
| 6 | Fri 11/27 | run L1 metrics, make the L1 results table | real L1 outputs + labels |
| 7 | Sat 11/28 - Sun 11/29 | `level2/categorization.py` | `mask_top/bottom/dress.png` + `keypoints.json` |
| 8 | Sun 11/29 | `scripts/download_models.py` | - |
| 9 | Wed 12/2 | `scripts/run_level2.py` | Avery's L2 pipeline on `real/`, then all photos |
| 10 | Thu 12/3 | `level3/wardrobe.py` | entries built by hand from `cutouts.csv` |
| 11 | Fri 12/4 | `evaluation/metrics_level3.py` | `owner_predictions.csv` + `cluster_assignments.csv` |

## Adding data

### Deadlines

| By | What |
|---|---|
| Wed 11/25 | garment log, T-shirt photos (2-3 T-shirts x 5 settings), 5 labeled photos (Level 1) |
| Sun 11/29 | the rest of the outfit photos (about 10 garments x 5-8 settings) (Level 2), enrollment selfie (Level 3) |

### Do we need to label images?

**Almost none.** The ground truth comes from the file name and the garment log, both written when the photo is taken:

| What we need to know | Where it comes from | Labeling? |
|---|---|---|
| which garments are in the photo, plus their category and color | file name + `garment_log.csv` | no |
| setting (for failure analysis) | file name | no |
| **exact garment outline (IoU metric)** | **hand-drawn masks** | **yes: 5 photos per person (~10 min each, under an hour total)** |
| same garment across photos (L3 clustering) | garment ID in the file name | no |
| whose photo it is (L3 owner ID) | person in the file name | no |

### Steps (each person, for your own photos)

1. **Log your garments before shooting.** Pick about 10 garments: at least 2-3 T-shirts for L1, the rest a mix of
   tops, bottoms, and a dress if you have one. Include one patterned item and one pair of similar dark colors
   (navy vs black). Give each one an ID `g01`-`g10` (IDs are per person) and add a row to `data/garment_log.csv`.
   Use only the words in `types.py` (`CATEGORIES`, `COLOR_NAMES`). Fill in `color_2` only for patterned items.

   ```csv
   person,garment_id,category,color,color_2,description
   arun,g01,top,red,,red crew-neck T-shirt
   arun,g03,top,white,black,striped long-sleeve
   ```

2. **Shoot.** T-shirts first (wear them with pants, so the same photos work for L2). Each garment in 5-8 different
   `SETTINGS` (indoor, outdoor, dim, busy, sitting, turned, far).
   - Use portrait orientation. Get at least head to knees in the frame, face visible, one person, nothing covering the garment.
   - Hold a sheet of white paper in a couple of photos (for checking white balance).
   - iPhone: set Camera -> Formats -> **Most Compatible** so photos are JPG, not HEIC.
3. **Name each photo** `<person>_<garments>_<setting>_<NN>.jpg`, listing **every visible garment** joined by `-`:
   `arun_g01-g04_indoor_01.jpg` (T-shirt g01 + jeans g04), `chloe_g07_outdoor_02.jpg` (dress g07).
   `evaluation/dataset.py` rejects names that don't match.
4. **Resize** to a long side of 1280 px, and save with the rotation applied, so masks line up with the image.
5. **Label 5 photos** (see below).
6. **Upload** the photos to the shared drive folder, which mirrors `data/` (`raw/`, `labels/`, `enrollment/`).
   Everyone downloads it into their own `data/`. Photos never go in git. **Commit only** `garment_log.csv` (add your own rows only).
7. **Enrollment selfie (Level 3, by Sun 11/29):** one clear, front-facing selfie -> `data/enrollment/<person>.jpg`.
   Don't reuse it in `raw/`.

All photos are **individual** (one person each, no group photos), so nobody needs to meet in person.
For Level 3, everyone's photos are pooled into one folder, like a camera roll that includes other people.
Owner ID has to keep only the owner's photos before the wardrobe is built.

### Labeling the 5 photos (the only manual labeling)

- **Which photos:** 5 of your T-shirt + pants photos, each in a **different** setting. The same photos are used
  for L1 (top) and L2 (top + bottom).
- **Tool:** [makesense.ai](https://www.makesense.ai). It runs in the browser and the photos stay on your laptop.
  Choose Object Detection -> Polygon, with labels `top`, `bottom`, `dress`.
- **How:** draw one polygon around **each visible garment**, following its edge.
  - Include sleeves and collar.
  - Exclude skin, hair, hands, and bags. If an arm crosses the shirt, leave the arm out.
- **Export** as COCO JSON -> `data/labels/raw/<person>.json`. Then run `evaluation/labels.py` to make
  `data/labels/<photo_stem>__<category>.png`. Upload both to the shared drive.
- Chloe spot-checks the labels by overlaying them on the photos (`common/visualization`).

## Evaluation (addresses TA feedback #1: pass/fail is subjective)

- **Main metric: IoU against hand-labeled masks** on the labeled subset (~20 photos, ~35 garments).
  A garment counts as extracted when IoU >= 0.7 (`evaluation.pass_iou`). Report mean IoU too.
- **Full dataset: pass/fail review** with a written rubric, done by **two reviewers who don't see each
  other's answers**. Report Cohen's kappa so the agreement is measured, not assumed.
  - Pass = the whole garment is in the cutout; less than about 10% of the cutout is skin, background, or another garment; no large holes.
  - Fail = a missing sleeve or leg, two garments merged, the wrong garment, or a large part of the background included.
- Report the IoU of Level 1 vs Level 2 on the same T-shirt photos.

## Color (addresses TA feedback #2)

- **White balance first** (`common/white_balance`, gray-world). Report color accuracy with and without it.
- **Fixed color names:** each CIELAB k-means centroid maps to the nearest of the 13 `COLOR_NAMES` (CIEDE2000).
- **Top 1-3 colors** per garment (`Garment.colors`). This covers patterned garments; the log has `color_2`.
- Metrics: top-1 accuracy, top-3 hit rate, and `color_2` recall for patterned items.

## Changes from the proposal (mention these in the report)

- **No group photos.** The team works remotely, so every photo has one person. Owner ID is tested on all four
  people's photos pooled together (the owner's photos vs everyone else's). Body selection (matching a face to a
  skeleton in group photos) is dropped.
- **Objective segmentation metric** (TA feedback): IoU on hand-labeled masks, plus pass/fail from two reviewers with Cohen's kappa.
- **Color** (TA feedback): white balance, a fixed list of color names (CIEDE2000), and the top 1-3 colors per garment.
