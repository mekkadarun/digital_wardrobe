# Digital Wardrobe - EECE 5639 (Fall 2026)

Extract each garment from a photo of a person and name its category and colors.
Arun Mekkad, Avery Liu, Chloe Kessinger

- **Level 1:** the T-shirt: face detection -> torso box -> GrabCut -> skin removal -> color.
- **Level 2:** every garment: pose -> SAM point prompts -> top / bottom / dress -> color.
- Level 3 (wardrobe across photos) is dropped. See "Changes from the proposal".

## Setup

```bash
python3 -m venv .venv && source .venv/bin/activate  # Python 3.10-3.12
pip install -r requirements.txt
pip install -e .
python scripts/download_models.py                    # SAM + pose model -> models/
pytest                                               # everything should pass
```

## Schedule

| Dates | Goal | Done when |
|---|---|---|
| Fri 12/4 - Sat 12/5 | **Level 1 end to end**, dataset imported | `run_level1` runs on the dataset subset; L1 metrics table made |
| Sat 12/5 - Sun 12/6 | **Level 2 end to end** | `run_level2` runs on the same images; L1 vs L2 table made |
| Mon 12/7 | failure analysis, figures, slides, rehearsal | slides final |
| Tue 12/8 | **Presentation** | |
| by Fri 12/18 | **Report** | |

## How we work in parallel

1. **Contracts first.** [`src/wardrobe/common/types.py`](src/wardrobe/common/types.py) defines every object passed between
   modules (`BBox`, `Pose`, `PointPrompts`, `Garment`, ...), the image/mask/coordinate conventions, the
   allowed category/color words, and every CSV's columns. Code to these and nothing else.
   Changing `types.py` needs a PR approved by all three of us.
2. **Every file has a header:** `Owner`, `Level`, `In`, `Out`, and `Mock`.
   `Mock` says which file in [`tests/fixtures/`](tests/fixtures/) lets you build and test it **without waiting for anyone**.
3. **Only edit files you own.** Need a change in someone else's file? Tell them, or open a PR and tag them.
4. **Git:** one branch per module (`avery/pose`), open a PR into `main`, then merge it. Never commit images or model weights.
5. **A module is done** when `tests/test_<module>.py` passes and the PR is merged.
   Tests must not need model weights or the dataset to run (skip them if the file is missing).
6. **Short text check-in every day:** what you merged, and anything blocking you.
7. **Pipelines and evaluation talk through CSVs** (`*_COLUMNS` in `types.py`), so metrics can be finished
   before any pipeline runs.

## Who owns what

| Level | Arun | Avery | Chloe |
|---|---|---|---|
| **1** | `face_detection`, `torso_estimation`, `refinement` (done), **`level1/pipeline`**, `run_level1` | `grabcut_segmentation` (done) | `evaluation/dataset` (done), `metrics_level1` (done) |
| **2** | `metrics_level2` | `pose_estimation`, `prompt_generation`, `sam_segmentation`, **`level2/pipeline`** | `categorization`, `run_level2` |
| **Shared** | `common/color` (done), `evaluation/mask_metrics` (done), `common/visualization`, `evaluation/failure_analysis`, `download_models` / `download_dataset` / `import_dataset` (done) | `common/config` (done), `common/morphology` (done), `common/white_balance`, `evaluation/review_tool` | `common/io_utils` (done), `evaluation/labels` (done), color tagging |

**Bold** = integration: connects finished modules.

## Work order (12/4 to 12/8)

Work down your own list from top to bottom. Every step tests against `tests/fixtures/`, so nobody waits on anyone;
only the JOIN steps need other people's merged files.

### Arun

| # | Target | Task | Test with |
|---|---|---|---|
| 1 | Fri 12/4 | `level1/face_detection.py` (Haar cascade) | a few dataset images |
| 2 | Fri 12/4 | `level1/torso_estimation.py` | `face_box.json` -> `torso_box.json` |
| 3 | Sat 12/5 | **JOIN** `level1/pipeline.py` + `scripts/run_level1.py` | waits for: face, torso, grabcut, white_balance, refinement, color (all but face/torso are merged) |
| 4 | Sat 12/5 | `common/visualization.py` (done) | `person.png` + masks, boxes, `keypoints.json` |
| 5 | Sat 12/5 - Sun 12/6 | `evaluation/metrics_level2.py` | `l2_predictions.csv` + `review_example.csv` + `garment_log_example.csv` |
| 6 | Mon 12/7 | `evaluation/failure_analysis.py` (Level 1 done), final L1 vs L2 table | real outputs |

### Avery

| # | Target | Task | Test with |
|---|---|---|---|
| 1 | Fri 12/4 | merge `white_balance`; fix `test_sam_segmentation.py` (real test function, skip if no checkpoint) | `person_tinted.png`, `prompts_*.json` |
| 2 | Fri 12/4 - Sat 12/5 | `level2/pose_estimation.py` (MediaPipe Pose Landmarker) | a few dataset images |
| 3 | Sat 12/5 | `level2/prompt_generation.py` | `keypoints.json` -> compare with `prompts_*.json` |
| 4 | Sun 12/6 | **JOIN** `level2/pipeline.py` | waits for: pose, prompts, SAM, categorization, morphology, white_balance, color |
| 5 | Mon 12/7 | `evaluation/review_tool.py` (pass/fail review for kappa) | `cutouts/`, then the L1/L2 outputs |
| 6 | Mon 12/7 | fix L2 failures | Chloe's `run_level2` outputs |

### Chloe

| # | Target | Task | Test with |
|---|---|---|---|
| 1 | Fri 12/4 - Sat 12/5 | tag colors in `data/color_labels.csv`; make `metrics_level1` read ground truth from `dataset_index.csv` + `color_labels.csv` (instead of file names + garment log) | `data/` after `import_dataset.py` (see "Data") |
| 2 | Sat 12/5 | `level2/categorization.py` | `mask_top/bottom/dress.png` + `keypoints.json` |
| 3 | Sat 12/5 | run L1 metrics, make the L1 results table | Arun's `run_level1` outputs |
| 4 | Sun 12/6 | `scripts/run_level2.py` | Avery's L2 pipeline on the dataset subset |

## Data

We use a **public dataset** instead of shooting and labeling our own photos:
[Eye_And_600_Combine_Dataset v2](https://universe.roboflow.com/naeem-khan/eye_and_600_combine_dataset/dataset/2)
(Roboflow Universe, **CC BY 4.0**, cite it in the slides and report). 785 photos of people, pixel-level polygon labels
for shirt / jacket / pants / dress. The ground truth is drawn by someone else, so it's more objective (TA feedback #1).

```bash
export ROBOFLOW_API_KEY=...          # your own free key: app.roboflow.com -> Settings -> API Keys (never commit it)
python scripts/download_dataset.py   # -> data/roboflow/ (52 MB)
python scripts/import_dataset.py     # -> data/raw/, data/labels/, data/dataset_index.csv, data/color_labels.csv
```

- **Classes:** shirt + jacket -> `top`, pants -> `bottom`, dress -> `dress`.
- **Masks:** `data/labels/<image_stem>__<category>.png` (0/255), the names `mask_metrics` and `metrics_level1` read.
- **Test sets** (`data/dataset_index.csv`): faces are counted with MediaPipe, not our Haar detector, so a Haar miss
  counts as a Level 1 failure instead of silently dropping the image.
  - Level 1: exactly one face, a labeled top, no dress (375 images)
  - Level 2: exactly one face (495 images)
  - The index also stores MediaPipe's face box, a reference for checking `face_detection`.
- **Colors** aren't in the dataset. `data/color_labels.csv` has hand-checked colors (`COLOR_NAMES` only) for
  80 garments, one per image: 64 are Level 1 tops (4-6 per color), the rest dresses and bottoms for Level 2.
  Shades whose name is debatable (salmon, turquoise, maroon, cream, olive) were left out on purpose.
- **Limits** (say these in the report): studio / store photos (clean backgrounds, good light), so harder settings
  (dim, busy, sitting) are rare; only some garments per image are labeled, so we score labeled garments only.
- `dataset_index.csv` and `color_labels.csv` are committed (text only). Images, masks, and the download stay out of git.

## Evaluation (addresses TA feedback #1: pass/fail is subjective)

- **Main metric: IoU against the dataset's masks.** A garment counts as extracted when IoU >= 0.7
  (`evaluation.pass_iou`). Report mean IoU, precision, and recall too (`evaluation/mask_metrics.py`).
- **Pass/fail review** on a sample, with a written rubric, by **two reviewers who don't see each other's answers**.
  Report Cohen's kappa so the agreement is measured, not assumed.
  - Pass = the whole garment is in the cutout; less than about 10% of the cutout is skin, background, or another garment; no large holes.
  - Fail = a missing sleeve or leg, two garments merged, the wrong garment, or a large part of the background included.
- Report the IoU of Level 1 vs Level 2 on the same images.

## Color (addresses TA feedback #2)

- **White balance** (`common/white_balance`, gray-world) was measured, not assumed: on this studio-lit dataset it
  lowers color accuracy, so the default is `none` (see "Results so far" under Running Level 1). When turned on,
  the cast is estimated from the non-garment pixels, because a garment filling the frame looks like a color cast.
- **Fixed color names:** each CIELAB k-means centroid maps to the nearest of the 13 `COLOR_NAMES` (CIEDE2000).
- **Top 1-3 colors** per garment (`Garment.colors`). This covers patterned garments.
- Metrics: top-1 accuracy, top-3 hit rate, and second-color recall for patterned items.

## Changes from the proposal (mention these in the report)

- **Level 3 dropped** (owner identification, wardrobe clustering, new-item query). The team went from four
  members to three, so we focused on doing Levels 1 and 2 well.
- **Public dataset instead of our own photos.** Larger test set with independent pixel-level ground truth.
- **Objective segmentation metric** (TA feedback): IoU on labeled masks, plus pass/fail from two reviewers with Cohen's kappa.
- **Color** (TA feedback): white balance, a fixed list of color names (CIEDE2000), and the top 1-3 colors per garment.

## Running Level 1

Level 1 finds the T-shirt from the face: **Haar face -> torso box (5 x 3 face sizes) -> GrabCut -> skin removal +
mask cleanup -> white balance -> color names.**

### 1. One-time setup

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt && pip install -e .
export ROBOFLOW_API_KEY=...            # your own key: app.roboflow.com -> Settings -> API Keys
python scripts/download_dataset.py     # -> data/roboflow/
python scripts/import_dataset.py       # -> data/raw/, data/labels/, data/dataset_index.csv
```

### 2. Run it

```bash
python scripts/run_level1.py                      # Level 1 test set (375 images), ~10 min on 14 workers
python scripts/run_level1.py --limit 20           # quick try
python scripts/run_level1.py --input data/raw/rf_train_0005.jpg   # one image
python scripts/run_level1.py --white-balance gray_world --output outputs/level1_gw   # color with white balance (TA #2)
```

`--workers N` sets the number of parallel processes (default: CPU count - 2). Settings live in
`configs/config.yaml` (`level1:` section).

### 3. Score it

```bash
python -m wardrobe.evaluation.mask_metrics outputs/level1/masks --category top \
    --index data/dataset_index.csv --level 1 --quiet --save outputs/level1
```

This scores every image in the Level 1 test set; an image with no prediction counts as IoU 0. Score only after a
full run (after `--limit 20`, the other 355 images count as misses).

```bash
python -m wardrobe.evaluation.color_accuracy outputs/level1/l1_predictions.csv --save
```

Color accuracy against `data/color_labels.csv`, on the labeled tops the pipeline found: top-1 (the main color is
right), top-3 (it is anywhere in the 1-3 predicted colors), color_2 recall (two-color garments), and a per-color
table showing what each color was called when wrong.

### 4. See the results

Everything is in `outputs/level1/` (not in git):

| File | What's in it |
|---|---|
| `cutouts/<image>.png` | the extracted garment on white (compare with `data/raw/<image>.jpg`) |
| `masks/<image>__top.png` | the predicted mask (white = garment); the true one is `data/labels/<image>__top.png` |
| `l1_predictions.csv` | per image: garment found (1/0) and its top 1-3 color names |
| `l1_details.csv` | per image: the step that failed (`face` / `torso` / `mask` / blank), face and torso boxes, seconds |
| `per_garment_scores.csv` | per image: IoU, precision, recall, passed (IoU >= 0.7) |
| `summary_scores.csv` | the mean scores for the whole set |
| `color_scores.csv` | per labeled top: true color(s), predicted colors, top-1 / top-3 hit |
| `color_by_color.csv` | per color: how many labeled, top-1 / top-3 hits, what it was called when wrong |

```bash
xdg-open outputs/level1/cutouts        # browse the cutouts
```

- **Precision** low = skin or background leaked into the cutout. **Recall** low = part of the garment is missing.
- Sort `per_garment_scores.csv` by `iou` to find the worst cases, then look them up in `l1_details.csv`.

### 5. Failure analysis and figures

```bash
python -m wardrobe.evaluation.failure_analysis      # needs the two --save scoring steps above
```

Writes `outputs/level1/failure_analysis/`:

| File | What's in it |
|---|---|
| `breakdown.csv` | how many images fall in each category below, and their mean IoU |
| `per_image.csv` | category, IoU, precision, recall, and reference face size for every image |
| `face_size.csv` | Haar miss rate and pass rate by face size (thirds of the images) |
| `examples_<category>.jpg` | 4 random images per category: photo + face / torso boxes, mask vs truth, cutout + colors |
| `best.jpg` | the 4 highest-IoU results |
| `color_confusion.png` | labeled color vs predicted color (from `color_scores.csv`) |

In the figures, yellow = Haar face, blue = MediaPipe reference face, cyan = torso box, green = predicted mask,
magenta = true outline. The drawing helpers (`overlay_mask`, `draw_box`, `draw_pose`, `draw_prompts`, `panel`,
`grid`, `garment_view`) are in `common/visualization.py` for Level 2 figures too.

### 6. Results so far (375 images)

| Set | Images | Mean IoU | Precision | Recall | Pass (IoU >= 0.7) |
|---|---|---|---|---|---|
| all | 375 | 0.606 | 0.74 | 0.65 | 58% |
| valid split (never tuned on) | 62 | 0.615 | 0.72 | 0.68 | 61% |
| face found | 313 | 0.726 | 0.89 | 0.78 | 69% |

- **Face detection is the bottleneck:** Haar finds no usable face in 62 images (turned heads, sunglasses,
  small faces). When it does find the face, 69% of tops pass.
- **GrabCut splits some garments:** a white top on a light wall, or a two-color jacket where only one half is kept.
- **Why images fail** (`failure_analysis`; each image gets one category):

  | Category | Images | Share | Mean IoU |
  |---|---|---|---|
  | pass (IoU >= 0.7) | 217 | 58% | 0.83 |
  | no face found | 62 | 17% | 0 |
  | wrong face (logo, knee, forehead) | 12 | 3% | 0.18 |
  | mask too small | 3 | 1% | 0 |
  | missing parts (half a jacket, a sleeve) | 41 | 11% | 0.53 |
  | extra background (pants, wall) | 23 | 6% | 0.54 |
  | borderline (precision and recall >= 0.7) | 13 | 3% | 0.67 |
  | both low | 4 | 1% | 0.34 |

- **Face size matters:** Haar misses 26% of faces in the smallest third of images (face < 16% of image width)
  vs 11-12% in the rest. The largest third (close-ups) passes less often (54% vs 72% in the middle third): the
  torso box runs off the bottom edge in 10 of them (2-3 in the other thirds) and more masks pick up background.
- **Tuning** (on train-split images only): torso box 3 x 3 -> 5 x 3 face sizes (sleeves were cut off; taller boxes
  pull in the pants), and the face must be in the top 40% of the image (plain "largest face" often picked a hand
  or a fabric pattern).

**Color** (58 labeled tops the pipeline found, out of 64):

| White balance | Top-1 | Top-3 | Color_2 recall (12 two-color) |
|---|---|---|---|
| none (default) | 0.78 | 0.90 | 0.58 |
| gray-world, cast from non-garment pixels | 0.71 | 0.79 | 0.58 |
| gray-world, cast from whole image | 0.53 | 0.71 | 0.58 |

- **Gray-world hurts here:** the photos are studio-lit and already neutral, and a garment that fills the frame
  looks like a color cast, so whole-image gray-world turned 5 of 6 green tops "gray". Estimating the cast from
  the non-garment pixels fixes most of that, but skin in those pixels still pushes purple toward blue.
- **Always right:** black, white, gray, red. **Weakest:** orange (called red or beige), pink (called white or
  gray when pale), brown (dark brown called black). Each color has only 4-6 tops, so one miss is ~20% of a color.
- Secondary colors can change between runs (a cluster near the 15% cutoff), so top-3 varies by about +-0.02.

### Tests

```bash
pytest                                 # all modules, synthetic fixtures (no dataset or weights needed)
pytest tests/test_level1_pipeline.py   # Level 1 end to end on the fixture photo
```

## Running Level 2

Level 2 finds every garment, not just the T-shirt: **MediaPipe pose -> point prompts (upper body, lower body) ->
SAM -> mask cleanup -> top / bottom / dress -> white balance -> color names.** One cutout per garment.

### 1. One-time setup

Same as Level 1 (venv, `pip install`, dataset import), plus the model weights:

```bash
python scripts/download_models.py      # -> models/pose_landmarker_full.task (~9 MB), models/sam_vit_b_01ec64.pth (~375 MB)
```

Model paths and the SAM size are in `configs/config.yaml` (`level2:` section). Color settings and white balance are
shared with Level 1 unless `level2:` overrides them.

### 2. Run it

```bash
python scripts/run_level2.py --input data/raw/rf_train_0005.jpg    # one image
python scripts/run_level2.py --input data/raw --output outputs/level2   # a folder (every photo in it)
python -m wardrobe.level2.pipeline data/raw/rf_train_0005.jpg outputs/level2_try   # quick look, one image
```

- `--stop-on-error` crashes on the first failing photo instead of skipping it (skipped photos go in `l2_failures.txt`).
- `run_level2.py` runs **every photo in the folder**. It does not filter to the Level 2 test set or take `--limit`, so
  to try a few images, point `--input` at a small folder or a single file. Photos outside the test set are ignored
  by the metrics.
- SAM on CPU is slow. Expect much longer per image than Level 1.

### 3. Score it

```bash
python -m wardrobe.evaluation.metrics_level2 outputs/level2 --save
python -m wardrobe.evaluation.metrics_level2 outputs/level2 --only-predicted   # after a partial run
```

Scores every labeled garment of the Level 2 test set (495 images). An image with no prediction counts as IoU 0, so
only score a full run, or use `--only-predicted` for a partial one.

- **Segmentation:** each labeled garment is matched to one predicted mask by IoU (one-to-one, whatever category
  was predicted), then scored like Level 1: IoU, precision, recall, pass at IoU >= 0.7. A garment with no match
  counts as IoU 0. Reported per category (top / bottom / dress), along with the found rate (IoU >= 0.5).
- **Category accuracy:** over garments that were found (IoU >= 0.5), so "pants segmented well but called a dress"
  is a category error, not a mask error. Printed with a top / bottom / dress confusion table
  (rows = labeled, columns = predicted).
- **Extra garments** (predicted, no label) are reported but not counted as errors: the dataset labels only
  some garments per image.
- **Color:** same scoring as Level 1 (top-1 / top-3), on the matched garment's colors.
- **Level 1 vs Level 2:** IoU and pass rate on the tops of the images in both test sets. Needs
  `outputs/level1/per_garment_scores.csv` from the Level 1 scoring step; the table is skipped if it is missing.

With `--save`, the tables are written to the run folder (see the file table below).

### 4. See the results

Everything is in `outputs/level2/` (not in git):

| File | What's in it |
|---|---|
| `cutouts/<image>__<i>_<category>.png` | the extracted garment on white, one per garment found |
| `masks/<image>__<i>_<category>.png` | the predicted mask (white = garment); the true one is `data/labels/<image>__<category>.png` |
| `l2_predictions.csv` | per garment: photo, garment index, category, top 1-3 color names |
| `l2_failures.txt` | photos the pipeline crashed on |
| `l2_garment_scores.csv` | (with `--save`) per labeled garment: IoU, precision, recall, passed, found, category correct |
| `l2_summary.csv`, `l2_category_confusion.csv` | (with `--save`) the per-category table and the confusion matrix |
| `l2_color_scores.csv` | (with `--save`) per labeled garment: true color(s), predicted colors, top-1 / top-3 hit |
| `l2_vs_l1.csv` | (with `--save`) the Level 1 vs Level 2 comparison |

### 5. Results so far (495 images, 595 labeled garments)

| Category | Garments | Mean IoU | Precision | Recall | Pass (IoU >= 0.7) | Found (IoU >= 0.5) | Category accuracy |
|---|---|---|---|---|---|---|---|
| top | 375 | 0.839 | 0.914 | 0.895 | 82.4% | 92.0% | 95.1% |
| bottom | 106 | 0.662 | 0.726 | 0.698 | 63.2% | 74.5% | 92.4% |
| dress | 114 | 0.752 | 0.876 | 0.865 | 69.3% | 92.1% | 80.0% |
| all | 595 | 0.790 | 0.873 | 0.854 | 76.5% | 88.9% | 91.7% |

Category confusion on found garments (rows = labeled, columns = predicted):

| | top | bottom | dress |
|---|---|---|---|
| top | 328 | 0 | 17 |
| bottom | 0 | 73 | 6 |
| dress | 13 | 8 | 84 |

**Level 1 vs Level 2 on the same 375 tops:**

| | Mean IoU | Precision | Recall | Pass (IoU >= 0.7) |
|---|---|---|---|---|
| Level 1 | 0.606 | 0.74 | 0.65 | 58% |
| Level 2 | 0.839 | 0.914 | 0.895 | 82.4% |

In a separate image-by-image comparison against a fresh Level 1 run (mean IoU 0.604, within 0.002 of the table),
Level 2 had the higher IoU (by more than 0.05) on 260 of the 375 tops and the lower on 59. The other 56 were
within 0.05. Precision and recall both improve, so Level 2 leaks less skin and background into the cutout and also loses
less of the garment.

- **Tops work best:** 82.4% pass, and 92.0% are found.
- **Bottoms are the weakest segmentation:** only 74.5% are found and 63.2% pass (mean IoU 0.662). The ones that
  are found are labeled correctly 92.4% of the time.
- **Dresses are found about as often as tops (92.1%) but are the hardest to label:** category accuracy is 80.0%.
  Of 105 found dresses, 13 were called a top and 8 a bottom.
- **Tops are never called bottoms, and bottoms are never called tops.** Every top error is a top called a dress
  (17 of 345), and every bottom error is a bottom called a dress (6 of 79).
- **114 extra predicted garments** matched no label. These are not counted as errors, because the dataset labels
  only some garments in each image.
- Why bottoms are missed more often has not been investigated yet.

**Color** (71 labeled garments found, of the 80 in `color_labels.csv`):

| Top-1 | Top-3 | Color_2 recall (13 two-color garments) |
|---|---|---|
| 0.789 | 0.887 | 0.308 |

Colors with at least one wrong call in the run (colors not listed had no errors or are not in the output we
recorded):

| Color | Right | Wrong ones called |
|---|---|---|
| orange | 2/5 | red x2, yellow x1 |
| green | 4/5 | white x1 |
| blue | 6/7 | navy x1 |
| navy | 4/6 | black x1, gray x1 |
| purple | 3/5 | gray x1, blue x1 |
| pink | 4/6 | white x2 |
| brown | 2/5 | black x2, gray x1 |
| beige | 4/5 | brown x1 |

- Top-1 and top-3 are close to Level 1's on tops (0.78 and 0.90), but this set also includes bottoms and dresses
  and has 71 garments instead of 58, so they are not directly comparable.
- **Second-color recall is low (0.308, n=13).** With so few two-color garments, a single garment moves it by about
  8 points.
- Each color has only 5-7 labeled garments, so one miss moves a color's score by 15-20%.

### Known limits

- **Categories come from where the mask sits relative to the hips** (image y only), so the person should be roughly
  upright. Sitting or lying photos can be labeled wrong.
- If the pose can't be used (shoulders hidden), the pipeline falls back to labeling by prompt region
  (upper -> top, lower -> bottom), so such a photo is kept but a dress can't be recognized.
- SAM's upper and lower prompts often return the same dress; overlapping dresses are merged, and tops or bottoms
  inside a dress are dropped.
- Masks under 0.5% of the photo are treated as noise and discarded.
