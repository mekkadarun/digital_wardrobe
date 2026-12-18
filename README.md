# Digital Wardrobe

Course project for EECE 5639 Computer Vision, Fall 2026, Northeastern University.
Arun Mekkad, Avery Liu, Chloe Kessinger.

Digital Wardrobe takes a photo of a person and finds each garment they are wearing. For each garment it gives a
clean cutout, a category (top, bottom or dress), and up to three color names. The project has two levels:

- **Level 1, classical methods:** finds the top using the face as an anchor, with no trained models.
- **Level 2, learned models:** finds every garment, using body pose and the Segment Anything Model (SAM).

## How it works

### Level 1: face → torso → GrabCut → color

1. **Face:** OpenCV's Haar cascade finds the face. Among the faces it finds, the largest one whose center is in
   the top 40% of the photo is kept.
2. **Torso box:** a box 5 face widths wide and 3 face heights tall is placed below the face.
3. **GrabCut:** the box seeds GrabCut (5 iterations), with the face marked as background.
4. **Skin removal:** the foreground is clustered in CIELAB (k-means, k = 4). Clusters close to the face's skin
   color (CIEDE2000 < 12) are removed.
5. **Cleanup:** morphological opening and closing keep the largest connected region and fill small holes.
6. **Color names:** garment pixels are clustered in CIELAB (k = 4). Each cluster is named with the nearest of 13
   reference colors (CIEDE2000), and up to 3 names covering at least 15% of the garment each are reported.

### Level 2: pose → SAM prompts → category → color

1. **Pose:** MediaPipe Pose Landmarker finds 33 body keypoints.
2. **Prompts:** the keypoints become point prompts for SAM:
   - upper body: positive points on the torso
   - lower body: positive points on the hips, thighs and shins
   - negative points: the hands (both prompts) and the face (upper prompt only)
3. **Segmentation:** SAM (ViT-B) returns one mask per prompt, and the mask with the highest score is kept.
4. **Category:** each mask is called a top, bottom or dress depending on how far it reaches above and below the
   hip line. Overlapping dresses are merged.
5. **Color names:** each garment is named the same way as in Level 1.

## Data

The project uses the public [Eye_And_600_Combine_Dataset v2](https://universe.roboflow.com/naeem-khan/eye_and_600_combine_dataset/dataset/2)
from Roboflow Universe (CC BY 4.0). It has 785 fashion photos with hand-drawn polygon outlines of shirts, jackets,
pants and dresses. Shirts and jackets are merged into "top", and pants become "bottom".

- **Level 1 test set:** 375 photos with exactly one face, an outlined top, and no dress.
- **Level 2 test set:** 495 photos with exactly one face.
- **Color labels:** the dataset has none, so the team labeled the colors of 80 garments by hand
  ([data/color_labels.csv](data/color_labels.csv)).

## Evaluation

- **Segmentation:** each predicted mask is compared with the dataset outline using intersection over union
  (IoU), precision and recall. A garment passes at IoU ≥ 0.7.
- **Matching (Level 2):** labeled garments are matched one-to-one to predicted masks with the Hungarian
  algorithm. A garment counts as found at IoU ≥ 0.5.
- **Category accuracy:** measured over found garments only.
- **Color:** scored with three measures:
  - top-1: the main predicted color is right
  - top-3: the labeled color is anywhere in the predicted names
  - second-color recall: the second color of a two-color garment is found

## Results

### Level 1 (375 tops)

| Set | Mean IoU | Precision | Recall | Pass (IoU ≥ 0.7) |
| --- | --- | --- | --- | --- |
| All photos | 0.606 | 0.74 | 0.65 | 57.9% |
| Held-out valid split (62) | 0.615 | 0.72 | 0.68 | 61% |
| Face found (313) | 0.726 | 0.89 | 0.78 | 69% |

- **Faces are the bottleneck.** Face problems cause 74 of the 158 failures: Haar finds no face in 62 photos and
  the wrong face in 12.
- **GrabCut causes most of the other failures.** Because it separates garment from background by color alone, it
  loses part of two-color garments and pulls in backgrounds that match the garment.
- **Color, on the 58 labeled tops found:**
  - Without white balance: top-1 0.78, top-3 0.90, second color 7 of 12.
  - With gray-world white balance, color got worse (top-1 0.69 or 0.55, depending on which pixels estimate the
    cast). White balance is therefore off by default.

### Level 2 (495 photos, 595 labeled garments)

| Category | Mean IoU | Precision | Recall | Pass (IoU ≥ 0.7) | Category accuracy |
| --- | --- | --- | --- | --- | --- |
| Top (375) | 0.839 | 0.914 | 0.895 | 82.4% | 95.1% |
| Bottom (106) | 0.662 | 0.726 | 0.698 | 63.2% | 92.4% |
| Dress (114) | 0.752 | 0.876 | 0.865 | 69.3% | 80.0% |
| All (595) | 0.790 | 0.873 | 0.854 | 76.5% | 91.7% |

- **Tops are never called bottoms, and bottoms are never called tops.** Every category error involves a dress.
- **Bottoms are the weakest segmentation.** The usual causes are legs that get no prompts (knees hidden) and leg
  masks that merge with the shoes or background.
- **Median time per photo:** Level 2 takes 0.9 s on an RTX 4060 laptop GPU; Level 1 takes 7.7 s on CPU.

### Level 1 vs Level 2 (same 375 tops)

| | Mean IoU | Precision | Recall | Pass (IoU ≥ 0.7) |
| --- | --- | --- | --- | --- |
| Level 1 | 0.606 | 0.74 | 0.65 | 58% |
| Level 2 | 0.839 | 0.914 | 0.895 | 82.4% |

Level 2 fixes 125 of Level 1's 158 failures. It also breaks 33 photos that Level 1 got right.

## Limitations

- The photos are mostly studio and store shots with clean backgrounds and good light. Harder settings, such as dim
  light, busy backgrounds or seated poses, are rare.
- The dataset outlines only some garments in each photo, so only outlined garments are scored.
- Level 2 decides the category from where the mask sits relative to the hips, so the person should be roughly
  upright.
- Each color has only 4–7 labeled garments, so per-color accuracy is noisy.

## Repository layout

```text
src/wardrobe/
  level1/       face detection, torso box, GrabCut, skin removal, Level 1 pipeline
  level2/       pose, prompt generation, SAM, categorization, Level 2 pipeline
  common/       shared types, config, color naming, white balance, morphology, visualization
  evaluation/   dataset import, mask and color metrics, Level 2 matching, failure analysis
scripts/        download the dataset and models, run Level 1 and Level 2
configs/        config.yaml with all parameters
tests/          unit tests on synthetic fixtures (no dataset or model weights needed)
```

## Running it

The commands below need Python 3.10–3.12 and a free Roboflow API key for the dataset download. Images, masks and
model weights are not stored in the repository.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt && pip install -e .
pytest

export ROBOFLOW_API_KEY=...            # your own key
python scripts/download_dataset.py     # dataset -> data/roboflow/
python scripts/import_dataset.py       # photos, masks and test-set index -> data/
python scripts/download_models.py      # pose model and SAM ViT-B -> models/

python scripts/run_level1.py                                          # Level 1 -> outputs/level1/
python scripts/run_level2.py --input data/raw --output outputs/level2 # Level 2 -> outputs/level2/

python -m wardrobe.evaluation.mask_metrics outputs/level1/masks --category top \
    --index data/dataset_index.csv --level 1 --save outputs/level1
python -m wardrobe.evaluation.color_accuracy outputs/level1/l1_predictions.csv --save
python -m wardrobe.evaluation.metrics_level2 outputs/level2 --save
```

All parameters are in [configs/config.yaml](configs/config.yaml).
