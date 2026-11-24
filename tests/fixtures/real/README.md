# Real fixture set (needed on day 1, owner: Chloe)

One real photo that everyone develops against. Its labels double as the format for the evaluation labels.
Get consent from whoever is in the photos; the repo must stay private. Keep each image under ~1 MB (resize the long side to 1280 px).

| File | How to make it | Used by |
|---|---|---|
| `arun_g01-g04_indoor_01.jpg` | one person, T-shirt + pants, face visible, standing | everything |
| `arun_g01-g04_indoor_01__top.png`, `__bottom.png` | hand-drawn polygons -> `evaluation/labels.py` (or any tool, 0/255 PNG) | grabcut, sam, refinement, color, mask_metrics |
| `face_box.json`, `torso_box.json` | draw boxes by hand (same format as the synthetic ones) | torso_estimation, grabcut |
| `keypoints.json` | Asmita runs MediaPipe once in a short script (no project code needed) | prompt_generation, categorization |
| `arun.jpg` + `chloe_*.jpg` | the owner's enrollment selfie + one photo of someone else (Level 3, add by Sun 11/29) | owner_identification |

Label with makesense.ai and export COCO JSON (see "Labeling the 5 photos" in the main README).
