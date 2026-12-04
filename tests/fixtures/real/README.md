# Real fixture set (owner: Chloe)

One real image from the public dataset that everyone develops against (Haar, MediaPipe, and SAM need a real person).
Keep it under ~1 MB, and only use an image the dataset's license allows us to keep in a private repo.

| File | How to make it | Used by |
|---|---|---|
| `<image>.jpg` | one person, face visible, top visible (from the dataset subset) | everything |
| `<image_stem>__top.png`, `__bottom.png` | the dataset's masks, converted by the import script | grabcut, sam, refinement, color, mask_metrics |
| `face_box.json`, `torso_box.json` | draw boxes by hand (same format as the synthetic ones) | torso_estimation, grabcut |
| `keypoints.json` | Avery runs MediaPipe once in a short script (no project code needed) | prompt_generation, categorization |
