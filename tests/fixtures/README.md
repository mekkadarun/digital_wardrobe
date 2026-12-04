# Test fixtures (synthetic stand-ins, so nobody waits on anyone)

| File | Stands in for | Used by |
|---|---|---|
| `person.png` | a photo (480x640, red T-shirt, navy pants) | grabcut, color, refinement, sam, visualization |
| `person_tinted.png` | same photo with a warm color cast | white_balance, color |
| `mask_top.png`, `mask_bottom.png`, `mask_dress.png` | ground-truth / SAM masks | color, categorization, grabcut check |
| `rough_mask_top.png` | GrabCut output (includes neck, arms, noise, a hole) | refinement, morphology |
| `face_box.json` | face_detection output | torso_estimation, grabcut |
| `torso_box.json` | torso_estimation output | grabcut |
| `keypoints.json` | pose_estimation output (one Pose) | prompt_generation, categorization |
| `prompts_upper.json`, `prompts_lower.json` | prompt_generation output | sam_segmentation |
| `cutouts/` | garment cutouts on white (6 garments x 3 brightness variants) | color, review_tool |
| `sample_filenames.txt` | photo names (one invalid) | dataset, failure_analysis |
| `garment_log_example.csv` | capture log | dataset, metrics |
| `review_example.csv`, `l1_predictions.csv`, `l2_predictions.csv` | review (2 reviewers) + pipeline outputs | metrics_level1/2, review_tool |

**Two kinds of fixtures:**
- **Synthetic (this folder):** exact known answers (the shirt *is* red, the dress *is* a dress), made-up
  edge cases, fast unit tests. Doesn't trigger Haar or MediaPipe.
- **Real (`real/`):** one image from the public dataset shared by everybody, for anything that needs a real face,
  body, or lighting. See `real/README.md`.
