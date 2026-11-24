"""Level 1 metrics: mask IoU (labeled subset), success rate, color accuracy, reviewer agreement."""
# Owner: Chloe
# Level: 1
# In:   L1 masks + label masks + L1 predictions CSV + review CSV + garment log
# Out:  metrics dict
# Mock: tests/fixtures/l1_predictions.csv + review_example.csv + garment_log_example.csv + mask_*.png

# TODO: mean IoU + success rate (IoU >= pass_iou) on labeled subset
# TODO: color top-1 accuracy and top-3 hit rate
# TODO: color_2 recall for patterned garments
# TODO: pass/fail rate + Cohen's kappa between reviewers (sklearn)
# TODO: runnable as `python -m wardrobe.evaluation.metrics_level1`, prints + saves the table to outputs/
