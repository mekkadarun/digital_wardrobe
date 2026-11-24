"""Level 2 metrics: per-garment IoU/success, category accuracy, color accuracy, improvement over Level 1."""
# Owner: Arun
# Level: 2
# In:   L2 masks + label masks + L2 predictions CSV + review CSV + garment log
# Out:  metrics dict
# Mock: tests/fixtures/l2_predictions.csv + review_example.csv + garment_log_example.csv + mask_*.png

# TODO: per-garment IoU + success on labeled subset
# TODO: category accuracy + confusion matrix
# TODO: color top-1 / top-3 (same as L1)
# TODO: L1 vs L2 IoU on the same T-shirt photos
# TODO: runnable as `python -m wardrobe.evaluation.metrics_level2`, prints + saves the table to outputs/
