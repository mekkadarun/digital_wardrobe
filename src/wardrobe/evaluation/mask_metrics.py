"""Objective mask score: IoU against the hand-labeled mask, and pass/fail at IoU >= threshold."""
# Owner: Arun
# In:   predicted mask + label mask
# Out:  iou, passed
# Mock: tests/fixtures/mask_top.png vs rough_mask_top.png (IoU < 1); mask_top vs itself (IoU = 1)

# TODO: IoU
# TODO: pass if IoU >= evaluation.pass_iou (config)
