"""Label each mask top, bottom, or dress based on the body regions it covers."""
# Owner: Chloe
# Level: 2
# In:   list of masks + Pose
# Out:  list of (mask, Category)
# Mock: tests/fixtures/mask_top.png, mask_bottom.png, mask_dress.png + keypoints.json

# TODO: torso-only -> top, hips/legs-only -> bottom
# TODO: one connected mask spanning both -> dress
