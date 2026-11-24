"""Remove skin from the GrabCut foreground using k-means in CIELAB, then clean up with morphology."""
# Owner: Arun
# Level: 1
# In:   image + rough mask
# Out:  garment mask
# Mock: tests/fixtures/person.png + rough_mask_top.png -> should match mask_top.png

# TODO: cluster foreground LAB pixels, keep dominant cluster
# TODO: common.morphology cleanup
