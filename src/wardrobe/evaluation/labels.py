"""Convert hand-drawn polygons (COCO JSON exported from makesense.ai) into mask PNGs in data/labels/."""
# Owner: Chloe
# In:   data/labels/raw/<person>.json
# Out:  data/labels/<photo_stem>__<category>.png
# Mock: tests/fixtures/real/ (once the real photo is labeled)

# TODO: parse polygons per category
# TODO: rasterize to 0/255 PNG, name with LABEL_MASK_PATTERN
