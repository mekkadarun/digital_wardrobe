"""Name a garment's top 1-3 colors: k-means in CIELAB, each centroid mapped to the nearest name in COLOR_NAMES."""
# Owner: Arun
# In:   white-balanced image + mask
# Out:  colors, color_fractions, color_lab (see Garment)
# Mock: tests/fixtures/person.png + mask_top.png -> [red]; cutouts/g03_*.png -> [white, black]; person_tinted.png after white_balance -> same answers

# TODO: k-means on masked LAB pixels (k from config)
# TODO: reference LAB value for each COLOR_NAMES entry
# TODO: nearest name by CIEDE2000 (skimage.color.deltaE_ciede2000)
# TODO: keep clusters above min fraction, merge same-name clusters, return up to 3
