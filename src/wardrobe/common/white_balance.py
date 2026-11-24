"""White balance correction so lighting doesn't shift color names (run before color.py)."""
# Owner: Avery
# In:   image
# Out:  corrected image (same shape)
# Mock: tests/fixtures/person_tinted.png -> should look like person.png (background near (140,170,150) BGR)

# TODO: gray-world correction
# TODO: config switch (none | gray_world) to report color accuracy with and without it
