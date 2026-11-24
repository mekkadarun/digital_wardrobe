"""Load SAM and predict one mask per set of point prompts."""
# Owner: Avery
# Level: 2
# In:   image + PointPrompts
# Out:  mask
# Mock: tests/fixtures/person.png + prompts_upper.json / prompts_lower.json

# TODO: load checkpoint (config), set_image once per photo
# TODO: predict, keep highest-score mask
