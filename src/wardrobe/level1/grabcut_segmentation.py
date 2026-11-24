"""Run GrabCut starting from the torso rectangle. The face is marked as definite background."""
# Owner: Avery
# Level: 1
# In:   image + torso BBox + face BBox
# Out:  rough foreground mask
# Mock: tests/fixtures/person.png + torso_box.json + face_box.json (compare to mask_top.png)

# TODO: init mask from rect, face -> GC_BGD
# TODO: cv2.grabCut N iterations (config)
