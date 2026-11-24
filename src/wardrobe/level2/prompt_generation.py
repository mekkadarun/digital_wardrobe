"""Turn keypoints into SAM point prompts: positive on torso and legs, negative on face and hands."""
# Owner: Asmita
# Level: 2
# In:   Pose
# Out:  list[PointPrompts] (upper, lower)
# Mock: tests/fixtures/keypoints.json -> compare with prompts_upper.json / prompts_lower.json

# TODO: upper positives between shoulders and hips
# TODO: lower positives between hips and knees
# TODO: negatives on face and hands
