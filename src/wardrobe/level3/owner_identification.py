"""Keep only the owner's photos: embed each face with FaceNet and compare it with the owner's enrollment selfie."""
# Owner: Asmita
# Level: 3
# In:   photo + owner enrollment image
# Out:  OwnerMatch
# Mock: team enrollment selfies + everyone's individual photos pooled together (truth = person in file name)

# TODO: MTCNN detect + InceptionResnetV1 embed
# TODO: owner if distance < threshold (config)
# TODO: no face found (e.g. 'turned') -> not owner, distance = inf
