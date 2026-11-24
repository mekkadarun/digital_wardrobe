"""Level 3 metrics: owner ID precision/recall, cluster purity, ARI, and wardrobe count error."""
# Owner: Chloe
# Level: 3
# In:   owner predictions CSV + cluster CSV + garment log
# Out:  metrics dict
# Mock: tests/fixtures/owner_predictions.csv + cluster_assignments.csv

# TODO: owner ID precision / recall (truth: person in file name == owner)
# TODO: purity + adjusted Rand index
# TODO: count error per person
# TODO: runnable as `python -m wardrobe.evaluation.metrics_level3`, prints + saves the table to outputs/
