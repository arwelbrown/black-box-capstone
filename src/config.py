"""Single place for the per-round knobs."""

ROUND = 11
EXPECTED_OBSERVATIONS = 20  # minimum expected per function this round

SEED = 42
TUNING_SEED = 2026

# False for minimisation; True for maximisation.
MAXIMISE = False

# Per-function overrides, e.g. {5: True}. Functions not listed use MAXIMISE.
# Set these from the task definition, not from the query trends: the queries
# are chosen to move in the assumed direction, so their trend cannot reveal it.
MAXIMISE_BY_FUNCTION = {5: True}


def is_maximised(function_id):
    return MAXIMISE_BY_FUNCTION.get(function_id, MAXIMISE)


# ------------------------------------------
# Exploration vs exploitation ("decoding")
# ------------------------------------------
# EI exploration margin: larger xi favours uncertain regions over the
# incumbent best (0.0 reproduces earlier rounds).
EI_XI = 0.0

# Hybrid acquisition weights (renormalised if the CNN is unavailable).
WEIGHT_EI = 0.50
WEIGHT_LINEAR = 0.05
WEIGHT_SVM = 0.20
WEIGHT_CNN = 0.25

# Fraction of the best observed points treated as "promising" by the SVM.
PROMISING_FRACTION = 0.30

# ------------------------------------------
# Scaling
# ------------------------------------------
N_CANDIDATES = 100_000

# CNN size and training budget.
CNN_CHANNELS = (16, 32)
CNN_HIDDEN_SIZE = 16
CNN_EPOCHS = 500
CNN_LEARNING_RATE = 0.001
CNN_WEIGHT_DECAY = 0.001

# Cross-validated hyperparameter search budget.
TUNING_FOLDS = 4
GP_TUNING_TRIALS = 12
SVM_TUNING_TRIALS = 12
CNN_TUNING_TRIALS = 4
CNN_TUNING_EPOCHS = 150

# Gradient-guided candidate generation.
GRADIENT_FRACTION = 0.30
GRADIENT_STEPS = 30
GRADIENT_STEP_SIZE = 0.03

# ------------------------------------------
# Clustering lens (round 11 onwards)
# ------------------------------------------
# k-means with k chosen by silhouette score over this range.
CLUSTER_K_RANGE = (2, 5)

# Below this silhouette score the clusters are treated as unreliable and the
# trust-region candidates are skipped.
CLUSTER_MIN_SILHOUETTE = 0.30

# Share of the candidate pool drawn from the best cluster's trust region
# (taken from the uniform-random share).
TRUST_REGION_FRACTION = 0.30

# Trust-region half-width = multiplier x per-dimension std of the best cluster
# (floored). The multiplier shrinks when the latest query improved the best
# value and grows when it did not.
TRUST_REGION_BASE = 1.0
TRUST_REGION_SHRINK = 0.7
TRUST_REGION_GROW = 1.3
TRUST_REGION_MIN_MULT = 0.4
TRUST_REGION_MAX_MULT = 2.0
TRUST_REGION_MIN_HALF_WIDTH = 0.02

# A best point that sits in a cluster this small is treated as a newly found
# basin and sampled intensively (this does not depend on the silhouette gate:
# a lone far-away best is evidence in itself).
SMALL_CLUSTER_SIZE = 5
NEW_BASIN_FRACTION = 0.50
NEW_BASIN_HALF_WIDTH_MULT = 1.0
