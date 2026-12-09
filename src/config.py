"""Single place for the per-round knobs."""

ROUND = 10
EXPECTED_OBSERVATIONS = 19  # minimum expected per function this round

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
