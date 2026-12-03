import numpy as np
from sklearn.metrics import balanced_accuracy_score, mean_squared_error
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

import config
import gaussian_process
import svm_model
from neural_network import prediction, training
from neural_network.neural_network import CNN_HIDDEN_SIZE

_TUNING_FOLDS = config.TUNING_FOLDS
_GP_TUNING_TRIALS = config.GP_TUNING_TRIALS
_SVM_TUNING_TRIALS = config.SVM_TUNING_TRIALS
_CNN_TUNING_TRIALS = config.CNN_TUNING_TRIALS
_CNN_TUNING_EPOCHS = config.CNN_TUNING_EPOCHS

_GP_SPACE = [
    (length_scale, noise, nu)
    for length_scale in (0.25, 0.5, 1.0, 2.0)
    for noise in (1e-6, 1e-4, 1e-3)
    for nu in (1.5, 2.5)
]

_SVM_SPACE = [
    (C, gamma) for C in (0.1, 1.0, 10.0, 100.0) for gamma in ("scale", 0.1, 1.0)
]

# (learning rate, weight decay, hidden size)
_CNN_SPACE = [
    (0.0005, 0.001, 8),
    (0.001, 0.001, 16),
    (0.003, 0.0001, 16),
    (0.001, 0.01, 32),
]


def _tune_gp(X, y, cv, rng, seed):
    indices = rng.choice(
        len(_GP_SPACE), size=min(_GP_TUNING_TRIALS, len(_GP_SPACE)), replace=False
    )

    best, best_loss = None, np.inf

    for index in indices:
        params = _GP_SPACE[int(index)]
        fold_losses = []

        for train_idx, valid_idx in cv:
            model, scaler = gaussian_process.fit_gp(
                X[train_idx],
                y[train_idx],
                seed=seed,
                length_scale=params[0],
                noise_level=params[1],
                nu=params[2],
            )

            predictions = model.predict(scaler.transform(X[valid_idx]))
            fold_losses.append(mean_squared_error(y[valid_idx], predictions))

        score = float(np.mean(fold_losses))

        if score < best_loss:
            best, best_loss = params, score

    return best, best_loss


def _tune_svm(X, y, rng, seed):
    threshold = np.quantile(y, svm_model.PROMISING_FRACTION)
    labels = (y <= threshold).astype(int)

    indices = rng.choice(
        len(_SVM_SPACE), size=min(_SVM_TUNING_TRIALS, len(_SVM_SPACE)), replace=False
    )

    best, best_score = (1.0, "scale"), -np.inf

    # Skip tuning if a fold cannot contain both classes.
    class_counts = np.bincount(labels, minlength=2)

    if class_counts.min() < 2:
        return best, best_score

    n_splits = min(_TUNING_FOLDS, int(class_counts.min()))
    cv = list(
        StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed).split(
            X, labels
        )
    )

    for index in indices:
        params = _SVM_SPACE[int(index)]
        fold_scores = []

        for train_idx, valid_idx in cv:
            model = make_pipeline(
                StandardScaler(),
                SVC(
                    kernel="rbf",
                    C=params[0],
                    gamma=params[1],
                    class_weight="balanced",
                ),
            )

            model.fit(X[train_idx], labels[train_idx])
            fold_scores.append(
                balanced_accuracy_score(
                    labels[valid_idx], model.predict(X[valid_idx])
                )
            )

        score = float(np.mean(fold_scores))

        if score > best_score:
            best, best_score = params, score

    return best, best_score


def _tune_cnn(X, y, cv, rng, seed):
    indices = rng.choice(
        len(_CNN_SPACE), size=min(_CNN_TUNING_TRIALS, len(_CNN_SPACE)), replace=False
    )

    best = (
        training.CNN_LEARNING_RATE,
        training.CNN_WEIGHT_DECAY,
        CNN_HIDDEN_SIZE,
    )
    best_loss = np.inf

    for index in indices:
        params = _CNN_SPACE[int(index)]
        fold_losses = []

        for fold_number, (train_idx, valid_idx) in enumerate(cv):
            model, scalers = training.fit_cnn_surrogate(
                X[train_idx],
                y[train_idx],
                seed=seed + fold_number,
                epochs=_CNN_TUNING_EPOCHS,
                learning_rate=params[0],
                weight_decay=params[1],
                hidden_size=params[2],
            )

            if model is None:
                fold_losses = []
                break

            predictions = prediction.cnn_predict((model, scalers), X[valid_idx])
            fold_losses.append(mean_squared_error(y[valid_idx], predictions))

        if fold_losses:
            score = float(np.mean(fold_losses))

            if score < best_loss:
                best, best_loss = params, score

    return best, best_loss


def tune_hyperparameters(X, y, seed: int):
    """
    Select surrogate hyperparameters using shuffled K-fold CV.
    Each model is scored only on held-out folds; the selected settings
    are subsequently refitted on the complete available data.
    """
    rng = np.random.default_rng(seed)
    n_splits = min(_TUNING_FOLDS, len(y))

    if n_splits < 2:
        raise ValueError("At least two observations are required for tuning.")

    cv = list(KFold(n_splits=n_splits, shuffle=True, random_state=seed).split(X))

    best_gp, best_gp_loss = _tune_gp(X, y, cv, rng, seed)
    best_svm, best_svm_score = _tune_svm(X, y, rng, seed)
    best_cnn, best_cnn_loss = _tune_cnn(X, y, cv, rng, seed)

    return {
        "gp": best_gp,
        "svm": best_svm,
        "cnn": best_cnn,
        "cv_scores": {
            "gp_mse": best_gp_loss,
            "svm_balanced_accuracy": (
                best_svm_score if np.isfinite(best_svm_score) else None
            ),
            "cnn_mse": best_cnn_loss if np.isfinite(best_cnn_loss) else None,
        },
    }
