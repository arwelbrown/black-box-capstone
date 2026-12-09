import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

import config

PROMISING_FRACTION = config.PROMISING_FRACTION


def fit_svm_classifier(X, y, seed: int, C=1.0, gamma="scale"):
    threshold = np.quantile(y, PROMISING_FRACTION)

    labels = (y <= threshold).astype(int)

    if len(np.unique(labels)) < 2:
        return None

    class_counts = np.bincount(labels, minlength=2)

    use_probability = class_counts.min() >= 5

    svc = SVC(
        kernel="rbf",
        C=C,
        gamma=gamma,
        class_weight="balanced",
        random_state=seed,
    )

    if use_probability:
        # Replaces the deprecated SVC(probability=True). ensemble=False fits one
        # SVC on all data and calibrates its scores with cross-validated
        # sigmoid (Platt) scaling; each class has >= 5 samples, so cv=5 is valid.
        svc = CalibratedClassifierCV(svc, method="sigmoid", cv=5, ensemble=False)

    model = make_pipeline(StandardScaler(), svc)

    model.fit(X, labels)

    return model, use_probability


def svm_promising_score(svm_result, candidates):
    if svm_result is None:
        return np.full(len(candidates), 0.5)

    model, use_probability = svm_result

    if use_probability:
        positive_column = int(np.flatnonzero(model.classes_ == 1)[0])

        return model.predict_proba(candidates)[:, positive_column]

    decision = model.decision_function(candidates)

    decision = np.clip(decision, -30.0, 30.0)

    return 1.0 / (1.0 + np.exp(-decision))

