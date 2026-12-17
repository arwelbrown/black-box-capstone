from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

import acquisition
import clustering
import config
import data
import gaussian_process
import linear_regression
import svm_model
import tuning
from neural_network import input_gradients, prediction, training

_GRADIENT_FRACTION = config.GRADIENT_FRACTION
_N_CANDIDATES = config.N_CANDIDATES
_SEED = config.SEED
_TUNING_SEED = config.TUNING_SEED

_WEIGHT_EI = config.WEIGHT_EI
_WEIGHT_SVM = config.WEIGHT_SVM
_WEIGHT_LINEAR = config.WEIGHT_LINEAR
_WEIGHT_CNN = config.WEIGHT_CNN


def format_query(x):
    return "-".join(f"{value:.6f}" for value in x)


def check_direction(function_id, maximise):
    """Flag functions whose queries are not beating the initial data.

    This cannot say which direction is correct (queries are chosen to move in
    the assumed direction, so their trend is circular). It only reports whether
    the current assumption has paid off, and what the opposite one would say.
    """
    y_initial, y_history = data.outputs_by_source(function_id)

    if len(y_history) == 0:
        return

    sign = -1.0 if maximise else 1.0
    initial_best = np.min(sign * y_initial)
    beaten = int(np.sum(sign * y_history < initial_best - 1e-12))
    word = "maximise" if maximise else "minimise"
    other_all = np.concatenate([y_initial, y_history])
    other_best = np.min(other_all) if maximise else np.max(other_all)

    print(
        f"Direction check ({word}): {beaten}/{len(y_history)} history queries "
        f"beat the best initial value {sign * initial_best:.4g}."
    )

    if beaten == 0 and len(y_history) >= 5:
        print(
            f"  WARNING: no improvement over the initial data. Either "
            f"'{word}' is the wrong direction for this function or it is hard. "
            f"Opposite direction would give a best of {other_best:.4g}. "
            f"Confirm against the task definition and set "
            f"config.MAXIMISE_BY_FUNCTION if needed."
        )


def describe_cluster(e):
    """Cluster-terms reading of a chosen query."""
    if "query_cluster" not in e:
        return e.get("cluster_note", "no cluster info")

    where = (
        "in the best cluster"
        if e["query_in_best_cluster"]
        else f"in cluster {e['query_cluster']} (not the best one)"
    )
    basin = ", best point is a small new basin" if e["best_cluster_new_basin"] else ""
    quality = "" if e["cluster_reliable"] else ", clusters weak"

    return (
        f"cluster view: {where} (n={e['query_cluster_size']}), "
        f"{e['query_to_centroid']:.2f} from its centroid and "
        f"{e['query_to_best_centroid']:.2f} from the best centroid, "
        f"k={e['cluster_k']} silhouette {e['cluster_silhouette']:.2f}{basin}{quality}; "
        f"candidate from {e['candidate_source']}"
    )


def describe_choice(e):
    """One-line plain-English reading of why the query was chosen."""
    drivers = sorted(
        (k for k in ("ei", "linear", "svm", "cnn") if e.get(f"{k}_weight", 0) > 0),
        key=lambda k: e[f"{k}_contribution"],
        reverse=True,
    )

    labels = {
        "ei": "GP expected improvement",
        "linear": "linear trend",
        "svm": "SVM promising-region",
        "cnn": "CNN prediction",
    }

    # Exploring = far from any past query; exploiting = close to known data.
    mode = "exploratory" if e["nearest_observation_distance"] > 0.15 else "exploitative"

    return (
        f"{mode} (nearest past query {e['nearest_observation_distance']:.3f} away); "
        f"main drivers: {labels[drivers[0]]}, {labels[drivers[1]]}; "
        f"GP expects {e['gp_pred_mean']:.4g} ± {e['gp_pred_std']:.2g} "
        f"vs best so far {e['best_observed']:.4g}; {describe_cluster(e)}"
    )


def propose_next(
    X, y, maximise: bool = False, n_candidates: int = _N_CANDIDATES, seed: int = _SEED
):
    if X.ndim != 2 or len(X) != len(y):
        raise ValueError("X and y have incompatible shapes.")

    if len(y) < 2:
        raise ValueError("At least two observations are required.")

    if n_candidates < 1:
        raise ValueError("n_candidates must be positive.")

    rng = np.random.default_rng(seed)

    # Convert maximisation into minimisation.
    target = -np.asarray(y, dtype=float) if maximise else np.asarray(y, dtype=float)

    # Tune model hyperparameters using cross-validation, then refit
    # each surrogate on all observations using the selected settings.
    tune = tuning.tune_hyperparameters(X, target, seed=seed + _TUNING_SEED)

    gp_params = tune["gp"]
    gp, gp_scaler = gaussian_process.fit_gp(
        X,
        target,
        seed=seed,
        length_scale=gp_params[0],
        noise_level=gp_params[1],
        nu=gp_params[2],
    )

    linear_model = linear_regression.fit_linear_model(X, target)

    svm_params = tune["svm"]
    svm_result = svm_model.fit_svm_classifier(
        X, target, seed=seed, C=svm_params[0], gamma=svm_params[1]
    )

    cnn_params = tune["cnn"]
    cnn_result = training.fit_cnn_surrogate(
        X,
        target,
        seed=seed,
        learning_rate=cnn_params[0],
        weight_decay=cnn_params[1],
        hidden_size=cnn_params[2],
    )

    # Cluster lens: find the best point's cluster and draw extra candidates
    # from its trust region (or a tight box if it is a newly found basin).
    cluster_info = clustering.analyse(X, target, seed=seed)

    cluster_cands, cluster_src = clustering.cluster_candidates(
        cluster_info, X, target, n_candidates, rng
    )

    # Generate mixed candidate pool; the cluster share comes out of the
    # uniform-random share so the pool size is unchanged.
    n_gradient = (
        int(n_candidates * _GRADIENT_FRACTION) if cnn_result[0] is not None else 0
    )

    n_random = max(n_candidates - n_gradient - len(cluster_cands), 0)

    random_candidates = input_gradients.generate_candidates(n_random, X.shape[1], rng)

    parts = [random_candidates, cluster_cands]
    sources = [np.full(n_random, "random", dtype=object), cluster_src]

    if n_gradient > 0:
        gradient_candidates = input_gradients.generate_gradient_candidates(
            cnn_result, X, target, n_gradient, rng
        )
        parts.append(gradient_candidates)
        sources.append(np.full(len(gradient_candidates), "gradient", dtype=object))

    candidates = np.vstack(parts)
    sources = np.concatenate(sources)

    # Remove previously evaluated candidates.
    tree = cKDTree(X)

    distances, _ = tree.query(candidates, k=1)

    keep = distances > 1e-10
    candidates = candidates[keep]
    sources = sources[keep]

    if len(candidates) == 0:
        raise RuntimeError("No candidates remain.")

    # 1. Gaussian Process Expected Improvement.
    y_best = np.min(target)

    ei = gaussian_process.expected_improvement(candidates, gp, gp_scaler, y_best)

    ei_score = acquisition.minmax_scale(ei)

    # 2. Linear regression.
    linear_prediction = linear_model.predict(candidates)

    linear_score = acquisition.minmax_scale(
        np.max(linear_prediction) - linear_prediction
    )

    # 3. SVM promising-region score.
    svm_score = svm_model.svm_promising_score(svm_result, candidates)

    # 4. CNN predicted objective.
    cnn_prediction = prediction.cnn_predict(cnn_result, candidates)

    if cnn_prediction is None:
        cnn_score = np.zeros(len(candidates))

        cnn_weight = 0.0

    else:
        cnn_score = acquisition.minmax_scale(np.max(cnn_prediction) - cnn_prediction)

        cnn_weight = _WEIGHT_CNN

    # Normalise active acquisition weights.
    weights = np.array(
        [_WEIGHT_EI, _WEIGHT_LINEAR, _WEIGHT_SVM, cnn_weight], dtype=float
    )

    if np.any(weights < 0) or weights.sum() <= 0:
        raise ValueError("Invalid acquisition weights.")

    weights /= weights.sum()

    # Combined acquisition score.
    score = (
        weights[0] * ei_score
        + weights[1] * linear_score
        + weights[2] * svm_score
        + weights[3] * cnn_score
    )

    best_idx = int(np.argmax(score))
    chosen = candidates[best_idx : best_idx + 1]

    # Explain the choice: what each model said about the chosen point and
    # how much each contributed to the final score.
    gp_mean, gp_std = gaussian_process.predict_with_uncertainty(chosen, gp, gp_scaler)
    nearest_distance = float(tree.query(chosen, k=1)[0][0])

    names = ["ei", "linear", "svm", "cnn"]
    scores = [ei_score, linear_score, svm_score, cnn_score]

    explanation = {
        "gp_pred_mean": float(gp_mean[0] * (-1 if maximise else 1)),
        "gp_pred_std": float(gp_std[0]),
        "best_observed": float(y_best * (-1 if maximise else 1)),
        "nearest_observation_distance": nearest_distance,
        "candidates_scored": int(len(candidates)),
        "candidate_source": str(sources[best_idx]),
    }

    explanation.update(clustering.explain_point(cluster_info, X, chosen[0]))

    for name, weight, component in zip(names, weights, scores):
        explanation[f"{name}_weight"] = float(weight)
        explanation[f"{name}_score"] = float(component[best_idx])
        explanation[f"{name}_contribution"] = float(weight * component[best_idx])

    explanation["reading"] = describe_choice(explanation)

    return (
        candidates[best_idx],
        float(score[best_idx]),
        svm_result,
        cnn_result,
        tune,
        explanation,
    )


# ==========================================
# MAIN EXECUTION
# ==========================================

query_results = []

for i in range(1, 9):
    print("\n" + "=" * 50)
    print(f"FUNCTION {i}")
    print("=" * 50)

    try:
        X, y = data.load_all_data(i)

        print(f"Number of observations: {len(y)}")

        if len(y) < config.EXPECTED_OBSERVATIONS:
            print(
                f"WARNING: Expected at least "
                f"{config.EXPECTED_OBSERVATIONS} observations, "
                f"but found {len(y)}."
            )

        maximise = config.is_maximised(i)

        print(f"Objective: {'maximise' if maximise else 'minimise'}")

        check_direction(i, maximise)

        # Identify current best observation.
        if maximise:
            best_idx = np.argmax(y)

        else:
            best_idx = np.argmin(y)

        best_x = X[best_idx]
        best_y = y[best_idx]

        print(f"Current best output: {best_y:.6f}")

        # Generate next query.
        x_next, score, svm_result, cnn_result, tune, why = propose_next(
            X, y, maximise=maximise, n_candidates=_N_CANDIDATES, seed=_SEED + i
        )

        query = format_query(x_next)

        print("\nCurrent best input:")
        print(best_x)

        print("\nRecommended next input:")
        print(x_next)

        print("\nFormatted query:")
        print(query)

        print(f"\nAcquisition score: {score:.6f}")

        print("\nSelected hyperparameters:")
        print(f"  GP (length scale, noise, nu): {tune['gp']}")
        print(f"  SVM (C, gamma): {tune['svm']}")
        print(f"  CNN (learning rate, weight decay, hidden size): {tune['cnn']}")
        print(f"  Cross-validation scores: {tune['cv_scores']}")

        print("\nWhy this query:")
        print(f"  {why['reading']}")

        for name in ("ei", "linear", "svm", "cnn"):
            print(
                f"  {name:>6}: weight {why[name + '_weight']:.2f} x "
                f"score {why[name + '_score']:.3f} = "
                f"{why[name + '_contribution']:.3f}"
            )

        print("SVM:", "Fitted" if svm_result is not None else "Unavailable")

        print("PyTorch CNN:", "Fitted" if cnn_result[0] is not None else "Unavailable")

        query_results.append(
            {
                "function": i,
                "observations": len(y),
                "best_output": best_y,
                "query": query,
                "acquisition_score": score,
                "gp_hyperparameters": str(tune["gp"]),
                "svm_hyperparameters": str(tune["svm"]),
                "cnn_hyperparameters": str(tune["cnn"]),
                "cv_scores": str(tune["cv_scores"]),
                **why,
            }
        )

    except Exception as exc:
        print(f"ERROR: Function {i} failed: {exc}")

# ==========================================
# SAVE AND DISPLAY RESULTS
# ==========================================

if query_results:
    results_df = pd.DataFrame(query_results)

    print("\n" + "=" * 50)
    print(f"ROUND {config.ROUND} QUERY SUMMARY")
    print("=" * 50)

    print(
        results_df[["function", "observations", "best_output", "query"]].to_string(
            index=False
        )
    )

    # Persist the full rationale so each round's choices can be audited later.
    results_dir = Path(__file__).resolve().parent.parent / "results"
    results_dir.mkdir(exist_ok=True)
    out_path = results_dir / f"round_{config.ROUND}_queries.csv"
    results_df.to_csv(out_path, index=False)
    print(f"\nRationale saved to {out_path}")

else:
    print("No queries were successfully generated.")
