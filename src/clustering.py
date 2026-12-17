"""Cluster lens on the observations: where is the best basin, and how tight?

Used for two things only: generating extra candidates inside the best
cluster's trust region, and explaining each query in cluster terms. The
acquisition blend still decides which candidate is chosen.
"""

from dataclasses import dataclass

import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

import config


@dataclass
class ClusterInfo:
    k: int
    silhouette: float
    labels: np.ndarray
    centers: np.ndarray
    best_label: int
    best_size: int
    best_spread: np.ndarray  # per-dimension std of the best cluster
    reliable: bool  # silhouette passes the gate
    small_best: bool  # best point sits in a tiny cluster (new basin)


def analyse(X, target, seed=0):
    """Cluster X (minimisation target) and describe the best point's cluster."""
    n = len(X)
    k_low, k_high = config.CLUSTER_K_RANGE
    k_high = min(k_high, n - 1)

    if k_high < k_low:
        return None

    best_score, best_km = -1.0, None

    for k in range(k_low, k_high + 1):
        km = KMeans(k, n_init=10, random_state=seed).fit(X)

        if len(set(km.labels_)) < 2:
            continue

        score = silhouette_score(X, km.labels_)

        if score > best_score:
            best_score, best_km = score, km

    if best_km is None:
        return None

    best_idx = int(np.argmin(target))
    label = int(best_km.labels_[best_idx])
    members = X[best_km.labels_ == label]

    return ClusterInfo(
        k=best_km.n_clusters,
        silhouette=float(best_score),
        labels=best_km.labels_,
        centers=best_km.cluster_centers_,
        best_label=label,
        best_size=int(len(members)),
        best_spread=members.std(axis=0),
        reliable=best_score >= config.CLUSTER_MIN_SILHOUETTE,
        small_best=len(members) <= config.SMALL_CLUSTER_SIZE,
    )


def trust_region_multiplier(target):
    """Shrink after an improving round, grow after a stalled one.

    The last row of the data is the most recent query (initial data, then
    history in submission order).
    """
    mult = config.TRUST_REGION_BASE

    if len(target) > 2:
        improved = target[-1] < np.min(target[:-1]) - 1e-12
        mult *= config.TRUST_REGION_SHRINK if improved else config.TRUST_REGION_GROW

    return float(
        np.clip(mult, config.TRUST_REGION_MIN_MULT, config.TRUST_REGION_MAX_MULT)
    )


def sample_box(center, half_width, n, rng):
    low = np.clip(center - half_width, 0.0, 1.0)
    high = np.clip(center + half_width, 0.0, 1.0)
    return rng.uniform(low, high, size=(n, len(center)))


def cluster_candidates(info, X, target, n_pool, rng):
    """Return (candidates, source) for the best cluster's trust region.

    source is "new_basin" (tight box on the best point), "trust_region" (box
    around the best cluster's centroid and best point), or empty if no
    clustering rule applies.
    """
    empty = np.empty((0, X.shape[1])), np.empty(0, dtype=object)

    if info is None:
        return empty

    best_x = X[int(np.argmin(target))]
    spread = info.best_spread

    if info.small_best:
        half = np.maximum(
            config.NEW_BASIN_HALF_WIDTH_MULT * spread,
            config.TRUST_REGION_MIN_HALF_WIDTH,
        )
        n = int(n_pool * config.NEW_BASIN_FRACTION)
        return sample_box(best_x, half, n, rng), np.full(n, "new_basin", dtype=object)

    if not info.reliable:
        return empty

    mult = trust_region_multiplier(target)
    half = np.maximum(mult * spread, config.TRUST_REGION_MIN_HALF_WIDTH)
    centroid = info.centers[info.best_label]
    n = int(n_pool * config.TRUST_REGION_FRACTION)
    half_n = n // 2

    # Half the box is centred on the cluster centroid, half on the best point,
    # so it covers both the cluster's trend and its current optimum.
    pts = np.vstack(
        [
            sample_box(centroid, half, half_n, rng),
            sample_box(best_x, half, n - half_n, rng),
        ]
    )
    return pts, np.full(n, "trust_region", dtype=object)


def explain_point(info, X, x):
    """Cluster facts about a chosen query: which cluster, how far, how big."""
    if info is None:
        return {"cluster_note": "no clustering (too few points)"}

    d = np.linalg.norm(info.centers - x, axis=1)
    nearest = int(np.argmin(d))
    best_c = info.centers[info.best_label]
    sizes = np.bincount(info.labels, minlength=info.k)

    return {
        "cluster_k": info.k,
        "cluster_silhouette": info.silhouette,
        "cluster_reliable": bool(info.reliable),
        "query_cluster": nearest,
        "query_cluster_size": int(sizes[nearest]),
        "query_to_centroid": float(d[nearest]),
        "query_in_best_cluster": nearest == info.best_label,
        "query_to_best_centroid": float(np.linalg.norm(x - best_c)),
        "best_cluster_size": info.best_size,
        "best_cluster_new_basin": bool(info.small_best),
    }
