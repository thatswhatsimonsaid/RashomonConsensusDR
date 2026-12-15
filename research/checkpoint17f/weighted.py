"""Source-weighted forms of aggregators that already take weights.

Uniform calls stay in python_aggregators.py. These wrappers are used only
when the protocol asks for objective-balanced weights.
"""

from __future__ import annotations

import numpy as np
from scipy.linalg import orthogonal_procrustes
from scipy.sparse.csgraph import connected_components

from python_aggregators import _center_scale
from redr.baselines import classical_mds
from redr.controlled import weighted_mean
from redr.metrics import knn_indices


def _normalize(weights: np.ndarray) -> np.ndarray:
    weights = np.asarray(weights, dtype=float)
    total = float(weights.sum())
    if total <= 0:
        raise ValueError("weights must sum to a positive number")
    return weights / total


def procrustes_oneshot_weighted(views: list[np.ndarray], weights: np.ndarray) -> tuple[np.ndarray, dict]:
    weights = _normalize(weights)
    embedding = weighted_mean(views, weights)
    return np.asarray(embedding, dtype=float), {
        "method_applied": "procrustes_oneshot_weighted",
        "reference": "highest weight",
        "weights": "passed through redr.controlled.weighted_mean",
        "converged": True,
        "cap_hit": False,
    }


def procrustes_gpa_weighted(
    views: list[np.ndarray],
    weights: np.ndarray,
    tolerance: float = 1e-8,
    max_iter: int = 100,
) -> tuple[np.ndarray, dict]:
    weights = _normalize(weights)
    originals = [_center_scale(view) for view in views]
    mean = originals[int(np.argmax(weights))].copy()
    delta = None
    iteration = 0
    for iteration in range(1, max_iter + 1):
        aligned = []
        for view in originals:
            rotation, _ = orthogonal_procrustes(view, mean)
            aligned.append(view @ rotation)
        stacked = np.stack(aligned, axis=0)
        updated = _center_scale(np.tensordot(weights, stacked, axes=(0, 0)))
        delta = float(np.sqrt(np.mean((updated - mean) ** 2)))
        mean = updated
        if delta < tolerance:
            break
    return mean, {
        "method_applied": "procrustes_gpa_weighted",
        "iterations": iteration,
        "delta": delta,
        "converged": bool(delta is not None and delta < tolerance),
        "cap_hit": False,
        "weights": "normalized source weights on the aligned views",
    }


def averaged_distance_mds_weighted(views: list[np.ndarray], weights: np.ndarray) -> tuple[np.ndarray, dict]:
    weights = _normalize(weights)
    matrices = []
    for view in views:
        distance = np.linalg.norm(view[:, None, :] - view[None, :, :], axis=2)
        upper = distance[np.triu_indices(len(view), 1)]
        scale = float(upper.mean()) if len(upper) else 1.0
        distance = distance / max(scale, 1e-12)
        np.fill_diagonal(distance, 0.0)
        matrices.append(distance)
    stacked = np.stack(matrices, axis=0)
    averaged = np.tensordot(weights, stacked, axes=(0, 0))
    averaged = 0.5 * (averaged + averaged.T)
    np.fill_diagonal(averaged, 0.0)
    return classical_mds(averaged, n_components=2), {
        "method_applied": "averaged_distance_mds_weighted",
        "weights": "normalized source weights",
        "converged": True,
        "cap_hit": False,
    }


def mean_affinity_spectral_weighted(views: list[np.ndarray], weights: np.ndarray, k: int = 10) -> tuple[np.ndarray, dict]:
    weights = _normalize(weights)
    affinities = []
    n = len(views[0])
    for view in views:
        distance = np.linalg.norm(view[:, None, :] - view[None, :, :], axis=2)
        neighbors = knn_indices(view, k)
        rows = np.arange(n)[:, None]
        neighbor_distance = distance[rows, neighbors]
        sigma = float(np.median(neighbor_distance[:, -1]))
        affinity = np.zeros((n, n), dtype=float)
        affinity[rows, neighbors] = np.exp(-(neighbor_distance ** 2) / (2.0 * max(sigma, 1e-12) ** 2))
        affinity = 0.5 * (affinity + affinity.T)
        np.fill_diagonal(affinity, 0.0)
        affinities.append(affinity)
    stacked = np.stack(affinities, axis=0)
    averaged = np.tensordot(weights, stacked, axes=(0, 0))
    averaged = 0.5 * (averaged + averaged.T)
    np.fill_diagonal(averaged, 0.0)
    adjacency = averaged > 0
    n_components, _labels = connected_components(adjacency, directed=False)
    degree = averaged.sum(axis=1)
    inverse = np.zeros_like(degree)
    positive = degree > 1e-12
    inverse[positive] = 1.0 / np.sqrt(degree[positive])
    normalized = (inverse[:, None] * averaged) * inverse[None, :]
    values, vectors = np.linalg.eigh(np.eye(n) - normalized)
    usable = np.where(values > 1e-8)[0]
    if len(usable) < 2:
        raise RuntimeError(f"spectral embedding has {len(usable)} usable eigenvectors")
    return vectors[:, usable[:2]], {
        "method_applied": "mean_affinity_spectral_weighted",
        "components": int(n_components),
        "weights": "normalized source weights",
        "converged": True,
        "cap_hit": False,
    }
