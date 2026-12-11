"""Aggregators that read candidate embeddings and do not use the ambient sample.

One-shot Procrustes is the historical weighted mean. Generalized Procrustes
iterates that alignment. They are separate methods.
"""

from __future__ import annotations

import numpy as np
from scipy.linalg import orthogonal_procrustes
from scipy.sparse.csgraph import connected_components
from sklearn.decomposition import PCA

from redr.baselines import classical_mds
from redr.controlled import weighted_mean
from redr.metrics import knn_indices


def _center_scale(embedding: np.ndarray) -> np.ndarray:
    centered = np.asarray(embedding, dtype=float)
    centered = centered - centered.mean(axis=0)
    scale = float(np.sqrt(np.mean(np.sum(centered * centered, axis=1))))
    return centered / max(scale, 1e-12)


def procrustes_oneshot(views: list[np.ndarray]) -> tuple[np.ndarray, dict]:
    """Historical weighted mean: one alignment of every view to the first, then the average."""
    weights = np.ones(len(views), dtype=float)
    embedding = weighted_mean(views, weights)
    return np.asarray(embedding, dtype=float), {
        "iterations": 1,
        "reference": "first view, because uniform weights leave argmax at index 0",
        "reflections": True,
        "scale": "display_align centers each view and divides by its root-mean-square norm",
    }


def procrustes_gpa(views: list[np.ndarray], tolerance: float = 1e-8, max_iter: int = 100) -> tuple[np.ndarray, dict]:
    """Gower's generalized Procrustes mean. Uniform weights, reflections allowed."""
    originals = [_center_scale(view) for view in views]
    mean = originals[0].copy()
    delta = None
    iteration = 0
    for iteration in range(1, max_iter + 1):
        aligned = []
        for view in originals:
            rotation, _ = orthogonal_procrustes(view, mean)
            aligned.append(view @ rotation)
        updated = _center_scale(np.mean(aligned, axis=0))
        delta = float(np.sqrt(np.mean((updated - mean) ** 2)))
        mean = updated
        if delta < tolerance:
            break
    return mean, {
        "iterations": iteration,
        "delta": delta,
        "tolerance": tolerance,
        "max_iter": max_iter,
        "converged": bool(delta is not None and delta < tolerance),
        "reflections": True,
        "scale": "each view and the mean have root-mean-square norm 1",
    }


def averaged_distance_mds(views: list[np.ndarray]) -> tuple[np.ndarray, dict]:
    """Classical MDS of the mean of mean-normalized Euclidean distance matrices."""
    matrices = []
    for view in views:
        distance = np.linalg.norm(view[:, None, :] - view[None, :, :], axis=2)
        upper = distance[np.triu_indices(len(view), 1)]
        scale = float(upper.mean()) if len(upper) else 1.0
        distance = distance / max(scale, 1e-12)
        np.fill_diagonal(distance, 0.0)
        matrices.append(distance)
    averaged = np.mean(matrices, axis=0)
    averaged = 0.5 * (averaged + averaged.T)
    np.fill_diagonal(averaged, 0.0)
    return classical_mds(averaged, n_components=2), {
        "normalization": "each view divided by its mean off-diagonal distance",
        "weights": "uniform",
        "embedding": "double centering, negative eigenvalues clipped",
    }


def mean_affinity_spectral(views: list[np.ndarray], k: int = 10) -> tuple[np.ndarray, dict]:
    """Spectral embedding of the mean symmetric kNN affinity.

    Each view builds a directed kNN Gaussian affinity. The bandwidth is the
    median distance to the k-th neighbor. Symmetrization is the arithmetic
    mean of the directed matrix and its transpose. Views are then averaged
    with equal weight. The embedding uses the symmetric normalized Laplacian.
    Eigenvalues below 1e-8 are treated as the disconnected-graph null space
    and are not used as coordinates. A result is still returned when the
    graph has several components, and the component count is recorded. The
    call fails only when two coordinates cannot be formed.
    """
    affinities = []
    sigmas = []
    n = len(views[0])
    for view in views:
        distance = np.linalg.norm(view[:, None, :] - view[None, :, :], axis=2)
        neighbors = knn_indices(view, k)
        rows = np.arange(n)[:, None]
        neighbor_distance = distance[rows, neighbors]
        sigma = float(np.median(neighbor_distance[:, -1]))
        sigmas.append(sigma)
        affinity = np.zeros((n, n), dtype=float)
        bandwidth = max(sigma, 1e-12)
        affinity[rows, neighbors] = np.exp(-(neighbor_distance ** 2) / (2.0 * bandwidth ** 2))
        affinity = 0.5 * (affinity + affinity.T)
        np.fill_diagonal(affinity, 0.0)
        affinities.append(affinity)
    averaged = np.mean(affinities, axis=0)
    averaged = 0.5 * (averaged + averaged.T)
    np.fill_diagonal(averaged, 0.0)
    adjacency = averaged > 0
    n_components, labels = connected_components(adjacency, directed=False)
    degree = averaged.sum(axis=1)
    isolated = int(np.sum(degree <= 1e-12))
    inverse = np.zeros_like(degree)
    positive = degree > 1e-12
    inverse[positive] = 1.0 / np.sqrt(degree[positive])
    normalized = (inverse[:, None] * averaged) * inverse[None, :]
    laplacian = np.eye(n) - normalized
    values, vectors = np.linalg.eigh(laplacian)
    usable = np.where(values > 1e-8)[0]
    info = {
        "k": k,
        "sigma_median_per_view": sigmas,
        "symmetrization": "arithmetic mean of the directed affinity and its transpose",
        "normalization": "symmetric normalized Laplacian",
        "components": int(n_components),
        "isolated_points": isolated,
        "null_eigenvalues": int(np.sum(values <= 1e-8)),
    }
    if len(usable) < 2:
        raise RuntimeError(f"spectral embedding has {len(usable)} usable eigenvectors")
    chosen = usable[:2]
    info["eigenvalues"] = [float(values[index]) for index in chosen]
    return vectors[:, chosen], info


def concat_pca(views: list[np.ndarray]) -> tuple[np.ndarray, dict]:
    """Center and RMS-scale each view, concatenate, then take two principal components."""
    parts = [_center_scale(view) for view in views]
    wide = np.hstack(parts)
    model = PCA(n_components=2, svd_solver="full")
    embedding = model.fit_transform(wide)
    return embedding, {
        "view_scale": "centered, root-mean-square norm 1",
        "pca": "sklearn PCA, full SVD, centers the concatenated matrix again",
        "explained_variance_ratio": [float(value) for value in model.explained_variance_ratio_],
    }
