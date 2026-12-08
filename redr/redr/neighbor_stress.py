"""A fixed neighbor-stress objective with an optional PCA-alignment penalty.

The attractive and repulsive terms are the dimension-reduction loss. The
penalty is Sun, Huang, Parikh, and Rudin's PCA alignment on non-neighbor
pairs, (1 - cosine)^2, and it is not part of the loss used for membership.
Different penalty weights are different objectives. Their losses are not
pooled. The latent coordinates are not an input.
"""

from __future__ import annotations

import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from redr.metrics import knn_indices


def _non_neighbors(neighbors: np.ndarray, n_negative: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n, k = neighbors.shape
    chosen = np.empty((n, n_negative), dtype=int)
    for i in range(n):
        banned = set(neighbors[i].tolist())
        banned.add(i)
        pool = [j for j in range(n) if j not in banned]
        chosen[i] = rng.choice(pool, size=n_negative, replace=False)
    return chosen


def _gradients(
    coordinates: np.ndarray,
    neighbors: np.ndarray,
    negatives: np.ndarray,
    pca_target: np.ndarray,
    penalty: float,
) -> np.ndarray:
    gradient = np.zeros_like(coordinates)
    attractive = coordinates[:, None, :] - coordinates[neighbors]
    gradient += 2.0 * attractive.sum(axis=1)
    np.add.at(gradient, neighbors.reshape(-1), (-2.0 * attractive).reshape(-1, 2))
    repulsive = coordinates[:, None, :] - coordinates[negatives]
    squared = np.sum(repulsive * repulsive, axis=2) + 1e-8
    repulsive_gradient = (-2.0 / (1.0 + squared) ** 2)[..., None] * repulsive
    gradient += repulsive_gradient.sum(axis=1)
    np.add.at(gradient, negatives.reshape(-1), (-repulsive_gradient).reshape(-1, 2))
    if penalty > 0:
        reference = pca_target[:, None, :] - pca_target[negatives]
        reference_norm = np.linalg.norm(reference, axis=2) + 1e-8
        source_norm = np.sqrt(squared)
        cosine = np.clip(np.sum(repulsive * reference, axis=2) / (source_norm * reference_norm), -1.0, 1.0)
        d_loss_d_cosine = -2.0 * (1.0 - cosine)
        unit_source = repulsive / source_norm[..., None]
        unit_reference = reference / reference_norm[..., None]
        d_cosine = (unit_reference - cosine[..., None] * unit_source) / source_norm[..., None]
        alignment = (penalty * d_loss_d_cosine)[..., None] * d_cosine
        gradient += alignment.sum(axis=1)
        np.add.at(gradient, negatives.reshape(-1), (-alignment).reshape(-1, 2))
    return gradient


def dr_loss(coordinates: np.ndarray, neighbors: np.ndarray, negatives: np.ndarray) -> float:
    """Neighbor stress without the alignment penalty."""
    attractive = coordinates[:, None, :] - coordinates[neighbors]
    repulsive = coordinates[:, None, :] - coordinates[negatives]
    attraction = float(np.sum(attractive * attractive))
    repulsion = float(np.sum(1.0 / (1.0 + np.sum(repulsive * repulsive, axis=2))))
    return (attraction + repulsion) / coordinates.shape[0]


def fit_neighbor_stress(
    observations: np.ndarray,
    k: int = 15,
    penalty: float = 0.0,
    init_seed: int = 0,
    negative_seed: int = 0,
    steps: int = 180,
    step_size: float = 0.04,
    n_negative: int = 12,
) -> tuple[np.ndarray, float]:
    """Return the embedding and the penalty-free loss.

    ``negative_seed`` fixes the repulsion sample for a dataset. Init seeds of
    one objective must share it, or their losses are not comparable.
    """
    observations = np.asarray(observations, dtype=float)
    n = observations.shape[0]
    neighbors = knn_indices(observations, k)
    negatives = _non_neighbors(neighbors, n_negative, negative_seed)
    pca_target = PCA(n_components=2, random_state=0).fit_transform(StandardScaler().fit_transform(observations))
    generator = np.random.default_rng(init_seed)
    coordinates = generator.normal(scale=0.01, size=(n, 2))
    for step in range(steps):
        gradient = _gradients(coordinates, neighbors, negatives, pca_target, penalty)
        norm = float(np.linalg.norm(gradient))
        if norm > 40.0:
            gradient *= 40.0 / norm
        coordinates = coordinates - step_size * gradient
        coordinates = coordinates - coordinates.mean(axis=0)
    return coordinates, dr_loss(coordinates, neighbors, negatives)
