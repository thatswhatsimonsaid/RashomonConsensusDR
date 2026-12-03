"""Paired observation noise for a fixed latent manifold.

The clean point cloud is drawn once per replication. Each noise level then
adds an independent Gaussian field. The scale is the root-mean-square of the
centered clean coordinates, so sigma is a fraction of that scale:

    s = sqrt(mean((X_clean - column means)^2))
    X(sigma) = X_clean + sigma * s * E,   E_ij ~ N(0, 1)

At sigma = 0 the field is not added. Latent coordinates are the noiseless
unfolding and are not passed to a trainer.
"""

from __future__ import annotations

import numpy as np
from scipy.sparse import csr_matrix

from redr.manifolds import generate_manifold, standardize_for_training
from redr.metrics import knn_indices


def clean_scale(x_clean: np.ndarray) -> float:
    centered = np.asarray(x_clean, dtype=float)
    centered = centered - centered.mean(axis=0, keepdims=True)
    return float(np.sqrt(np.mean(centered**2)))


def add_observation_noise(
    x_clean: np.ndarray,
    sigma: float,
    scale: float,
    rng: np.random.Generator,
) -> np.ndarray:
    clean = np.asarray(x_clean, dtype=np.float64)
    if float(sigma) == 0.0:
        return clean.copy()
    noise = rng.standard_normal(size=clean.shape)
    return clean + float(sigma) * float(scale) * noise


def distinct_components(distance: np.ndarray, threshold: float) -> int:
    """Connected components when an edge means distance is below `threshold`.

    The count is a property of the fitted candidates. It is not the volume of
    the continuous Rashomon set.
    """
    matrix = np.asarray(distance, dtype=float)
    size = matrix.shape[0]
    parent = list(range(size))

    def find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    for i in range(size):
        for j in range(i + 1, size):
            if matrix[i, j] < threshold:
                left, right = find(i), find(j)
                if left != right:
                    parent[right] = left
    return len({find(i) for i in range(size)})


def upper_mean(matrix: np.ndarray) -> float:
    values = np.asarray(matrix, dtype=float)
    if values.shape[0] < 2:
        return float("nan")
    return float(np.mean(values[np.triu_indices(values.shape[0], k=1)]))


def directed_edge_change(reference: np.ndarray, observed: np.ndarray, k: int) -> float:
    """Fraction of directed kNN edges in `observed` that are absent from `reference`."""
    left = knn_indices(np.asarray(reference, dtype=float), k)
    right = knn_indices(np.asarray(observed, dtype=float), k)
    changed = 0
    for i in range(left.shape[0]):
        changed += len(set(right[i].tolist()) - set(left[i].tolist()))
    return float(changed / (left.shape[0] * k))


def symmetrized_knn_graph(x: np.ndarray, k: int):
    """Undirected kNN graph in the form CNE accepts as `graph`."""
    index = knn_indices(np.asarray(x, dtype=float), k)
    n = index.shape[0]
    rows = np.repeat(np.arange(n), k)
    cols = index.ravel()
    adj = csr_matrix((np.ones(rows.shape[0], dtype=float), (rows, cols)), shape=(n, n))
    return adj.maximum(adj.transpose()).tocsr()


def draw_replication(
    manifold: str,
    n: int,
    data_seed: int,
    sigmas: list[float],
    noise_seeds: list[int],
    neighbor_k: int,
) -> dict:
    """One latent draw and an independent noise field at each sigma."""
    if len(noise_seeds) != len(sigmas):
        raise ValueError("one noise seed is required for each sigma")
    clean = generate_manifold(manifold, n, noise=0.0, random_state=int(data_seed))
    x_clean = np.asarray(clean["X_clean"], dtype=np.float64)
    scale = clean_scale(x_clean)
    clean_train, clean_pca = standardize_for_training(x_clean)
    levels = []
    for sigma, noise_seed in zip(sigmas, noise_seeds):
        rng = np.random.default_rng(int(noise_seed))
        observed = add_observation_noise(x_clean, float(sigma), scale, rng)
        train, pca = standardize_for_training(observed)
        levels.append(
            {
                "sigma": float(sigma),
                "noise_seed": int(noise_seed),
                "X_raw": observed,
                "X": train,
                "X_pca": pca,
                "edge_change_standardized": directed_edge_change(clean_train, train, neighbor_k),
                "edge_change_raw": directed_edge_change(x_clean, observed, neighbor_k),
            }
        )
    return {
        "X_clean": x_clean,
        "intrinsic": np.column_stack(
            [np.asarray(clean["arc_length"], dtype=float), np.asarray(clean["height"], dtype=float)]
        ),
        "scale": scale,
        "clean_train": clean_train,
        "levels": levels,
    }
