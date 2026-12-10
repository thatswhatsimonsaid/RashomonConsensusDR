"""Neighborhood support across a finite set of embeddings.

Support is the fraction of embeddings in which a directed pair is a
k-nearest-neighbor edge. It is an agreement score. It is not Sun, Huang,
Parikh, and Rudin's graph Rashomon set, and it is not their distance score
Psi. High support does not mean the edge is a neighbor on the latent manifold.
"""

from __future__ import annotations

import numpy as np

from redr.metrics import knn_indices


def directed_support(embeddings: list[np.ndarray], k: int) -> np.ndarray:
    """Return an n by n matrix of directed kNN frequencies. The diagonal is 0."""
    if len(embeddings) == 0:
        raise ValueError("support needs at least one embedding")
    n = int(np.asarray(embeddings[0]).shape[0])
    votes = np.zeros((n, n), dtype=float)
    for embedding in embeddings:
        index = knn_indices(np.asarray(embedding, dtype=float), k)
        for i in range(n):
            votes[i, index[i]] += 1.0
    votes /= float(len(embeddings))
    np.fill_diagonal(votes, 0.0)
    return votes


def truth_mask(index: np.ndarray, n: int) -> np.ndarray:
    mask = np.zeros((n, n), dtype=bool)
    for i in range(n):
        mask[i, index[i]] = True
    np.fill_diagonal(mask, False)
    return mask


def edge_rates(support: np.ndarray, truth: np.ndarray, threshold: float) -> dict:
    """Precision and recall of edges whose support is at least `threshold`."""
    selected = support >= float(threshold)
    np.fill_diagonal(selected, False)
    hits = selected & truth
    n_selected = int(selected.sum())
    n_truth = int(truth.sum())
    precision = float(hits.sum() / n_selected) if n_selected else float("nan")
    recall = float(hits.sum() / n_truth) if n_truth else float("nan")
    return {
        "n_selected": n_selected,
        "precision": precision,
        "recall": recall,
    }
