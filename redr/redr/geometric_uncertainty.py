"""Geometric uncertainty of a set of embeddings, and the three Sun scores.

The set operations describe a set that is handed to them. They do not decide
whether that set is a continuous Rashomon set or a finite candidate list.
A finite list does not certify the continuous set. Latent coordinates are
not an input.
"""

from __future__ import annotations

import numpy as np

from redr.rashomon import membership_mask


def rms_normalize(embedding: np.ndarray) -> np.ndarray:
    """Center and divide by the root-mean-square of the centered row norms."""
    centered = np.asarray(embedding, dtype=float)
    centered = centered - centered.mean(axis=0)
    scale = float(np.sqrt(np.mean(np.sum(centered * centered, axis=1))))
    return centered / max(scale, 1e-12)


def euclidean_distances(embedding: np.ndarray) -> np.ndarray:
    coordinates = np.asarray(embedding, dtype=float)
    difference = coordinates[:, None, :] - coordinates[None, :, :]
    return np.linalg.norm(difference, axis=2)


def neighbor_indices(embedding: np.ndarray, k: int) -> np.ndarray:
    """The k nearest other points, nearest first.

    Ties keep the smaller index. The ranking is computed from the distance
    matrix. It does not use ``knn_indices``: on scikit-learn 1.9.1,
    ``NearestNeighbors.kneighbors`` with no query already omits self, and
    ``knn_indices`` then discards the first of those columns.
    """
    distance = euclidean_distances(embedding)
    np.fill_diagonal(distance, np.inf)
    order = np.argsort(distance, axis=1, kind="mergesort")
    return order[:, :k]


def directed_edges(embedding: np.ndarray, k: int) -> set[tuple[int, int]]:
    """Directed k-nearest-neighbor edges. Self is excluded."""
    index = neighbor_indices(embedding, k)
    edges = set()
    for i, row in enumerate(index):
        for j in row:
            edges.add((i, int(j)))
    return edges


def undirected_from_either(directed: set[tuple[int, int]]) -> set[tuple[int, int]]:
    """Unordered pairs that appear in at least one direction. Stored with i < j."""
    return {tuple(sorted(edge)) for edge in directed}


def undirected_from_both(directed: set[tuple[int, int]]) -> set[tuple[int, int]]:
    """Unordered pairs that appear in both directions."""
    return {tuple(sorted((i, j))) for i, j in directed if (j, i) in directed}


def necessary_directed(embeddings: list[np.ndarray], k: int) -> set[tuple[int, int]]:
    """Edges present in every embedding. Empty input is the empty set."""
    if len(embeddings) == 0:
        return set()
    acc = directed_edges(embeddings[0], k)
    for embedding in embeddings[1:]:
        acc &= directed_edges(embedding, k)
    return acc


def possible_directed(embeddings: list[np.ndarray], k: int) -> set[tuple[int, int]]:
    """Edges present in at least one embedding."""
    acc: set[tuple[int, int]] = set()
    for embedding in embeddings:
        acc |= directed_edges(embedding, k)
    return acc


def normalized_distance_range(embeddings: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Pointwise min and max of RMS-normalized Euclidean distances.

    Raw Euclidean distance is invariant to translation, rotation, and
    reflection. It is not invariant to scale. The RMS step removes scale
    so the range is not a record of that free factor.
    """
    if len(embeddings) == 0:
        raise ValueError("a distance range needs at least one embedding")
    stack = np.stack([euclidean_distances(rms_normalize(item)) for item in embeddings], axis=0)
    return stack.min(axis=0), stack.max(axis=0)


def ranking_status(embeddings: list[np.ndarray], i: int, j: int, k: int) -> str:
    """Whether D_ij < D_ik holds for every, some, or no embedding.

    The comparison uses raw Euclidean distance. It is unchanged by a common
    positive scale, and by translation, rotation, and reflection.
    """
    if len(embeddings) == 0:
        raise ValueError("a ranking needs at least one embedding")
    flags = []
    for embedding in embeddings:
        distance = euclidean_distances(embedding)
        flags.append(bool(distance[i, j] < distance[i, k]))
    if all(flags):
        return "always"
    if any(flags):
        return "sometimes"
    return "never"


def edge_distances(embedding: np.ndarray, edges: np.ndarray) -> np.ndarray:
    coordinates = np.asarray(embedding, dtype=float)
    return np.linalg.norm(coordinates[edges[:, 0]] - coordinates[edges[:, 1]], axis=1)


def literal_equation5(
    calibration: list[np.ndarray],
    test: list[np.ndarray],
    edges: np.ndarray,
    penalty: float = 1.0,
) -> np.ndarray:
    """Mean of the Section 5 display formula. Lower is the paper's preference.

    For each candidate pair, the calibration median is mu-star and sigma-star
    is the root-mean-square deviation from that median. m-star is the
    calibration maximum. M-star is the median of every calibration distance
    on the candidate list, matching a single unindexed threshold. The branch
    compares the test embedding's distance with M-star.
    """
    gathered = np.stack([edge_distances(item, edges) for item in calibration], axis=0)
    center = np.median(gathered, axis=0)
    sigma = np.sqrt(np.mean((gathered - center) ** 2, axis=0))
    maximum = gathered.max(axis=0)
    threshold = float(np.median(gathered))
    scores = []
    for embedding in test:
        distance = edge_distances(embedding, edges)
        close = distance <= threshold
        scores.append(np.where(close, distance + penalty * sigma, maximum + penalty * sigma))
    return np.mean(np.stack(scores, axis=0), axis=0)


def appendix_algorithm2(
    calibration: list[np.ndarray],
    test: list[np.ndarray],
    edges: np.ndarray,
    penalty: float = 1.0,
) -> np.ndarray:
    """Mean of Appendix B, Algorithm 2. The branch does not see the test distance.

    mu is the calibration mean, sigma is the population standard deviation
    about that mean, and the threshold is the mean of the pair means. A pair
    uses d + lambda sigma when its calibration mean is strictly below that
    threshold, and m + lambda sigma otherwise.
    """
    gathered = np.stack([edge_distances(item, edges) for item in calibration], axis=0)
    mu = gathered.mean(axis=0)
    sigma = gathered.std(axis=0, ddof=0)
    maximum = gathered.max(axis=0)
    threshold = float(mu.mean())
    close = mu < threshold
    scores = []
    for embedding in test:
        distance = edge_distances(embedding, edges)
        scores.append(np.where(close, distance + penalty * sigma, maximum + penalty * sigma))
    return np.mean(np.stack(scores, axis=0), axis=0)


def published_code_score(embeddings: list[np.ndarray], edges: np.ndarray) -> np.ndarray:
    """Score block of williamsyy/RashomonDR experiment_2.py, before truncation.

    Robust dispersion is 1.4826 times the median absolute deviation. The
    second term is the pair median when that median exceeds the median of
    all recorded distances, and the pair maximum otherwise. Both terms are
    min-max normalized and added. There is no calibration split and no lambda.
    """
    distances = np.vstack([edge_distances(item, edges) for item in embeddings])
    center = np.median(distances, axis=0)
    mad = np.median(np.abs(distances - center), axis=0)
    robust = 1.4826 * mad
    maxima = distances.max(axis=0)
    medians = np.median(distances, axis=0)
    global_median = float(np.median(distances))
    selected = np.where(medians > global_median, medians, maxima)
    robust = (robust - robust.min()) / (np.ptp(robust) + 1e-10)
    selected = (selected - selected.min()) / (np.ptp(selected) + 1e-10)
    return robust + selected


def distance_lipschitz_increment(radius: float) -> float:
    """Upper bound on |D_ij(Y) - D_ij(Z)| when ||Y - Z||_F <= radius.

    The constant is sqrt(2): the change in one difference vector is at most
    the sum of two row changes, and that sum is at most sqrt(2) times the
    Frobenius norm.
    """
    return float(np.sqrt(2.0) * radius)


def retained_indices(losses: np.ndarray, epsilon: float) -> np.ndarray:
    """Repository membership. Relative band, with the zero-loss floor 1e-8."""
    keep, _best, _tolerance = membership_mask(np.asarray(losses, dtype=float), epsilon)
    return np.flatnonzero(keep)
