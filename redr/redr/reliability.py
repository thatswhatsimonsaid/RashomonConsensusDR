"""Pairwise reliability scores on a finite candidate pool.

The pool is an empirical list of embeddings. It is not a uniform draw from a
continuous Rashomon set. Latent coordinates are not an input to any score.

Three distance scores are recorded because they are not the same object.

- ``equation5_psi`` follows the case split in Sun, Huang, Parikh, and Rudin,
  Section 5: the test embedding's own distance is compared with a global
  median, and the penalty uses a calibration standard deviation.
- ``appendix_psi`` follows Appendix B, Algorithm 2: the case split compares
  the calibration mean with the mean of those means, not the test distance
  with a median.
- ``published_code_score`` follows ``experiment_2.py`` as repeated in
  ``redr.common_knowledge``. It min-max normalizes a robust dispersion and a
  median-or-max distance. It is not Equation 5.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score

from redr.common_knowledge import mean_score_edges
from redr.graph_support import directed_support
from redr.metrics import knn_indices
from redr.rashomon import membership_mask


def normalize_embedding(embedding: np.ndarray) -> np.ndarray:
    """Center and scale to unit root-mean-square row norm.

    Euclidean distances are then invariant to translation, rotation, and
    scale, which is the normalization used before cross-embedding variances.
    """
    centered = np.asarray(embedding, dtype=float)
    centered = centered - centered.mean(axis=0)
    scale = float(np.sqrt(np.mean(np.sum(centered * centered, axis=1))))
    return centered / max(scale, 1e-12)


def distance_stack(embeddings: list[np.ndarray]) -> np.ndarray:
    """Return (n_embeddings, n, n) RMS-normalized Euclidean distances."""
    if len(embeddings) == 0:
        raise ValueError("distance statistics need at least one embedding")
    rows = []
    for embedding in embeddings:
        coordinates = normalize_embedding(embedding)
        difference = coordinates[:, None, :] - coordinates[None, :, :]
        rows.append(np.linalg.norm(difference, axis=2))
    return np.stack(rows, axis=0)


def _upper_index(n: int) -> tuple[np.ndarray, np.ndarray]:
    return np.triu_indices(n, k=1)


def distance_variance(stack: np.ndarray) -> np.ndarray:
    """Sample variance of Euclidean distance. This is not variance of squared distance.

    For an unbiased embedding plus isotropic noise, a first-order expansion
    makes the variance of the distance independent of the true length, while
    the variance of the squared distance grows with that length. The two
    summaries answer different questions.
    """
    if stack.shape[0] < 2:
        return np.full(stack.shape[1:], np.nan)
    return np.var(stack, axis=0, ddof=1)


def squared_distance_variance(stack: np.ndarray) -> np.ndarray:
    """Sample variance of squared Euclidean distance across embeddings."""
    if stack.shape[0] < 2:
        return np.full(stack.shape[1:], np.nan)
    return np.var(stack * stack, axis=0, ddof=1)


def distance_mad(stack: np.ndarray) -> np.ndarray:
    """Median absolute deviation of pairwise distance. Not scaled by 1.4826."""
    if stack.shape[0] < 2:
        return np.full(stack.shape[1:], np.nan)
    center = np.median(stack, axis=0)
    return np.median(np.abs(stack - center), axis=0)


def distance_iqr(stack: np.ndarray) -> np.ndarray:
    """Interquartile range of pairwise distance across embeddings."""
    if stack.shape[0] < 2:
        return np.full(stack.shape[1:], np.nan)
    upper = np.percentile(stack, 75, axis=0)
    lower = np.percentile(stack, 25, axis=0)
    return upper - lower


def candidate_edges(matrix: np.ndarray, m: int) -> np.ndarray:
    """Directed high-dimensional m-nearest-neighbor edges, self excluded."""
    index = knn_indices(np.asarray(matrix, dtype=float), m)
    sources = np.repeat(np.arange(index.shape[0]), m)
    return np.column_stack([sources, index.ravel()]).astype(np.int64)


def edge_values(matrix: np.ndarray, edges: np.ndarray) -> np.ndarray:
    return np.asarray(matrix, dtype=float)[edges[:, 0], edges[:, 1]]


def _calibration_constants(calibration: np.ndarray, edges: np.ndarray) -> dict:
    gathered = np.stack(
        [np.linalg.norm(normalize_embedding(item)[edges[:, 0]] - normalize_embedding(item)[edges[:, 1]], axis=1) for item in calibration],
        axis=0,
    )
    return {
        "mu": gathered.mean(axis=0),
        "sigma": gathered.std(axis=0, ddof=1) if gathered.shape[0] > 1 else np.zeros(gathered.shape[1]),
        "maximum": gathered.max(axis=0),
        "median_threshold": float(np.median(gathered)),
        "mean_threshold": float(gathered.mean()),
    }


def equation5_psi(
    calibration: list[np.ndarray],
    test: list[np.ndarray],
    edges: np.ndarray,
    penalty: float = 1.0,
) -> np.ndarray:
    """Mean score using the Equation 5 branch and a mean-centered standard deviation.

    The case split compares the test embedding's RMS-normalized distance with
    the median of the calibration distances. The penalty uses the calibration
    sample standard deviation about the mean, not the root-mean-square
    deviation about the median displayed in Section 5. ``literal_equation5``
    is that displayed formula, on raw distances. This function is not
    Appendix B and it is not ``experiment_2.py``.
    """
    if len(calibration) < 2 or len(test) < 1:
        return np.full(len(edges), np.nan)
    constants = _calibration_constants(calibration, edges)
    scores = []
    for embedding in test:
        distance = np.linalg.norm(
            normalize_embedding(embedding)[edges[:, 0]] - normalize_embedding(embedding)[edges[:, 1]],
            axis=1,
        )
        close = distance <= constants["median_threshold"]
        psi = np.where(
            close,
            distance + penalty * constants["sigma"],
            constants["maximum"] + penalty * constants["sigma"],
        )
        scores.append(psi)
    return np.mean(np.stack(scores, axis=0), axis=0)


def appendix_psi(
    calibration: list[np.ndarray],
    test: list[np.ndarray],
    edges: np.ndarray,
    penalty: float = 1.0,
) -> np.ndarray:
    """Mean Algorithm-2 score. The case split does not use the test distance.

    Appendix B sets the threshold to the mean of the calibration means and
    chooses the branch from that calibration mean. Equation 5 chooses the
    branch from the test distance and a median.
    """
    if len(calibration) < 2 or len(test) < 1:
        return np.full(len(edges), np.nan)
    constants = _calibration_constants(calibration, edges)
    close = constants["mu"] < constants["mean_threshold"]
    scores = []
    for embedding in test:
        distance = np.linalg.norm(
            normalize_embedding(embedding)[edges[:, 0]] - normalize_embedding(embedding)[edges[:, 1]],
            axis=1,
        )
        psi = np.where(
            close,
            distance + penalty * constants["sigma"],
            constants["maximum"] + penalty * constants["sigma"],
        )
        scores.append(psi)
    return np.mean(np.stack(scores, axis=0), axis=0)


def published_code_score(embeddings: list[np.ndarray], edges: np.ndarray) -> np.ndarray:
    """Per-edge score from the published common-knowledge implementation.

    Lower is kept. The arithmetic matches ``mean_score_edges`` before the
    per-point truncation. It is not Equation 5.
    """
    if len(embeddings) < 2:
        return np.full(len(edges), np.nan)
    distances = np.vstack(
        [
            np.linalg.norm(np.asarray(embedding, dtype=float)[edges[:, 0]] - np.asarray(embedding, dtype=float)[edges[:, 1]], axis=1)
            for embedding in embeddings
        ]
    )

    def robust_std(column: np.ndarray) -> float:
        med = np.median(column)
        mad = np.median(np.abs(column - med))
        return 1.4826 * mad

    variance = np.apply_along_axis(robust_std, 0, distances)
    maxima = distances.max(axis=0)
    medians = np.median(distances, axis=0)
    global_median = float(np.median(distances))
    selected = np.where(medians > global_median, medians, maxima)
    variance = (variance - variance.min()) / (np.ptp(variance) + 1e-10)
    selected = (selected - selected.min()) / (np.ptp(selected) + 1e-10)
    return variance + selected


def code_score_matches_selector(embeddings: list[np.ndarray], edges: np.ndarray, keep_per_point: int) -> bool:
    """The lowest published-code scores are exactly the edges that selector keeps."""
    score = published_code_score(embeddings, edges)
    chosen = mean_score_edges(embeddings, edges, keep_per_point)
    chosen_keys = set(map(tuple, chosen.tolist()))
    order = np.argsort(score, kind="mergesort")
    # Compare within each source, not globally.
    by_source: dict[int, list[int]] = {}
    for edge_index in order:
        source = int(edges[edge_index, 0])
        by_source.setdefault(source, [])
        if len(by_source[source]) < keep_per_point:
            by_source[source].append(edge_index)
    predicted = {(int(edges[index, 0]), int(edges[index, 1])) for values in by_source.values() for index in values}
    return predicted == chosen_keys


def average_precision(labels: np.ndarray, scores: np.ndarray) -> float:
    """Average precision. NaN when the score does not rank the edges."""
    y_true = np.asarray(labels, dtype=int)
    y_score = np.asarray(scores, dtype=float)
    if y_true.sum() == 0 or y_true.sum() == len(y_true):
        return float("nan")
    finite = np.isfinite(y_score)
    if finite.sum() < 2 or np.nanstd(y_score[finite]) < 1e-12:
        return float("nan")
    return float(average_precision_score(y_true[finite], y_score[finite]))


def latent_neighbor_labels(intrinsic: np.ndarray, edges: np.ndarray, k: int) -> np.ndarray:
    truth = knn_indices(np.asarray(intrinsic, dtype=float), k)
    membership = np.zeros((intrinsic.shape[0], intrinsic.shape[0]), dtype=bool)
    for i in range(intrinsic.shape[0]):
        membership[i, truth[i]] = True
    return membership[edges[:, 0], edges[:, 1]]


def scale_adjusted_error(estimated: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Absolute residual after one positive scale fit. Evaluation only."""
    estimated = np.asarray(estimated, dtype=float)
    target = np.asarray(target, dtype=float)
    denominator = float(np.dot(estimated, estimated))
    scale = float(np.dot(estimated, target) / denominator) if denominator > 1e-18 else 1.0
    return np.abs(scale * estimated - target)


def entry_epsilons(losses: np.ndarray) -> np.ndarray:
    """Relative gaps at which each distinct finite loss enters the pool.

    Membership changes only at these values. The minimum loss enters at 0.
    """
    finite = np.asarray(losses, dtype=float)
    finite = finite[np.isfinite(finite)]
    if len(finite) == 0:
        return np.array([])
    best = float(np.min(finite))
    gaps = (np.unique(np.round(finite, decimals=12)) - best) / max(abs(best), 1e-8)
    return np.sort(gaps[gaps >= -1e-15])


def retained_embeddings(embeddings: list[np.ndarray], losses: np.ndarray, epsilon: float) -> list[np.ndarray]:
    keep, _best, _tolerance = membership_mask(np.asarray(losses, dtype=float), epsilon)
    return [embeddings[index] for index, flag in enumerate(keep) if flag]


# Frozen exploratory gate. These numbers are the rule, not a fitted threshold.
GATE_EPSILON = 0.05
GATE_BASELINE_MARGIN = 0.05
GATE_RESTRICTION_MARGIN = 0.02
GATE_MIN_REPLICATIONS = 4
GATE_MAX_RETAINED_FRACTION = 0.95


def restriction_helps(row: dict) -> bool:
    """True only when the Rashomon subset beats both baselines and the full pool.

    ``row`` carries average precisions and the retained fraction at the
    prespecified epsilon. A full pool that the band does not shrink cannot
    pass, even if its score ranks latent neighbors well.
    """
    required = ("ap_restricted", "ap_unrestricted", "ap_observation", "ap_selected", "fraction_retained")
    if any(not np.isfinite(row.get(key, np.nan)) for key in required):
        return False
    if row["fraction_retained"] > GATE_MAX_RETAINED_FRACTION:
        return False
    return (
        row["ap_restricted"] >= row["ap_observation"] + GATE_BASELINE_MARGIN
        and row["ap_restricted"] >= row["ap_selected"] + GATE_BASELINE_MARGIN
        and row["ap_restricted"] >= row["ap_unrestricted"] + GATE_RESTRICTION_MARGIN
    )


def support_matrix(embeddings: list[np.ndarray], k: int) -> np.ndarray:
    return directed_support(embeddings, k)
