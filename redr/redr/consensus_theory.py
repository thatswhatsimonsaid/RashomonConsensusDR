"""Distance-average identities used in Checkpoint 13.

These functions are statements about averages of vectors. They are not the
CoMDS estimator. CoMDS minimizes an INDSCAL stress (Carroll and Chang, 1970)
by SMACOF. Where a result is only an identity for the average, the name and
the docstring say so.
"""

from __future__ import annotations

import numpy as np


def ambiguity_decomposition(
    members: np.ndarray,
    target: np.ndarray,
    weights: np.ndarray | None = None,
) -> dict:
    """Squared-error decomposition of a weighted average.

    `members` has shape (M, p). `target` has shape (p,). Weights are
    nonnegative and sum to one. For the equal-weight case this is the
    Krogh and Vedelsby (1995) identity

        ||bar - t||^2 = sum_m w_m ||y_m - t||^2 - sum_m w_m ||y_m - bar||^2.

    The first term on the right is the weighted mean member error. The
    second is the ambiguity. The identity is algebraic. It holds for every
    target, including a target that is not the latent geometry.
    """
    values = np.asarray(members, dtype=float)
    truth = np.asarray(target, dtype=float).reshape(-1)
    if values.ndim != 2:
        raise ValueError("members must have shape (M, p)")
    if values.shape[1] != truth.shape[0]:
        raise ValueError("target length must match the member dimension")
    count = values.shape[0]
    if weights is None:
        mass = np.full(count, 1.0 / count)
    else:
        mass = np.asarray(weights, dtype=float).reshape(-1)
        if mass.shape != (count,) or np.any(mass < 0) or not np.isclose(mass.sum(), 1.0):
            raise ValueError("weights must be nonnegative and sum to one")
    center = mass @ values
    member_error = np.sum(mass * np.sum((values - truth) ** 2, axis=1))
    ambiguity = np.sum(mass * np.sum((values - center) ** 2, axis=1))
    ensemble_error = float(np.sum((center - truth) ** 2))
    best_error = float(np.min(np.sum((values - truth) ** 2, axis=1)))
    return {
        "ensemble_error": ensemble_error,
        "mean_member_error": float(member_error),
        "ambiguity": float(ambiguity),
        "best_error": best_error,
        "beats_best": bool(ensemble_error < best_error - 1e-12),
    }


def equal_weight_variance(variances: np.ndarray) -> float:
    """Variance of the equal-weight average of uncorrelated mean-zero errors."""
    variances = np.asarray(variances, dtype=float).reshape(-1)
    count = variances.shape[0]
    return float(np.sum(variances) / count**2)


def average_beats_every_member(variances: np.ndarray) -> bool:
    """True when the equal-weight variance is strictly below every member variance."""
    variances = np.asarray(variances, dtype=float).reshape(-1)
    return bool(equal_weight_variance(variances) < float(np.min(variances)))


def shared_bias_risk(bias: float, variance: float, count: int) -> float:
    """Risk of the average when every view has the same bias and variance.

    The bias term does not depend on the number of views.
    """
    if count < 1:
        raise ValueError("count must be positive")
    return float(bias**2 + variance / count)


def rectangle_projection_distances() -> dict:
    """Four corners of a 2 by 1 rectangle and the two axial projections.

    Pairs are ordered (two widths, two heights, two diagonals). The average
    of the projected distances is not a scalar multiple of the Euclidean
    distances. The INDSCAL configuration with axis weights (1, 0) and (0, 1)
    matches both projections exactly, so its raw stress is zero.
    """
    points = np.array([[0.0, 0.0], [2.0, 0.0], [0.0, 1.0], [2.0, 1.0]])
    pairs = [(0, 1), (2, 3), (0, 2), (1, 3), (0, 3), (1, 2)]
    true = np.array([np.linalg.norm(points[i] - points[j]) for i, j in pairs])
    along_u = np.array([abs(points[i, 0] - points[j, 0]) for i, j in pairs])
    along_v = np.array([abs(points[i, 1] - points[j, 1]) for i, j in pairs])
    averaged = 0.5 * (along_u + along_v)
    return {
        "true": true,
        "along_u": along_u,
        "along_v": along_v,
        "averaged": averaged,
        "mean_squared_error_u": float(np.mean((along_u - true) ** 2)),
        "mean_squared_error_v": float(np.mean((along_v - true) ** 2)),
        "mean_squared_error_average": float(np.mean((averaged - true) ** 2)),
    }


def classical_mds(distances: np.ndarray, ndim: int = 2) -> np.ndarray:
    """Torgerson embedding of a dense distance matrix. Eigenvalues below 0 are clipped."""
    matrix = np.asarray(distances, dtype=float)
    n = matrix.shape[0]
    centering = np.eye(n) - np.ones((n, n)) / n
    gram = -0.5 * centering @ (matrix**2) @ centering
    eigenvalues, vectors = np.linalg.eigh(gram)
    order = np.argsort(eigenvalues)[::-1]
    kept = order[:ndim]
    scale = np.sqrt(np.maximum(eigenvalues[kept], 0.0))
    return vectors[:, kept] * scale


def raw_indscal_stress(
    group: np.ndarray,
    axis_weights: list[np.ndarray],
    dissimilarities: list[np.ndarray],
) -> float:
    """Unnormalized raw stress of a weighted Euclidean model.

    `group` is n by p. Each weight vector has length p. Each dissimilarity
    argument is a dense n by n matrix. This is the population criterion, not
    the normalized stress returned by smacof.
    """
    configuration = np.asarray(group, dtype=float)
    total = 0.0
    for weights, delta in zip(axis_weights, dissimilarities):
        scale = np.sqrt(np.asarray(weights, dtype=float))
        weighted = configuration * scale
        predicted = _dense_distances(weighted)
        total += float(np.sum((predicted - np.asarray(delta, dtype=float)) ** 2) / 2.0)
    return total


def _dense_distances(coordinates: np.ndarray) -> np.ndarray:
    differences = coordinates[:, None, :] - coordinates[None, :, :]
    return np.sqrt(np.sum(differences**2, axis=2))


def projection_pair(u: np.ndarray, v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exact axial projections (u, 0) and (0, v)."""
    u = np.asarray(u, dtype=float).reshape(-1)
    v = np.asarray(v, dtype=float).reshape(-1)
    zeros = np.zeros_like(u)
    return np.column_stack([u, zeros]), np.column_stack([zeros, v])


def epsilon_examples() -> dict:
    """Deterministic pools in which epsilon helps, hurts, or does nothing.

    Each estimate is a scalar. The consensus of a kept set is the equal-weight
    average. The target is 0. Loss is not the geometric error unless the
    example says so. Tolerances use the repository rule
    L <= L* + epsilon * max(|L*|, 1e-8).
    """
    return {
        "intermediate_optimal": _pool(
            estimates=np.array([1.0, -1.0, 4.0, 4.0, 4.0, 4.0]),
            losses=np.array([1.0, 1.04, 2.0, 2.0, 2.0, 2.0]),
            epsilons=(0.0, 0.05, 1.0),
        ),
        "filtering_beats_full_and_best_single": _pool(
            estimates=np.array([1.0, -1.0, 10.0]),
            losses=np.array([1.0, 1.02, 2.0]),
            epsilons=(0.0, 0.05, 1.0),
        ),
        "misleading_loss": _pool(
            estimates=np.array([1.0, -1.0, 10.0]),
            losses=np.array([3.0, 3.0, 1.0]),
            epsilons=(0.0, 0.05, 2.5),
        ),
        "flat_loss_span": _pool(
            estimates=np.array([0.2, -0.1, 0.4, -0.3]),
            losses=np.array([0.220, 0.225, 0.228, 0.231]),
            epsilons=(0.0, 0.05, 0.10),
        ),
        "identical_shared_bias": _pool(
            estimates=np.array([5.0, 5.0, 5.0, 5.0]),
            losses=np.array([0.2, 0.2, 0.2, 0.2]),
            epsilons=(0.0, 0.05, 1.0),
        ),
    }


def _pool(estimates: np.ndarray, losses: np.ndarray, epsilons: tuple[float, ...]) -> dict:
    from redr.rashomon import membership_mask

    rows = []
    for epsilon in epsilons:
        keep, best, tolerance = membership_mask(losses, epsilon)
        kept = estimates[keep]
        consensus = float(np.mean(kept))
        rows.append(
            {
                "epsilon": float(epsilon),
                "n_kept": int(keep.sum()),
                "tolerance": float(tolerance),
                "consensus": consensus,
                "squared_error": float(consensus**2),
                "best_single_squared_error": float(np.min(estimates**2)),
                "full_squared_error": float(np.mean(estimates) ** 2),
            }
        )
    return {"rows": rows}


def sign_can_flip_without_changing_the_ensemble() -> dict:
    """Same two numbers, two targets, opposite comparisons with the best member.

    The ensemble is {1, -1}. Ambiguity does not depend on the target. Whether
    the average beats the closer member does.
    """
    members = np.array([[1.0], [-1.0]])
    at_zero = ambiguity_decomposition(members, np.array([0.0]))
    at_one = ambiguity_decomposition(members, np.array([1.0]))
    return {"target_0": at_zero, "target_1": at_one}
