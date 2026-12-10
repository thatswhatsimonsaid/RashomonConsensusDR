"""RashomonDR-Paper: manuscript pieces that do not require a free choice.

The released procedure stays in the upstream scripts. This file does not
import them and does not replace them.

Definition 3.1 says a parameter is in the Rashomon set when its dimensionality-
reduction loss is at most the minimum plus an additive tolerance. The
manuscript does not give that tolerance as a number, so `additive_member`
takes it as an argument.

Section 4.1 writes the PCA alignment penalty as the expected squared gap
between 1 and the cosine of a non-neighbor pair. `alignment_penalty` is that
expectation on whatever pairs the caller supplies. Choosing the pairs is not
part of the formula.
"""

from __future__ import annotations

import numpy as np


def additive_member(loss: float, minimum_loss: float, tolerance: float) -> bool:
    """Definition 3.1. `tolerance` is the manuscript's additive delta."""
    if tolerance < 0:
        raise ValueError("the additive tolerance is nonnegative")
    return float(loss) <= float(minimum_loss) + float(tolerance)


def alignment_penalty(embedding: np.ndarray, reference: np.ndarray, pairs: np.ndarray) -> float:
    """Section 4.1, before multiplication by the alignment weight.

    `embedding` and `reference` are coordinate arrays with one row per point.
    `pairs` is an integer array of shape (m, 2). A zero-length vector contributes
    cosine 0, matching a defined but uninformative direction.
    """
    left = np.asarray(embedding, dtype=np.float64)
    right = np.asarray(reference, dtype=np.float64)
    indices = np.asarray(pairs)
    edge_left = left[indices[:, 0]] - left[indices[:, 1]]
    edge_right = right[indices[:, 0]] - right[indices[:, 1]]
    numerator = np.sum(edge_left * edge_right, axis=1)
    denominator = np.linalg.norm(edge_left, axis=1) * np.linalg.norm(edge_right, axis=1)
    cosine = np.divide(numerator, denominator, out=np.zeros(numerator.shape), where=denominator > 0)
    return float(np.mean((1.0 - cosine) ** 2))
