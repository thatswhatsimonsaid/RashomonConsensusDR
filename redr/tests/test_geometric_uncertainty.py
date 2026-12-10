"""Exact checks for geometric uncertainty and the three Sun scores."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from redr.metrics import knn_indices
from redr.geometric_uncertainty import (
    appendix_algorithm2,
    directed_edges,
    distance_lipschitz_increment,
    literal_equation5,
    necessary_directed,
    neighbor_indices,
    normalized_distance_range,
    possible_directed,
    published_code_score,
    ranking_status,
    retained_indices,
    rms_normalize,
    undirected_from_both,
    undirected_from_either,
)


def _line(*positions: float) -> np.ndarray:
    return np.column_stack([np.asarray(positions, dtype=float), np.zeros(len(positions))])


class SunScoreAudit(unittest.TestCase):
    def test_three_procedures_rank_different_edges(self) -> None:
        calibration = [
            np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 3.0], [5.0, 0.0]]),
            np.array([[0.0, 0.0], [1.2, 0.0], [0.0, 3.2], [4.0, 0.0]]),
        ]
        test = [
            np.array([[0.0, 0.0], [0.5, 0.0], [0.0, 10.0], [2.0, 0.0]]),
            np.array([[0.0, 0.0], [6.0, 0.0], [0.0, 1.0], [2.5, 0.0]]),
        ]
        edges = np.array([[0, 1], [0, 2], [0, 3]])
        equation = literal_equation5(calibration, test, edges, penalty=1.0)
        appendix = appendix_algorithm2(calibration, test, edges, penalty=1.0)
        code = published_code_score(calibration + test, edges)
        np.testing.assert_allclose(equation, [0.95, 2.2, 2.75])
        np.testing.assert_allclose(appendix, [3.35, 3.3, 5.5])
        self.assertEqual(int(np.argmin(equation)), 0)
        self.assertEqual(int(np.argmin(appendix)), 1)
        self.assertEqual(int(np.argmin(code)), 2)

    def test_sigma_about_the_median_is_not_the_standard_deviation(self) -> None:
        # One pair, three calibration embeddings. Median and mean differ.
        calibration = [
            np.array([[0.0, 0.0], [1.0, 0.0]]),
            np.array([[0.0, 0.0], [1.0, 0.0]]),
            np.array([[0.0, 0.0], [10.0, 0.0]]),
        ]
        test = [np.array([[0.0, 0.0], [1.0, 0.0]])]
        edges = np.array([[0, 1]])
        # RMSE about the median 1 is sqrt(81/3). The test distance equals the median,
        # so Equation 5 returns that RMSE plus the distance.
        score = literal_equation5(calibration, test, edges, penalty=1.0)
        self.assertAlmostEqual(float(score[0]), 1.0 + np.sqrt(27.0))
        appendix = appendix_algorithm2(calibration, test, edges, penalty=1.0)
        # Mean is 4, population std is sqrt(18), and the single pair mean is the threshold,
        # so the strict branch fails and the score uses the maximum 10.
        self.assertAlmostEqual(float(appendix[0]), 10.0 + np.sqrt(18.0))


class SetOperations(unittest.TestCase):
    def test_monotonic_retention_shrinks_the_necessary_set(self) -> None:
        embeddings = [
            _line(0, 1, 3, 6),
            _line(0, 1.1, 3.1, 6),
            _line(0, 5, 1, 6),
            _line(0, 2, 2.2, 10),
        ]
        losses = np.array([1.0, 1.02, 1.08, 1.25])
        previous_necessary = None
        previous_possible = None
        counts = []
        for epsilon in (0.0, 0.02, 0.08, 0.25):
            kept = [embeddings[i] for i in retained_indices(losses, epsilon)]
            necessary = necessary_directed(kept, k=1)
            possible = possible_directed(kept, k=1)
            counts.append((len(kept), len(necessary), len(possible)))
            if previous_necessary is not None:
                self.assertTrue(necessary <= previous_necessary)
                self.assertTrue(previous_possible <= possible)
            previous_necessary = necessary
            previous_possible = possible
        self.assertEqual(counts, [(1, 4, 4), (2, 4, 4), (3, 0, 8), (4, 0, 9)])

    def test_reestimating_the_reference_loss_is_not_monotone(self) -> None:
        before = set(retained_indices(np.array([1.0, 1.04]), 0.05).tolist())
        after = set(retained_indices(np.array([1.0, 1.04, 0.5]), 0.05).tolist())
        self.assertEqual(before, {0, 1})
        self.assertEqual(after, {2})

    def test_finite_pool_can_certify_an_edge_the_full_set_rejects(self) -> None:
        stable = [_line(0, 1, 3, 6), _line(0, 1.1, 3.1, 6)]
        omitted = _line(0, 5, 1, 6)
        empirical = necessary_directed(stable, k=1)
        full = necessary_directed(stable + [omitted], k=1)
        self.assertTrue(len(empirical) == 4)
        self.assertTrue(full < empirical)
        self.assertEqual(full, set())

    def test_two_global_minima_can_have_disjoint_neighborhoods(self) -> None:
        first = directed_edges(_line(0, 1, 3, 6), k=1)
        second = directed_edges(_line(0, 5, 1, 6), k=1)
        self.assertTrue(first.isdisjoint(second))
        self.assertEqual(necessary_directed([_line(0, 1, 3, 6), _line(0, 5, 1, 6)], k=1), set())

    def test_similarity_changes_scale_and_not_neighborhoods(self) -> None:
        base = _line(0, 1, 3, 6)
        rotation = np.array([[0.0, -1.0], [1.0, 0.0]])
        transformed = 3.0 * base @ rotation + np.array([4.0, -2.0])
        self.assertEqual(directed_edges(base, k=1), directed_edges(transformed, k=1))
        self.assertEqual(ranking_status([base, transformed], 0, 1, 2), "always")
        lower, upper = normalized_distance_range([base, transformed])
        self.assertTrue(np.allclose(lower, upper))

    def test_one_orbit_has_no_neighborhood_uncertainty(self) -> None:
        base = _line(0, 1, 3, 6)
        copies = []
        for angle in (0.3, 1.1, 2.4):
            rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
            copies.append(base @ rotation + np.array([angle, 0.0]))
        self.assertEqual(necessary_directed(copies, k=1), possible_directed(copies, k=1))

    def test_repository_knn_helper_drops_the_nearest_neighbor_on_sklearn_1_9(self) -> None:
        embedding = np.array([[0.0, 0.0], [1.0, 0.0], [1.2, 0.0]])
        self.assertEqual(int(neighbor_indices(embedding, k=1)[0, 0]), 1)
        self.assertEqual(int(knn_indices(embedding, k=1)[0, 0]), 2)

    def test_directed_and_mutual_graphs_differ(self) -> None:
        # Point 0's nearest neighbor is 1. Point 1's nearest neighbor is 2.
        embedding = np.array([[0.0, 0.0], [1.0, 0.0], [1.2, 0.0]])
        directed = directed_edges(embedding, k=1)
        self.assertIn((0, 1), directed)
        self.assertNotIn((1, 0), directed)
        self.assertIn((0, 1), undirected_from_either(directed))
        self.assertNotIn((0, 1), undirected_from_both(directed))

    def test_ranking_can_flip_inside_a_loss_tie(self) -> None:
        left = _line(0, 1, 3)
        right = _line(0, 3, 1)
        self.assertEqual(ranking_status([left], 0, 1, 2), "always")
        self.assertEqual(ranking_status([left, right], 0, 1, 2), "sometimes")

    def test_quadratic_growth_bound_holds_and_is_not_free(self) -> None:
        center = _line(0, 1, 3, 6)
        radius = 0.05
        rng = np.random.default_rng(15)
        observed = 0.0
        base = rms_normalize(center)
        base_distance = np.linalg.norm(base[:, None, :] - base[None, :, :], axis=2)
        for _ in range(30):
            noise = rng.normal(scale=1.0, size=center.shape)
            noise *= radius / np.linalg.norm(noise)
            moved = center + noise
            distance = np.linalg.norm(rms_normalize(moved)[:, None, :] - rms_normalize(moved)[None, :, :], axis=2)
            # The bound in the report is for raw distances under a Frobenius ball.
            raw = np.linalg.norm(moved[:, None, :] - moved[None, :, :], axis=2)
            raw_base = np.linalg.norm(center[:, None, :] - center[None, :, :], axis=2)
            observed = max(observed, float(np.max(np.abs(raw - raw_base))))
            self.assertLessEqual(float(np.max(np.abs(raw - raw_base))), distance_lipschitz_increment(radius) + 1e-9)
        self.assertGreater(observed, 0.0)
        self.assertGreater(float(np.max(base_distance)), 0.0)
        # Two exact minima can differ by more than any fixed multiple of a zero loss gap.
        other = _line(0, 5, 1, 6)
        gap = float(np.max(np.abs(
            np.linalg.norm(center[:, None, :] - center[None, :, :], axis=2)
            - np.linalg.norm(other[:, None, :] - other[None, :, :], axis=2)
        )))
        self.assertGreater(gap, 1.0)
        self.assertGreater(gap, distance_lipschitz_increment(0.0))


if __name__ == "__main__":
    unittest.main()
