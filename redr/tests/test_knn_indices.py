"""The k nearest other rows, checked against an independent distance ranking."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
from sklearn.neighbors import NearestNeighbors

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from redr.metrics import knn_indices


def _independent(x: np.ndarray, k: int) -> np.ndarray:
    """Second implementation. Diagonal excluded. Smaller index wins ties."""
    diff = x[:, None, :] - x[None, :, :]
    distance = np.sqrt(np.sum(diff * diff, axis=2))
    np.fill_diagonal(distance, np.inf)
    return np.argsort(distance, axis=1, kind="mergesort")[:, :k]


class KnnIndicesTests(unittest.TestCase):
    def test_three_point_line(self) -> None:
        x = np.array([[0.0, 0.0], [1.0, 0.0], [1.2, 0.0]])
        found = knn_indices(x, 1)
        self.assertEqual(found.shape, (3, 1))
        self.assertEqual(int(found[0, 0]), 1)
        self.assertEqual(int(found[1, 0]), 2)
        self.assertEqual(int(found[2, 0]), 1)

    def test_irregular_cloud_matches_independent_distances(self) -> None:
        cloud = np.random.default_rng(0).normal(size=(12, 3))
        for k in (1, 3, 5):
            found = knn_indices(cloud, k)
            expected = _independent(cloud, k)
            np.testing.assert_array_equal(found, expected)
            self.assertEqual(found.shape, (12, k))
            self.assertTrue(np.all(found != np.arange(12)[:, None]))

    def test_square_ties_keep_the_smaller_index(self) -> None:
        square = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
        found = knn_indices(square, 1)
        # (0,0) is equidistant from indices 1 and 2. The smaller index wins.
        self.assertEqual(int(found[0, 0]), 1)
        self.assertEqual(int(found[1, 0]), 0)
        self.assertEqual(int(found[2, 0]), 0)
        self.assertEqual(int(found[3, 0]), 1)
        found_two = knn_indices(square, 2)
        np.testing.assert_array_equal(found_two[0], [1, 2])

    def test_duplicate_observation_is_a_neighbor_and_self_is_not(self) -> None:
        duplicated = np.array([[0.0, 0.0], [0.0, 0.0], [1.0, 0.0], [3.0, 0.0]])
        found = knn_indices(duplicated, 1)
        self.assertEqual(int(found[0, 0]), 1)
        self.assertEqual(int(found[1, 0]), 0)
        self.assertNotIn(0, set(found[0].tolist()) - {1})
        self.assertTrue(np.all(found != np.arange(4)[:, None]))
        wider = knn_indices(duplicated, 2)
        np.testing.assert_array_equal(wider[0], [1, 2])
        np.testing.assert_array_equal(wider[1], [0, 2])

    def test_k_must_leave_out_self_and_stay_in_range(self) -> None:
        x = np.array([[0.0, 0.0], [1.0, 0.0], [5.0, 0.0]])
        everyone = knn_indices(x, 2)
        self.assertEqual(everyone.shape, (3, 2))
        self.assertTrue(np.all(everyone != np.arange(3)[:, None]))
        with self.assertRaises(ValueError):
            knn_indices(x, 3)
        with self.assertRaises(ValueError):
            knn_indices(x, 0)

    def test_historical_no_query_slice_drops_the_true_nearest_neighbor(self) -> None:
        x = np.array([[0.0, 0.0], [1.0, 0.0], [1.2, 0.0]])
        model = NearestNeighbors(n_neighbors=2, metric="euclidean").fit(x)
        historical = model.kneighbors(return_distance=False)[:, 1:]
        self.assertEqual(int(historical[0, 0]), 2)
        self.assertEqual(int(knn_indices(x, 1)[0, 0]), 1)

    def test_query_slice_includes_self_when_a_duplicate_is_listed_first(self) -> None:
        duplicated = np.array([[0.0, 0.0], [0.0, 0.0], [1.0, 0.0], [3.0, 0.0]])
        model = NearestNeighbors(n_neighbors=2, metric="euclidean").fit(duplicated)
        sliced = model.kneighbors(duplicated, return_distance=False)[:, 1:]
        # Point 1 is returned ahead of point 0 for the duplicated row 0's partner,
        # so a blind first-column drop keeps self for at least one row.
        self.assertTrue(np.any(sliced[:, 0] == np.arange(4)))
        corrected = knn_indices(duplicated, 1)
        self.assertTrue(np.all(corrected[:, 0] != np.arange(4)))


if __name__ == "__main__":
    unittest.main()
