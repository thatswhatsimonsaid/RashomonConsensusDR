"""Support marks agreement. It is not latent accuracy."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from redr.graph_support import directed_support, edge_rates, truth_mask
from redr.intrinsic import balance_axes
from redr.manifolds import generate_s_curve
from redr.metrics import knn_indices


def _latent(n: int = 120, seed: int = 0) -> np.ndarray:
    drawn = generate_s_curve(n, noise=0.0, random_state=seed)
    intrinsic = np.column_stack([drawn["arc_length"], drawn["height"]])
    return balance_axes(intrinsic)


class GraphSupportTests(unittest.TestCase):
    def test_identical_embeddings_have_support_zero_or_one(self):
        latent = _latent()
        support = directed_support([latent, latent], k=8)
        self.assertTrue(np.all((support == 0.0) | (support == 1.0)))
        truth = truth_mask(knn_indices(latent, 8), latent.shape[0])
        rates = edge_rates(support, truth, 1.0)
        self.assertAlmostEqual(rates["precision"], 1.0)
        self.assertAlmostEqual(rates["recall"], 1.0)

    def test_complementary_axes_lose_recall_when_support_must_be_unanimous(self):
        latent = _latent()
        rng = np.random.default_rng(1)
        arc = np.column_stack([latent[:, 0], np.zeros(len(latent))])
        height = np.column_stack([np.zeros(len(latent)), latent[:, 1]])
        arc = arc + rng.normal(scale=0.01, size=arc.shape)
        height = height + rng.normal(scale=0.01, size=height.shape)
        support = directed_support([arc, height], k=8)
        truth = truth_mask(knn_indices(latent, 8), len(latent))
        either = edge_rates(support, truth, 0.5)
        both = edge_rates(support, truth, 1.0)
        self.assertGreater(either["recall"], both["recall"] + 0.2)
        self.assertLess(both["recall"], 0.5)

    def test_independent_perturbations_raise_precision_and_cut_recall(self):
        latent = _latent()
        rng = np.random.default_rng(3)
        views = [latent + rng.normal(scale=0.08, size=latent.shape) for _ in range(8)]
        truth = truth_mask(knn_indices(latent, 8), len(latent))
        agreed = edge_rates(directed_support(views, 8), truth, 0.8)
        single = edge_rates(directed_support([views[0]], 8), truth, 1.0)
        self.assertGreater(agreed["precision"], single["precision"] + 0.15)
        self.assertLess(agreed["recall"], single["recall"] - 0.15)

    def test_shared_collapse_is_confident_and_inaccurate(self):
        latent = _latent()
        rng = np.random.default_rng(2)
        collapsed = np.column_stack([latent[:, 0], np.zeros(len(latent))])
        views = [collapsed + rng.normal(scale=0.02, size=collapsed.shape) for _ in range(8)]
        support = directed_support(views, k=8)
        truth = truth_mask(knn_indices(latent, 8), len(latent))
        confident = edge_rates(support, truth, 0.8)
        true_view = truth_mask(knn_indices(latent, 8), len(latent))
        # The collapsed pool agrees with itself. Its confident edges are a
        # poor match to the two-dimensional latent neighborhoods.
        self.assertGreater(confident["n_selected"], 0)
        self.assertLess(confident["precision"], 0.55)
        self.assertEqual(int(true_view.sum()), len(latent) * 8)


if __name__ == "__main__":
    unittest.main()
