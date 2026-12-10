"""Reliability scores: shared bias, independent noise, and the paper/code split."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from redr.intrinsic import balance_axes
from redr.neighbor_stress import fit_neighbor_stress
from redr.manifolds import generate_s_curve
from redr.metrics import knn_indices
from redr.reliability import (
    GATE_BASELINE_MARGIN,
    appendix_psi,
    average_precision,
    candidate_edges,
    distance_stack,
    distance_variance,
    entry_epsilons,
    equation5_psi,
    published_code_score,
    restriction_helps,
    squared_distance_variance,
    code_score_matches_selector,
)
from scipy.stats import spearmanr


def _latent(n: int = 80, seed: int = 0) -> np.ndarray:
    drawn = generate_s_curve(n, noise=0.0, random_state=seed)
    return balance_axes(np.column_stack([drawn["arc_length"], drawn["height"]]))


class ReliabilityTests(unittest.TestCase):
    def test_shared_distortion_has_no_variance_and_nonzero_error(self):
        latent = _latent()
        collapsed = np.column_stack([latent[:, 0], np.zeros(len(latent))])
        copies = [collapsed + 1e-8 for _ in range(6)]
        variance = distance_variance(distance_stack(copies))
        self.assertLess(np.nanmax(variance), 1e-10)
        latent_distance = distance_stack([latent])[0]
        collapsed_distance = distance_stack([collapsed])[0]
        iu = np.triu_indices(len(latent), 1)
        self.assertGreater(np.mean(np.abs(latent_distance[iu] - collapsed_distance[iu])), 0.05)

    def test_isotropic_noise_splits_distance_variance_from_squared_distance_variance(self):
        latent = _latent(n=80, seed=2)
        generator = np.random.default_rng(4)
        copies = [latent + generator.normal(scale=0.05, size=latent.shape) for _ in range(30)]
        stack = distance_stack(copies)
        length = distance_stack([latent])[0]
        iu = np.triu_indices(len(latent), 1)
        distance_rank = spearmanr(distance_variance(stack)[iu], length[iu]).correlation
        squared_rank = spearmanr(squared_distance_variance(stack)[iu], length[iu]).correlation
        self.assertLess(abs(distance_rank), 0.25)
        self.assertGreater(squared_rank, 0.85)

    def test_equation5_and_appendix_disagree_on_the_case_split(self):
        calibration = [
            np.array([[0.0, 0.0], [0.2, 0.0], [1.0, 0.0]]),
            np.array([[0.0, 0.0], [0.3, 0.0], [1.1, 0.0]]),
        ]
        test = [np.array([[0.0, 0.0], [0.9, 0.0], [0.1, 0.0]])]
        edges = np.array([[0, 1], [0, 2]])
        paper = equation5_psi(calibration, test, edges, penalty=0.0)
        appendix = appendix_psi(calibration, test, edges, penalty=0.0)
        self.assertFalse(np.allclose(paper, appendix))

    def test_published_code_score_matches_the_existing_selector(self):
        generator = np.random.default_rng(0)
        embeddings = [generator.normal(size=(12, 2)) for _ in range(4)]
        edges = candidate_edges(embeddings[0], 5)
        self.assertTrue(code_score_matches_selector(embeddings, edges, keep_per_point=3))
        score = published_code_score(embeddings, edges)
        self.assertTrue(np.all(np.isfinite(score)))

    def test_entry_thresholds_are_the_only_membership_changes(self):
        gaps = entry_epsilons(np.array([1.0, 1.0, 1.02, 1.10]))
        self.assertAlmostEqual(gaps[0], 0.0)
        self.assertAlmostEqual(gaps[1], 0.02)
        self.assertAlmostEqual(gaps[2], 0.10)

    def test_gate_rejects_an_inactive_band_and_a_tie_with_the_full_pool(self):
        inactive = {
            "ap_restricted": 0.9,
            "ap_unrestricted": 0.9,
            "ap_observation": 0.5,
            "ap_selected": 0.5,
            "fraction_retained": 1.0,
        }
        self.assertFalse(restriction_helps(inactive))
        no_restriction_gain = dict(inactive, fraction_retained=0.5, ap_restricted=0.80, ap_unrestricted=0.79)
        self.assertFalse(restriction_helps(no_restriction_gain))

    def test_gate_accepts_only_the_prespecified_margin(self):
        passing = {
            "ap_restricted": 0.80,
            "ap_unrestricted": 0.70,
            "ap_observation": 0.60,
            "ap_selected": 0.60,
            "fraction_retained": 0.5,
        }
        self.assertTrue(restriction_helps(passing))

    def test_neighbor_stress_inits_share_a_loss_and_are_not_copies(self):
        drawn = generate_s_curve(40, noise=0.05, random_state=7)
        first, loss_first = fit_neighbor_stress(drawn["X"], k=8, penalty=0.0, init_seed=0, negative_seed=7, steps=40)
        second, loss_second = fit_neighbor_stress(drawn["X"], k=8, penalty=0.0, init_seed=1, negative_seed=7, steps=40)
        self.assertEqual(first.shape, (40, 2))
        self.assertTrue(np.isfinite(loss_first) and np.isfinite(loss_second))
        self.assertGreater(np.linalg.norm(first - second), 1e-4)

    def test_constant_scores_are_not_a_ranking(self):
        labels = np.array([1, 0, 1, 0])
        self.assertTrue(np.isnan(average_precision(labels, np.ones(4))))
        self.assertGreater(average_precision(labels, np.array([0.9, 0.1, 0.8, 0.2])), 0.5)
        _ = knn_indices
