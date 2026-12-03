"""Algebraic checks for the Checkpoint 13 distance-average argument."""

from __future__ import annotations

import unittest

import numpy as np

from redr.consensus_theory import (
    ambiguity_decomposition,
    average_beats_every_member,
    classical_mds,
    epsilon_examples,
    equal_weight_variance,
    projection_pair,
    raw_indscal_stress,
    rectangle_projection_distances,
    shared_bias_risk,
    sign_can_flip_without_changing_the_ensemble,
)
from redr.metrics import pairwise_distances
from redr.rashomon import membership_mask


class AmbiguityTests(unittest.TestCase):
    def test_identity_holds_for_unequal_weights(self):
        rng = np.random.default_rng(0)
        members = rng.normal(size=(5, 7))
        target = rng.normal(size=7)
        weights = np.array([0.1, 0.2, 0.3, 0.15, 0.25])
        parts = ambiguity_decomposition(members, target, weights)
        self.assertAlmostEqual(
            parts["ensemble_error"],
            parts["mean_member_error"] - parts["ambiguity"],
            places=10,
        )

    def test_identical_members_have_zero_ambiguity(self):
        members = np.ones((4, 3))
        parts = ambiguity_decomposition(members, np.zeros(3))
        self.assertAlmostEqual(parts["ambiguity"], 0.0, places=12)
        self.assertAlmostEqual(parts["ensemble_error"], parts["best_error"], places=12)
        self.assertFalse(parts["beats_best"])

    def test_bracketing_errors_beat_the_best_member(self):
        members = np.array([[1.0], [-1.0]])
        parts = ambiguity_decomposition(members, np.array([0.0]))
        self.assertAlmostEqual(parts["ensemble_error"], 0.0, places=12)
        self.assertAlmostEqual(parts["best_error"], 1.0, places=12)
        self.assertTrue(parts["beats_best"])

    def test_same_ensemble_changes_sign_with_the_target(self):
        flipped = sign_can_flip_without_changing_the_ensemble()
        self.assertTrue(flipped["target_0"]["beats_best"])
        self.assertFalse(flipped["target_1"]["beats_best"])
        self.assertAlmostEqual(
            flipped["target_0"]["ambiguity"],
            flipped["target_1"]["ambiguity"],
            places=12,
        )


class VarianceTests(unittest.TestCase):
    def test_equal_uncorrelated_errors_shrink_by_the_sample_size(self):
        self.assertAlmostEqual(equal_weight_variance(np.full(8, 1.0)), 1.0 / 8)
        self.assertTrue(average_beats_every_member(np.full(8, 1.0)))

    def test_one_precise_view_can_beat_the_equal_weight_average(self):
        variances = np.array([0.01, 1.0, 1.0, 1.0])
        self.assertFalse(average_beats_every_member(variances))
        self.assertLess(equal_weight_variance(variances), 1.0)
        self.assertGreater(equal_weight_variance(variances), 0.01)

    def test_shared_bias_is_invariant_to_the_number_of_views(self):
        small = shared_bias_risk(bias=2.0, variance=1.0, count=2)
        large = shared_bias_risk(bias=2.0, variance=1.0, count=40)
        self.assertAlmostEqual(small - large, 1.0 / 2 - 1.0 / 40)
        self.assertGreaterEqual(large, 4.0)


class RectangleTests(unittest.TestCase):
    def test_axial_average_is_not_a_rescaling_of_the_euclidean_distances(self):
        example = rectangle_projection_distances()
        true = example["true"]
        averaged = example["averaged"]
        # A scale that repairs the width and the height misses the diagonal.
        scale = true[0] / averaged[0]
        self.assertAlmostEqual(scale * averaged[2], true[2], places=12)
        self.assertGreater(abs(scale * averaged[4] - true[4]), 0.5)
        self.assertGreater(example["mean_squared_error_average"], example["mean_squared_error_u"])

    def test_indscal_population_stress_is_zero_and_classical_mds_of_the_average_is_not(self):
        points = np.array([[0.0, 0.0], [2.0, 0.0], [0.0, 1.0], [2.0, 1.0]])
        view_u, view_v = projection_pair(points[:, 0], points[:, 1])
        stress = raw_indscal_stress(
            points,
            [np.array([1.0, 0.0]), np.array([0.0, 1.0])],
            [pairwise_distances(view_u), pairwise_distances(view_v)],
        )
        self.assertAlmostEqual(stress, 0.0, places=10)
        example = rectangle_projection_distances()
        dense = np.zeros((4, 4))
        pairs = [(0, 1), (2, 3), (0, 2), (1, 3), (0, 3), (1, 2)]
        for (i, j), distance in zip(pairs, example["averaged"]):
            dense[i, j] = dense[j, i] = distance
        recovered = classical_mds(dense, ndim=2)
        recovered_distances = pairwise_distances(recovered)
        iu = np.triu_indices(4, k=1)
        true_distances = pairwise_distances(points)[iu]
        gap = np.mean((recovered_distances[iu] - true_distances) ** 2)
        self.assertGreater(gap, 0.1)

    def test_a_missing_axis_is_a_zero_stress_direction_with_zero_weights(self):
        u = np.linspace(-1.0, 1.0, 6)
        v = np.linspace(-1.0, 1.0, 6)
        group_without_v = np.column_stack([u, np.zeros_like(u)])
        group_with_v = np.column_stack([u, v])
        view = pairwise_distances(group_without_v)
        weights = [np.array([1.0, 0.0]), np.array([1.0, 0.0])]
        self.assertAlmostEqual(
            raw_indscal_stress(group_without_v, weights, [view, view]),
            0.0,
            places=8,
        )
        self.assertAlmostEqual(
            raw_indscal_stress(group_with_v, weights, [view, view]),
            0.0,
            places=8,
        )


class EpsilonTests(unittest.TestCase):
    def test_intermediate_epsilon_is_optimal_in_one_pool_and_not_in_another(self):
        examples = epsilon_examples()
        intermediate = examples["intermediate_optimal"]["rows"]
        errors = [row["squared_error"] for row in intermediate]
        self.assertAlmostEqual(errors[0], 1.0, places=12)
        self.assertAlmostEqual(errors[1], 0.0, places=12)
        self.assertAlmostEqual(errors[2], 64.0 / 9.0, places=12)
        misleading = examples["misleading_loss"]["rows"]
        misleading_errors = [row["squared_error"] for row in misleading]
        self.assertGreater(misleading_errors[0], misleading_errors[-1])
        self.assertEqual(misleading[0]["n_kept"], 1)

    def test_a_correctly_ordered_band_beats_the_full_pool_and_the_best_single(self):
        rows = epsilon_examples()["filtering_beats_full_and_best_single"]["rows"]
        band = rows[1]
        self.assertEqual(band["n_kept"], 2)
        self.assertAlmostEqual(band["squared_error"], 0.0, places=12)
        self.assertGreater(band["best_single_squared_error"], band["squared_error"])
        self.assertGreater(band["full_squared_error"], band["squared_error"])

    def test_a_flat_loss_span_does_not_change_the_ensemble(self):
        rows = epsilon_examples()["flat_loss_span"]["rows"]
        self.assertEqual([row["n_kept"] for row in rows], [1, 4, 4])
        self.assertAlmostEqual(rows[1]["squared_error"], rows[2]["squared_error"], places=12)
        losses = np.array([0.220, 0.225, 0.228, 0.231])
        keep, _best, tolerance = membership_mask(losses, 0.05)
        self.assertTrue(keep.all())
        self.assertAlmostEqual(tolerance, 0.05 * 0.220, places=12)

    def test_shared_bias_is_unchanged_by_keeping_every_copy(self):
        rows = epsilon_examples()["identical_shared_bias"]["rows"]
        self.assertTrue(all(row["squared_error"] == 25.0 for row in rows))


if __name__ == "__main__":
    unittest.main()
