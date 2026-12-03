"""The noise intervention keeps the latent points and uses the RMS scale."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from redr.observation_noise import clean_scale, distinct_components, draw_replication


class ObservationNoiseTests(unittest.TestCase):
    def test_latent_is_paired_and_zero_noise_is_clean(self):
        drawn = draw_replication(
            "s_curve",
            n=40,
            data_seed=3,
            sigmas=[0.0, 0.2],
            noise_seeds=[10, 11],
            neighbor_k=5,
        )
        self.assertEqual(drawn["intrinsic"].shape, (40, 2))
        zero = drawn["levels"][0]["X_raw"]
        self.assertTrue(np.allclose(zero, drawn["X_clean"]))
        self.assertEqual(drawn["levels"][0]["edge_change_raw"], 0.0)
        noisy = drawn["levels"][1]["X_raw"]
        scale = clean_scale(drawn["X_clean"])
        expected = drawn["X_clean"] + 0.2 * scale * np.random.default_rng(11).standard_normal(
            drawn["X_clean"].shape
        )
        self.assertTrue(np.allclose(noisy, expected))

    def test_independent_fields_are_not_rescalings(self):
        drawn = draw_replication(
            "s_curve",
            n=30,
            data_seed=4,
            sigmas=[0.1, 0.2],
            noise_seeds=[20, 21],
            neighbor_k=5,
        )
        a = drawn["levels"][0]["X_raw"] - drawn["X_clean"]
        b = drawn["levels"][1]["X_raw"] - drawn["X_clean"]
        # A shared field would make these two residuals proportional.
        ratio = np.linalg.norm(b - 2.0 * a)
        self.assertGreater(float(ratio), 0.1)

    def test_distinct_components_use_the_threshold(self):
        distance = np.array(
            [
                [0.0, 0.01, 0.20],
                [0.01, 0.0, 0.20],
                [0.20, 0.20, 0.0],
            ]
        )
        self.assertEqual(distinct_components(distance, 0.05), 2)


if __name__ == "__main__":
    unittest.main()
