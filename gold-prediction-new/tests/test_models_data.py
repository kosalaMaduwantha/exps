"""Behavioral checks for shared data preparation in the frozen-model library."""

import unittest

import numpy as np
import pandas as pd

from model_lib.models import data
from model_lib.models.config import ExperimentConfig


class DataPreparationTests(unittest.TestCase):
    """Check boundaries of targets, origins, windows, screening and preprocessing."""

    def setUp(self) -> None:
        self.config = ExperimentConfig()
        self.prices = np.linspace(100, 200, 500)

    def test_labels_mask_missing_and_do_not_read_past_cutoff(self) -> None:
        prices = self.prices.copy()
        prices[12] = np.nan
        prices[14] = -1  # Outside cutoff: must not be used or validated.
        labels, mask = data.build_cumulative_log_return_targets(
            prices, np.array([10]), 13, self.config.leads
        )
        self.assertAlmostEqual(labels[0, 0], np.log(prices[11] / prices[10]))
        self.assertFalse(mask[0, 1])
        self.assertTrue(mask[0, 2])
        self.assertFalse(mask[0, 3:].any())
        self.assertTrue(np.isnan(labels[~mask]).all())
        with self.assertRaisesRegex(ValueError, "positive"):
            data.build_cumulative_log_return_targets(
                prices, np.array([10]), 14, self.config.leads
            )
        with self.assertRaisesRegex(ValueError, "bounds"):
            data.build_cumulative_log_return_targets(
                prices, np.array([490]), 499, self.config.leads
            )

    def test_windows_and_inclusive_origin_boundaries(self) -> None:
        origins = data.select_training_forecast_origins(self.prices, 300, self.config)
        self.assertEqual(origins[-1] + 21, 300)
        evaluation = data.select_evaluation_forecast_origins(
            self.prices,
            data.ChronologicalSplit("test", 300, 400),
            self.config,
        )
        self.assertEqual(evaluation[0], 301)
        self.assertTrue((evaluation + 21 <= 400).all())
        values = np.arange(500)[:, None]
        windows = data.build_feature_sequence_windows(values, np.array([30]), 20)
        np.testing.assert_array_equal(windows[0, :, 0], np.arange(11, 31))

    def test_training_only_screening_and_preprocessor(self) -> None:
        candidate = data.define_feature_candidate_sets()[1]
        frame = pd.DataFrame(
            {c: np.arange(500, dtype=float) for c in candidate.columns}
        )
        frame.loc[:99, "dxy_ret_20"] = 0
        columns, decisions = data.screen_candidate_training_columns(
            frame, candidate, 99, self.config
        )
        self.assertNotIn("dxy_ret_20", columns)
        self.assertEqual(
            decisions.set_index("column").loc["dxy_ret_20", "reason"],
            "insufficient_training_variation",
        )
        preprocessor = data.fit_feature_preprocessor(frame, columns, 99)
        before = preprocessor.transform(frame.loc[:99, list(columns)])
        frame.loc[100:, list(columns)] = 1e9
        second = data.fit_feature_preprocessor(frame, columns, 99)
        np.testing.assert_allclose(
            before, second.transform(frame.loc[:99, list(columns)])
        )

    def test_epoch_purge_and_inner_blocks(self) -> None:
        splits = data.build_inner_validation_splits(1473, self.config)
        self.assertEqual(
            [(s.cutoff, s.stop) for s in splits],
            [(1113, 1233), (1233, 1353), (1353, 1473)],
        )

    def test_mask_and_target_scaling_roundtrip(self) -> None:
        prices = self.prices.copy()
        prices[101] = np.nan
        origins = np.array([100, 110, 120])
        labels, mask = data.build_cumulative_log_return_targets(
            prices, origins, 150, self.config.leads
        )
        mean, std = data.calculate_target_scaling_statistics(labels)
        _, response, weights = data.prepare_masked_training_arrays(
            np.ones((500, 2)), prices, origins, 150, mean, std, self.config
        )
        self.assertEqual(weights[0, 0], 0)
        self.assertEqual(response[0, 0], 0)
        np.testing.assert_allclose(
            (response * std + mean)[mask], labels[mask], rtol=1e-6
        )


if __name__ == "__main__":
    unittest.main()
