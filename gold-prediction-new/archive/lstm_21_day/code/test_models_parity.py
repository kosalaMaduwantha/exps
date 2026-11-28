"""Decomposition parity: the transitional shim must expose the moved implementations.

These identity checks are the cheap substitute for rerunning the time-costly
cross-validation experiment: they prove the shim forwards to the very objects
that now own the behavior, so selection and refit semantics cannot drift
between the old import path and the new library.
"""

import unittest

from model_lib.experiments import lstm_21_day as shim
from model_lib.models import config, data, frozen, selection
from model_lib.models.lstm import inference, training


class ShimParityTests(unittest.TestCase):
    """The legacy import path must alias the active implementation objects."""

    def test_shim_aliases_active_implementation(self) -> None:
        self.assertIs(shim.ExperimentConfig, config.ExperimentConfig)
        self.assertIs(shim.FrozenTrainingConfig, config.FrozenTrainingConfig)
        self.assertIs(
            shim.build_cumulative_log_return_targets,
            data.build_cumulative_log_return_targets,
        )
        self.assertIs(
            shim.define_feature_candidate_sets, data.define_feature_candidate_sets
        )
        self.assertIs(
            shim.screen_candidate_training_columns,
            data.screen_candidate_training_columns,
        )
        self.assertIs(
            shim.refit_lstm_on_available_training_data,
            training.refit_lstm_on_available_training_data,
        )
        self.assertIs(
            shim.select_purged_epoch_origins, training.select_purged_epoch_origins
        )
        self.assertIs(shim.FittedSeedModel, inference.FittedSeedModel)
        self.assertIs(shim.predict_seed_log_returns, inference.predict_seed_log_returns)
        self.assertIs(
            shim.measure_feature_group_importance,
            inference.measure_feature_group_importance,
        )
        self.assertIs(
            shim.calculate_forecast_metrics, selection.calculate_forecast_metrics
        )
        self.assertIs(
            shim.select_best_external_feature_candidate,
            selection.select_best_external_feature_candidate,
        )
        self.assertIs(shim.save_ensemble, frozen.save_ensemble)
        self.assertIs(
            shim.forecast_from_saved_ensemble, frozen.forecast_from_saved_ensemble
        )

    def test_shim_selection_wrapper_binds_lstm_recipe(self) -> None:
        from model_lib.models.lstm import lstm_evaluate_candidates

        # The wrapper forwards to the recipe binding, not a duplicated driver.
        self.assertIs(
            shim.evaluate_candidate_across_validation_splits.__globals__[
                "lstm_evaluate_candidates"
            ],
            lstm_evaluate_candidates,
        )


if __name__ == "__main__":
    unittest.main()
