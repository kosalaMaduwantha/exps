"""LSTM recipe package: training, inference and publishing for the 21-lead model.

The public recipe binding lives here: ``lstm_evaluate_candidates`` wraps the
generic selection driver with this recipe's callables, and the other names
re-export the recipe modules for direct use. Importing the package does not
import TensorFlow.
"""

from __future__ import annotations

from typing import Callable

import pandas as pd

from model_lib.models.config import ExperimentConfig
from model_lib.models.lstm.inference import (
    FittedSeedModel,
    forecast_future_table,
    measure_feature_group_importance,
    predict_seed_log_returns,
)
from model_lib.models.lstm.training import (
    choose_training_epoch_count,
    create_lstm_model,
    elementwise_squared_error,
    refit_lstm_on_available_training_data,
    select_purged_epoch_origins,
)
from model_lib.models.selection import (
    EvaluationResult,
    RecipeHooks,
    evaluate_candidates,
)

__all__ = [
    "EvaluationResult",
    "FittedSeedModel",
    "RecipeHooks",
    "choose_training_epoch_count",
    "create_lstm_model",
    "elementwise_squared_error",
    "forecast_future_table",
    "lstm_evaluate_candidates",
    "lstm_hooks",
    "measure_feature_group_importance",
    "predict_seed_log_returns",
    "refit_lstm_on_available_training_data",
    "select_purged_epoch_origins",
]


def lstm_hooks() -> RecipeHooks:
    """Return this recipe's callables bound for the generic selection driver."""
    return RecipeHooks(
        fit_frozen=refit_lstm_on_available_training_data,
        predict_log_returns=predict_seed_log_returns,
        measure_importance=measure_feature_group_importance,
    )


def lstm_evaluate_candidates(
    panel: pd.DataFrame,
    features: pd.DataFrame,
    folds: pd.DataFrame,
    config: ExperimentConfig,
    progress: Callable[[str], None] = print,
) -> EvaluationResult:
    """Run the external-feature selection experiment for this recipe."""
    return evaluate_candidates(panel, features, folds, config, lstm_hooks(), progress)
