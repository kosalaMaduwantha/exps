"""Deprecated transitional shim for the original ``lstm_21_day`` experiment module.

The implementation was decomposed into ``model_lib.models`` (behavior-preserving
move). This shim keeps the historical import path — notebook 08 and the retired
``scripts/run_lstm_21_day_external.py`` — working until the deferred cleanup in
``docs/refactor_lstm_pipeline_plan.md`` (§12 step 10). New code must import from
``model_lib.models`` instead.

One signature changed deliberately: ``load_ensemble`` now also returns the raw
manifest dictionary as its third element.
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable

import pandas as pd

from model_lib.models.config import (
    ChronologicalSplit as ChronologicalSplit,
    ExperimentConfig as ExperimentConfig,
    FeatureCandidate as FeatureCandidate,
    FrozenTrainingConfig as FrozenTrainingConfig,
)
from model_lib.models.data import (
    EXTERNAL_GROUPS as EXTERNAL_GROUPS,
    GOLD_COLUMNS as GOLD_COLUMNS,
    audit_external_feature_availability as audit_external_feature_availability,
    build_cumulative_log_return_targets as build_cumulative_log_return_targets,
    build_feature_sequence_windows as build_feature_sequence_windows,
    build_inner_validation_splits as build_inner_validation_splits,
    calculate_target_scaling_statistics as calculate_target_scaling_statistics,
    define_feature_candidate_sets as define_feature_candidate_sets,
    fit_feature_preprocessor as fit_feature_preprocessor,
    prepare_experiment_features as prepare_experiment_features,
    prepare_masked_training_arrays as prepare_masked_training_arrays,
    screen_candidate_training_columns as screen_candidate_training_columns,
    select_evaluation_forecast_origins as select_evaluation_forecast_origins,
    select_training_forecast_origins as select_training_forecast_origins,
    transform_feature_rows as transform_feature_rows,
)
from model_lib.models.frozen import (
    forecast_from_saved_ensemble as forecast_from_saved_ensemble,
    load_ensemble as load_ensemble,
    save_ensemble as save_ensemble,
)
from model_lib.models.lstm import (
    FittedSeedModel as FittedSeedModel,
    choose_training_epoch_count as choose_training_epoch_count,
    create_lstm_model as create_lstm_model,
    elementwise_squared_error as elementwise_squared_error,
    forecast_future_table as forecast_future_table,
    lstm_evaluate_candidates as lstm_evaluate_candidates,
    measure_feature_group_importance as measure_feature_group_importance,
    predict_seed_log_returns as predict_seed_log_returns,
    refit_lstm_on_available_training_data as refit_lstm_on_available_training_data,
    select_purged_epoch_origins as select_purged_epoch_origins,
)
from model_lib.models.publishing import (
    publish_frozen_selection as publish_frozen_selection,
)
from model_lib.models.recipes import LSTM_RECIPE as _LSTM_RECIPE
from model_lib.models.selection import (
    EvaluationResult as EvaluationResult,
    RecipeHooks as RecipeHooks,
    build_prediction_rows as build_prediction_rows,
    calculate_checkpoint_selection_score as calculate_checkpoint_selection_score,
    calculate_forecast_metrics as calculate_forecast_metrics,
    select_best_external_feature_candidate as select_best_external_feature_candidate,
    summarize_candidate_comparisons as summarize_candidate_comparisons,
)


def save_final_forecast_and_report(
    result: EvaluationResult,
    panel: pd.DataFrame,
    features: pd.DataFrame,
    output: Path,
    config: ExperimentConfig,
    source_config: dict,
    inventory: pd.DataFrame,
) -> pd.DataFrame:
    """Backwards-compatible wrapper publishing with the LSTM recipe bound."""
    return publish_frozen_selection(
        result, panel, features, output, config, source_config, inventory, _LSTM_RECIPE
    )


def evaluate_candidate_across_validation_splits(
    panel: pd.DataFrame,
    features: pd.DataFrame,
    folds: pd.DataFrame,
    config: ExperimentConfig,
    progress: Callable[[str], None] = print,
) -> EvaluationResult:
    """Backwards-compatible wrapper binding the LSTM recipe into the generic driver."""
    return lstm_evaluate_candidates(panel, features, folds, config, progress)
