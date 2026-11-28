"""Frozen-model pipeline library: the active, model-generic training stack.

Public surface: configuration (``config``), shared data preparation (``data``),
the generic selection driver (``selection``), frozen-bundle persistence
(``frozen``), the no-CV retrain path (``retraining``), and the recipe registry
(``recipes``). Model recipes live in per-model subpackages (``lstm``, later
``xgboost``). This package never imports the deprecated ``model_lib.legacy``
training stack.
"""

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
