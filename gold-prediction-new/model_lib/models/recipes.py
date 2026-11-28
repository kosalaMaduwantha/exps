"""Recipe registry: one entry per frozen-model recipe, deliberately plain.

Consumers: the pipeline scripts and v2 serving resolve a ``ModelRecipe`` here.
Adding a model means implementing the contract functions (see
``docs/refactor_lstm_pipeline_plan.md`` §6 and ``docs/model_recipes.md``),
registering it below, and adding its config type. No plugin machinery.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import pandas as pd
from numpy.typing import NDArray

from model_lib.models.config import FrozenTrainingConfig
from model_lib.models.lstm import (
    forecast_future_table,
    lstm_evaluate_candidates,
    measure_feature_group_importance,
    predict_seed_log_returns,
    refit_lstm_on_available_training_data,
)
from model_lib.models.lstm.validation import validate_frozen_bundle

Array = NDArray[Any]


@dataclass(frozen=True)
class ModelRecipe:
    """The four contract callables plus identity, bound to one model family.

    ``evaluate``: ``(panel, features, folds, config, progress) -> EvaluationResult``
      — training pipeline only; downstream pipelines must never call it.
    ``fit_frozen``: ``(features, prices, columns, cutoff, seed, config) -> bundle``
    ``predict_log_returns``: ``(bundle, features, origins, config) -> Array``
    ``forecast_future``: ``(bundles, panel, features, config) -> DataFrame``
    ``measure_importance``: diagnostic per-group importance (no selection gate)
    ``validate_bundle``: ``(bundles, frozen_config) -> None`` (serving/load gate)
    """

    model_id: str
    recipe_name: str
    evaluate: Callable[..., Any]
    fit_frozen: Callable[..., Any]
    predict_log_returns: Callable[..., Array]
    forecast_future: Callable[..., pd.DataFrame]
    measure_importance: Callable[..., pd.DataFrame]
    validate_bundle: Callable[..., None]


LSTM_RECIPE = ModelRecipe(
    model_id="lstm",
    recipe_name="lstm_21_day_external",
    evaluate=lstm_evaluate_candidates,
    fit_frozen=refit_lstm_on_available_training_data,
    predict_log_returns=predict_seed_log_returns,
    forecast_future=forecast_future_table,
    measure_importance=measure_feature_group_importance,
    validate_bundle=validate_frozen_bundle,
)

_REGISTRY: dict[str, ModelRecipe] = {LSTM_RECIPE.model_id: LSTM_RECIPE}


def get_recipe(model_id: str) -> ModelRecipe:
    """Return the registered recipe; unknown ids raise ``KeyError``."""
    return _REGISTRY[model_id]


def registered_model_ids() -> tuple[str, ...]:
    """Return every registered model id, sorted for stable display."""
    return tuple(sorted(_REGISTRY))


def validate_recipe_bundle(
    recipe: ModelRecipe, bundles: list[Any], frozen: FrozenTrainingConfig
) -> None:
    """Run the recipe's bundle validation; a thin indirection keeps tests simple."""
    recipe.validate_bundle(bundles, frozen)
