"""LSTM recipe inference: seed-ensemble prediction, diagnostics and future forecasts.

Consumers: ``model_lib.models.selection`` (via injected recipe hooks),
``model_lib.models.frozen`` and the forecast/serving paths. Importing this
module does not import TensorFlow; TensorFlow loads only inside the functions
that need it, so pure data tests stay inexpensive.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from sklearn.pipeline import Pipeline

from model_lib.models.config import ExperimentConfig, FeatureCandidate
from model_lib.models.data import (
    EXTERNAL_GROUPS,
    build_cumulative_log_return_targets,
    build_feature_sequence_windows,
    transform_feature_rows,
)
from model_lib.models.selection import (
    calculate_checkpoint_selection_score,
    calculate_forecast_metrics,
)

Array = NDArray[Any]


@dataclass
class FittedSeedModel:
    """Everything needed to reproduce one seed's predictions in the original units."""

    model: Any
    preprocessor: Pipeline
    columns: tuple[str, ...]
    target_mean: Array
    target_std: Array
    best_epochs: int
    seed: int
    cutoff: int


def predict_seed_log_returns(
    bundle: FittedSeedModel,
    features: pd.DataFrame,
    origins: Array,
    config: ExperimentConfig,
) -> Array:
    """Predict cumulative returns without refitting or reading features beyond the last origin."""
    transformed = transform_feature_rows(
        bundle.preprocessor, features, bundle.columns, int(origins.max())
    )
    inputs = build_feature_sequence_windows(transformed, origins, config.lookback)
    # Direct inference avoids building a new predict() data pipeline for each comparison.
    standardized = np.asarray(bundle.model(inputs, training=False))
    return standardized * bundle.target_std + bundle.target_mean


def measure_feature_group_importance(
    bundles: list[FittedSeedModel],
    features: pd.DataFrame,
    prices: Array,
    origins: Array,
    stop: int,
    candidate: FeatureCandidate,
    config: ExperimentConfig,
) -> pd.DataFrame:
    """Circularly shift complete groups on inner validation; diagnostic only, no selection gate."""
    labels, mask = build_cumulative_log_return_targets(
        prices, origins, stop, config.leads
    )
    baseline_returns = np.mean(
        [
            predict_seed_log_returns(bundle, features, origins, config)
            for bundle in bundles
        ],
        axis=0,
    )
    baseline = calculate_checkpoint_selection_score(
        calculate_forecast_metrics(
            baseline_returns, labels, mask, prices[origins], config
        ),
        config,
    )
    rng = np.random.default_rng(42)
    lower, upper = int(origins.min()) - config.lookback + 1, int(origins.max()) + 1
    rows: list[dict[str, Any]] = []
    for group in candidate.groups:
        columns = [col for col in EXTERNAL_GROUPS[group] if col in bundles[0].columns]
        if not columns:
            continue
        differences = []
        for _ in range(config.importance_repeats):
            changed = features.copy()
            shift = int(
                rng.integers(min(config.lookback, upper - lower - 1), upper - lower)
            )
            # Roll the same rows in every group channel to preserve within-group alignment.
            positions = changed.columns.get_indexer(columns)
            changed.iloc[lower:upper, positions] = np.roll(
                features.iloc[lower:upper, positions].to_numpy(), shift, axis=0
            )
            estimated = np.mean(
                [
                    predict_seed_log_returns(bundle, changed, origins, config)
                    for bundle in bundles
                ],
                axis=0,
            )
            shifted_score = calculate_checkpoint_selection_score(
                calculate_forecast_metrics(
                    estimated, labels, mask, prices[origins], config
                ),
                config,
            )
            differences.append(shifted_score - baseline)
        rows.append(
            dict(
                group=group,
                mean_importance=float(np.mean(differences)),
                std_importance=float(np.std(differences)),
            )
        )
    return pd.DataFrame(rows)


def forecast_future_table(
    bundles: list[FittedSeedModel],
    panel: pd.DataFrame,
    features: pd.DataFrame,
    config: ExperimentConfig,
) -> pd.DataFrame:
    """Build the future 21-lead forecast from the latest observed origin.

    Inference only: no refit, and features are read exclusively through the
    forecast origin so no post-origin information can enter the inputs.
    """
    prices = panel["y"].to_numpy(dtype=float)
    latest = int(np.flatnonzero(np.isfinite(prices))[-1])
    origins = np.array([latest])
    expected = np.mean(
        [
            predict_seed_log_returns(bundle, features, origins, config)
            for bundle in bundles
        ],
        axis=0,
    )
    return pd.DataFrame(
        dict(
            origin=panel.index[latest],
            lead=config.leads,
            target_date=[
                panel.index[latest] + pd.offsets.BDay(lead) for lead in config.leads
            ],
            origin_price=prices[latest],
            forecast=prices[latest] * np.exp(expected[0]),
            checkpoint=np.isin(config.leads, config.checkpoints),
        )
    )
