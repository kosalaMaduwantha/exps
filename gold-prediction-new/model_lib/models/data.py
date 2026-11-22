"""Shared data preparation for the frozen-model recipes.

Consumers: ``model_lib.models.lstm`` recipes, ``model_lib.models.selection``
and the pipeline scripts. This module owns feature preparation, candidate sets,
chronological splits, cumulative log-return targets and sequence windows. It
never imports TensorFlow and performs no fitting of predictive models.

An origin is an integer row position, and cutoffs are inclusive. The module
never downloads data or mutates prepared inputs.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from model_lib.models.config import (
    ChronologicalSplit,
    ExperimentConfig,
    FeatureCandidate,
)

Array = NDArray[Any]

# The five gold-history channels every candidate shares; never screened away.
GOLD_COLUMNS = (
    "gold_ret_1_observed",
    "gold_ret_5",
    "gold_ret_20",
    "gold_vol_20",
    "gold_missing",
)
EXTERNAL_GROUPS = {
    "rates": ("yield10_chg_5", "yield10_chg_20", "yield_spread"),
    "oil": ("brent_spot_ret_5", "brent_spot_ret_20", "wti_chg_5", "wti_chg_20"),
    "usd_monthly": ("dxy_ret_20", "dxy_age_days"),
    "risk": ("gpr_ma7", "gpr_acts_ma7", "gpr_threats_ma7"),
    "inflation_policy": ("cpi_yoy", "cpi_mom", "fed_chg_20"),
}


def define_feature_candidate_sets() -> tuple[FeatureCandidate, ...]:
    """Return five fixed candidates, all sharing the identical gold baseline."""
    definitions = (
        ("gold_only", ()),
        ("rates_dollar", ("rates", "usd_monthly")),
        ("market_risk", ("rates", "usd_monthly", "risk")),
        ("macro_drivers", ("rates", "usd_monthly", "inflation_policy")),
        ("broad_external", ("rates", "usd_monthly", "risk", "inflation_policy", "oil")),
    )
    return tuple(
        FeatureCandidate(
            name,
            groups,
            GOLD_COLUMNS
            + tuple(col for group in groups for col in EXTERNAL_GROUPS[group]),
        )
        for name, groups in definitions
    )


def prepare_experiment_features(
    panel: pd.DataFrame, prepared: pd.DataFrame
) -> pd.DataFrame:
    """Copy aligned causal features and add returns from consecutive observed quotes."""
    if not panel.index.equals(prepared.index):
        raise ValueError("Price and feature rows must share the same ordered index.")
    if not panel.index.is_monotonic_increasing or not panel.index.is_unique:
        raise ValueError("Expected a unique chronological index.")
    prices = panel["y"].to_numpy(dtype=float)
    if ((~np.isnan(prices)) & ((~np.isfinite(prices)) | (prices <= 0))).any():
        raise ValueError("Observed gold prices must be finite and positive.")
    features = prepared.copy()
    # diff keeps a gap missing rather than measuring a return across an invented quote.
    features["gold_ret_1_observed"] = np.log(panel["y"]).diff()
    required = {
        col
        for candidate in define_feature_candidate_sets()
        for col in candidate.columns
    }
    missing = required - set(features)
    if missing:
        raise ValueError(f"Missing prepared columns: {sorted(missing)}")
    return features


def audit_external_feature_availability(
    features: pd.DataFrame, inventory: pd.DataFrame
) -> pd.DataFrame:
    """Describe data limitations; full-history coverage here is audit-only, not selection."""
    audit = inventory.copy()
    audit["warning"] = np.where(
        audit["frequency"].eq("monthly"),
        "Monthly input: limited updates within a 21-weekday forecast horizon.",
        "",
    )
    audit["historical_vintages_verified"] = False
    # Derived features do not map one-to-one to raw series, so report separately.
    audit.attrs["feature_missing_fraction"] = features.isna().mean().to_dict()
    return audit


def screen_candidate_training_columns(
    features: pd.DataFrame,
    candidate: FeatureCandidate,
    cutoff: int,
    config: ExperimentConfig,
) -> tuple[tuple[str, ...], pd.DataFrame]:
    """Screen external columns on all feature rows through cutoff; keep the gold baseline.

    Only coverage and variation are gates. Correlation, VIF, univariate mutual
    information and fitted importance do not decide eligibility in this version.
    """
    records: list[dict[str, Any]] = []
    kept: list[str] = []
    for column in candidate.columns:
        values = features.iloc[: cutoff + 1][column].replace([np.inf, -np.inf], np.nan)
        coverage = float(values.notna().mean())
        distinct = int(values.nunique())
        reason = "kept"
        if column in GOLD_COLUMNS:
            reason = "always_kept_gold_baseline"
        elif coverage < config.minimum_coverage:
            reason = "insufficient_training_coverage"
        elif distinct < config.minimum_distinct:
            reason = "insufficient_training_variation"
        if reason in ("kept", "always_kept_gold_baseline"):
            kept.append(column)
        records.append(
            dict(column=column, coverage=coverage, distinct=distinct, reason=reason)
        )
    return tuple(kept), pd.DataFrame(records)


def select_training_forecast_origins(
    prices: Array,
    cutoff: int,
    config: ExperimentConfig,
) -> Array:
    """Choose observed anchors with full in-bounds horizons and usable context."""
    if cutoff >= len(prices) or cutoff < 0:
        raise ValueError("Training cutoff must be inside the price array.")
    origins = np.arange(max(60, config.lookback - 1), cutoff - max(config.leads) + 1)
    observed = np.isfinite(prices) & (prices > 0)
    targets = origins[:, None] + np.asarray(config.leads)
    origins = origins[observed[origins] & observed[targets].any(axis=1)]
    long_gap = pd.Series(~observed).rolling(6, min_periods=6).sum().ge(6).to_numpy()
    keep = [not long_gap[o - config.lookback + 1 : o + 1].any() for o in origins]
    return origins[np.asarray(keep, dtype=bool)]


def select_evaluation_forecast_origins(
    prices: Array,
    split: ChronologicalSplit,
    config: ExperimentConfig,
) -> Array:
    """Start after training, use fixed spacing, and fit lead 21 inside inclusive stop."""
    if not 0 <= split.cutoff < split.stop < len(prices):
        raise ValueError("Evaluation boundaries must be ordered and in bounds.")
    origins = np.arange(
        max(split.cutoff + 1, config.lookback - 1),
        split.stop - max(config.leads) + 1,
        config.stride,
    )
    origins = origins[np.isfinite(prices[origins]) & (prices[origins] > 0)]
    if not len(origins):
        raise ValueError(f"No evaluation origins for {split.identifier}.")
    return origins


def build_cumulative_log_return_targets(
    prices: Array,
    origins: Array,
    cutoff: int,
    leads: tuple[int, ...],
) -> tuple[Array, Array]:
    """Return (labels, valid), shaped (origins, leads), without reading post-cutoff targets.

    Missing target quotes become NaN/False. All indices must be in bounds, even
    for masked targets. Invalid observed prices raise rather than silently train.
    """
    if origins.ndim != 1 or not np.issubdtype(origins.dtype, np.integer):
        raise ValueError("Origins must be a one-dimensional integer array.")
    targets = origins[:, None] + np.asarray(leads)[None, :]
    if origins.size and (origins.min() < 0 or targets.max() >= len(prices)):
        raise ValueError("An origin or target index is out of bounds.")
    anchors = prices[origins]
    if not (np.isfinite(anchors) & (anchors > 0)).all():
        raise ValueError("Origin prices must be finite and positive.")
    target_prices = np.full(targets.shape, np.nan)
    inside = targets <= cutoff
    target_prices[inside] = prices[targets[inside]]
    observed = ~np.isnan(target_prices)
    if (observed & ((~np.isfinite(target_prices)) | (target_prices <= 0))).any():
        raise ValueError("Observed target prices must be finite and positive.")
    valid = inside & np.isfinite(target_prices)
    labels = np.full(targets.shape, np.nan)
    # Broadcast each anchor across leads, then calculate only usable ratios.
    anchor_matrix = np.broadcast_to(anchors[:, None], targets.shape)
    labels[valid] = np.log(target_prices[valid] / anchor_matrix[valid])
    return labels, valid


def build_feature_sequence_windows(
    transformed: Array,
    origins: Array,
    lookback: int,
) -> Array:
    """Return float32 (samples, lookback, features) windows ending at each origin."""
    if (
        not len(origins)
        or origins.min() < lookback - 1
        or origins.max() >= len(transformed)
    ):
        raise ValueError("Origins must have complete in-bounds context windows.")
    return np.stack([transformed[o - lookback + 1 : o + 1] for o in origins]).astype(
        "float32"
    )


def calculate_target_scaling_statistics(labels: Array) -> tuple[Array, Array]:
    """Compute per-lead training-only mean/std, excluding masked NaN labels."""
    mean = np.nanmean(labels, axis=0)
    std = np.nanstd(labels, axis=0)
    if not np.isfinite(mean).all():
        raise ValueError("Every lead needs an observed training label.")
    return mean, np.where(std > 1e-8, std, 1.0)


def fit_feature_preprocessor(
    features: pd.DataFrame,
    columns: tuple[str, ...],
    cutoff: int,
) -> Pipeline:
    """Fit median imputation and standardization on rows through inclusive cutoff."""
    preprocessor = make_pipeline(
        SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler()
    )
    preprocessor.fit(
        features.iloc[: cutoff + 1][list(columns)].replace([np.inf, -np.inf], np.nan)
    )
    return preprocessor


def transform_feature_rows(
    preprocessor: Pipeline,
    features: pd.DataFrame,
    columns: tuple[str, ...],
    stop: int,
) -> Array:
    """Transform through an inclusive row boundary without updating fitted statistics."""
    return np.asarray(
        preprocessor.transform(
            features.iloc[: stop + 1][list(columns)].replace([np.inf, -np.inf], np.nan)
        )
    )


def prepare_masked_training_arrays(
    transformed: Array,
    prices: Array,
    origins: Array,
    cutoff: int,
    mean: Array,
    std: Array,
    config: ExperimentConfig,
) -> tuple[Array, Array, Array]:
    """Return windows, standardized targets and per-lead observation weights."""
    labels, mask = build_cumulative_log_return_targets(
        prices, origins, cutoff, config.leads
    )
    # Zero is a placeholder only: zero weights exclude missing targets from loss.
    response = np.where(mask, (labels - mean) / std, 0.0).astype("float32")
    inputs = build_feature_sequence_windows(transformed, origins, config.lookback)
    return inputs, response, mask.astype("float32")


def build_inner_validation_splits(
    outer_cutoff: int,
    config: ExperimentConfig,
) -> tuple[ChronologicalSplit, ...]:
    """Divide the final validation_steps rows of outer training into expanding-history blocks."""
    first = outer_cutoff - config.validation_steps
    if first < 0:
        raise ValueError("Not enough history for the configured inner validation.")
    edges = np.linspace(first, outer_cutoff, config.inner_splits + 1, dtype=int)
    return tuple(
        ChronologicalSplit(f"inner_{i + 1}", int(edges[i]), int(edges[i + 1]))
        for i in range(config.inner_splits)
    )
