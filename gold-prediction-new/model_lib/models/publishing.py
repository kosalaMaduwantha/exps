"""Generic frozen-selection publishing: refit the winner, freeze it, write reports.

Consumers: the training pipeline (``scripts/train_model.py``). All backend work
enters through the recipe, so this module has no model-specific code. Smoke
results can never reach the publication path.
"""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from model_lib.models.config import ExperimentConfig
from model_lib.models.data import (
    GOLD_COLUMNS,
    audit_external_feature_availability,
    define_feature_candidate_sets,
    screen_candidate_training_columns,
)
from model_lib.models.frozen import (
    compute_schema_digest,
    load_ensemble,
    prepared_data_digest,
    save_ensemble,
)
from model_lib.models.recipes import ModelRecipe
from model_lib.models.selection import EvaluationResult, summarize_candidate_comparisons


def publish_frozen_selection(
    result: EvaluationResult,
    panel: pd.DataFrame,
    features: pd.DataFrame,
    output: Path,
    config: ExperimentConfig,
    source_config: dict[str, Any],
    inventory: pd.DataFrame,
    recipe: ModelRecipe,
) -> pd.DataFrame:
    """Refit the winning external candidate, save diagnostics and verify reload parity.

    Smoke results cannot reach this publication path. The final all-history refit
    is a future forecast, not an untouched-test accuracy estimate.
    """
    if config.smoke:
        raise ValueError("Smoke mode cannot select and publish a final forecast.")
    candidate = next(
        c
        for c in define_feature_candidate_sets()
        if c.identifier == result.selected_candidate
    )
    prices = panel["y"].to_numpy(dtype=float)
    latest = int(np.flatnonzero(np.isfinite(prices))[-1])
    columns, final_screen = screen_candidate_training_columns(
        features, candidate, latest, config
    )
    if not (set(columns) - set(GOLD_COLUMNS)):
        raise ValueError("Final candidate has no usable external features.")
    bundles = [
        recipe.fit_frozen(features, prices, columns, latest, seed, config)
        for seed in config.seeds
    ]
    origins = np.array([latest])
    expected = np.mean(
        [
            recipe.predict_log_returns(bundle, features, origins, config)
            for bundle in bundles
        ],
        axis=0,
    )
    forecast = recipe.forecast_future(bundles, panel, features, config)
    # Verify that loading the serialized networks reproduces the in-memory forecast.
    save_ensemble(
        bundles,
        output,
        config,
        model_id=recipe.model_id,
        recipe=recipe.recipe_name,
        selected_candidate=candidate.identifier,
        schema_digest=compute_schema_digest(recipe.recipe_name, columns, config),
        data_digest=prepared_data_digest(),
        training_cutoff=str(panel.index[latest].date()),
    )
    reloaded_bundles, reloaded_config, _ = load_ensemble(output)
    restored = np.mean(
        [
            recipe.predict_log_returns(bundle, features, origins, reloaded_config)
            for bundle in reloaded_bundles
        ],
        axis=0,
    )
    np.testing.assert_allclose(restored, expected, rtol=1e-5, atol=1e-6)
    seed_variability, paired_comparisons = summarize_candidate_comparisons(
        result, config
    )
    tables = {
        "inner_seed_variability": seed_variability,
        "outer_paired_comparisons": paired_comparisons,
        "inner_metrics_by_lead": result.inner_metrics,
        "inner_candidate_scores": result.inner_scores,
        "screening_decisions": result.screening_decisions,
        "development_metrics_by_lead": result.outer_metrics,
        "development_predictions": result.outer_predictions,
        "inner_group_importance": result.group_importance,
        "split_boundaries": result.splits,
        "candidate_ranking": result.final_ranking,
        "final_screening_decisions": final_screen,
        "future_forecast": forecast,
        "availability_audit": audit_external_feature_availability(features, inventory),
    }
    for name, table in tables.items():
        table.to_csv(output / f"{name}.csv", index=False)
    experiment = dict(
        recipe=recipe.recipe_name,
        config=asdict(config),
        source_config=source_config,
        selected_candidate=candidate.identifier,
        columns=list(columns),
        candidates=[asdict(c) for c in define_feature_candidate_sets()],
        final_epochs={str(bundle.seed): bundle.best_epochs for bundle in bundles},
        forecast_origin=str(panel.index[latest]),
        interpretation="External-feature constraint; no untouched-test claim.",
    )
    (output / "experiment.json").write_text(
        json.dumps(experiment, indent=2), encoding="utf-8"
    )
    ensemble_scores = result.inner_scores.loc[result.inner_scores.seed.eq("ensemble")]
    gold_score = ensemble_scores.loc[
        ensemble_scores.candidate.eq("gold_only"), "selection_score"
    ].mean()
    winner_score = float(
        result.final_ranking.loc[
            result.final_ranking.selected, "mean_inner_relative_mae"
        ].iloc[0]
    )
    # Pair outer results by fold and lead, rather than comparing unrelated periods.
    outer = result.outer_metrics.loc[
        result.outer_metrics.seed.eq("ensemble")
        & result.outer_metrics.lead.isin(config.checkpoints)
    ]
    fold_scores = outer.groupby(["fold", "role", "candidate"]).relative_mae.mean()
    paired_checkpoint_summary = (
        paired_comparisons.loc[paired_comparisons.checkpoint]
        .groupby("fold")[
            [
                "relative_mae_improvement_vs_gold_only",
                "relative_mae_improvement_vs_persistence",
            ]
        ]
        .mean()
    )
    report = (
        f"# External-feature selection for {recipe.model_id}\n\n"
        f"Selected candidate: **{candidate.identifier}**.\n\n"
        f"Inputs: {', '.join(columns)}.\n\n"
        f"Mean inner checkpoint relative MAE: {winner_score:.6f}; "
        f"gold-only: {gold_score:.6f}; persistence: 1.000000.\n\n"
        f"Beats gold-only on inner score: {winner_score < gold_score}. "
        f"Beats persistence on inner score: {winner_score < 1.0}.\n\n"
        "Selection uses equally weighted inner blocks and mean seed log-return predictions. "
        "Only external candidates are eligible; ties within 0.001 prefer fewer declared columns. "
        "Outer scores do not enter ranking. Seed and block variation are descriptive, "
        "not statistical significance. Final refit has no fresh untouched-test result.\n\n"
        "## Outer checkpoint scores\n\n"
        f"~~~text\n{fold_scores.to_string()}\n~~~\n\n"
        "## Paired outer error improvements (positive is better)\n\n"
        f"~~~text\n{paired_checkpoint_summary.to_string()}\n~~~\n\n"
        "Seed variability is saved in inner_seed_variability.csv; paired per-lead "
        "comparisons are saved in outer_paired_comparisons.csv.\n\n"
        "Historical macro vintages are unavailable; publication dates are assumed. "
        "Dollar data is monthly. Future dates follow weekdays, not exchange holidays.\n"
    )
    (output / "selection_report.md").write_text(report, encoding="utf-8")
    return forecast
