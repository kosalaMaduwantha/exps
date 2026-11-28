"""Generic candidate-selection driver and scoring shared by every recipe.

Consumers: recipe modules (``model_lib.models.lstm``) bind their fit/predict/
importance callables into ``RecipeHooks`` and call ``evaluate_candidates``; the
training pipeline saves the resulting selection. This module contains no
model-specific code: all backend work enters through the injected hooks.

Selection policy (unchanged): inner blocks receive equal weight; outer scores
never enter the final ranking; only external candidates are eligible.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Any, Callable

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from model_lib.models.config import (
    ChronologicalSplit,
    ExperimentConfig,
    FeatureCandidate,
)
from model_lib.models.data import (
    GOLD_COLUMNS,
    build_cumulative_log_return_targets,
    build_inner_validation_splits,
    define_feature_candidate_sets,
    screen_candidate_training_columns,
    select_evaluation_forecast_origins,
)

if TYPE_CHECKING:  # Type-only: keeps this module free of recipe/backend imports.
    from model_lib.models.lstm.inference import FittedSeedModel

Array = NDArray[Any]


@dataclass(frozen=True)
class RecipeHooks:
    """Recipe-bound callables the generic selection driver invokes.

    ``fit_frozen``: ``(features, prices, columns, cutoff, seed, config) -> bundle``
    ``predict_log_returns``: ``(bundle, features, origins, config) -> (origins, leads)``
    ``measure_importance``: ``(bundles, features, prices, origins, stop, candidate,
    config) -> DataFrame`` (diagnostic only)
    """

    fit_frozen: Callable[..., Any]
    predict_log_returns: Callable[..., Array]
    measure_importance: Callable[..., pd.DataFrame]


@dataclass
class EvaluationResult:
    """Tables and final ranking from development data; no fitted outer models retained."""

    inner_metrics: pd.DataFrame
    inner_scores: pd.DataFrame
    screening_decisions: pd.DataFrame
    outer_metrics: pd.DataFrame
    outer_predictions: pd.DataFrame
    group_importance: pd.DataFrame
    splits: pd.DataFrame
    final_ranking: pd.DataFrame
    selected_candidate: str


def calculate_forecast_metrics(
    predictions: Array,
    labels: Array,
    mask: Array,
    anchors: Array,
    config: ExperimentConfig,
) -> pd.DataFrame:
    """Calculate per-lead errors on identical observed labels, relative to zero return."""
    records: list[dict[str, Any]] = []
    for index, lead in enumerate(config.leads):
        valid = mask[:, index]
        actual = labels[valid, index]
        estimated = predictions[valid, index]
        if not valid.any() or not np.isfinite(estimated).all():
            raise ValueError(
                f"Missing labels or nonfinite predictions for lead {lead}."
            )
        error = estimated - actual
        persistence = float(np.mean(np.abs(actual)))
        nonflat = actual != 0
        price_error = anchors[valid] * (np.exp(estimated) - np.exp(actual))
        records.append(
            dict(
                lead=lead,
                n=int(valid.sum()),
                return_mae=float(np.mean(np.abs(error))),
                return_rmse=float(np.sqrt(np.mean(error**2))),
                persistence_return_mae=persistence,
                relative_mae=float(np.mean(np.abs(error)) / persistence)
                if persistence
                else np.nan,
                price_mae=float(np.mean(np.abs(price_error))),
                directional_accuracy=float(
                    np.mean(np.sign(estimated[nonflat]) == np.sign(actual[nonflat]))
                )
                if nonflat.any()
                else np.nan,
            )
        )
    return pd.DataFrame(records)


def calculate_checkpoint_selection_score(
    metrics: pd.DataFrame, config: ExperimentConfig
) -> float:
    """Average the four relative-MAE ratios equally; fail on incomplete comparisons."""
    values = metrics.set_index("lead").reindex(config.checkpoints)["relative_mae"]
    if not np.isfinite(values).all():
        raise ValueError("Every required checkpoint needs a finite relative MAE.")
    return float(values.mean())


def build_prediction_rows(
    panel: pd.DataFrame,
    origins: Array,
    predictions: Array,
    stop: int,
    fold: str,
    candidate: str,
    config: ExperimentConfig,
) -> pd.DataFrame:
    """Make a long price table for observed targets and the unchanged-price reference."""
    prices = panel["y"].to_numpy(dtype=float)
    labels, mask = build_cumulative_log_return_targets(
        prices, origins, stop, config.leads
    )
    sample, output = np.where(mask)
    targets = origins[sample] + np.asarray(config.leads)[output]
    anchors = prices[origins[sample]]
    return pd.DataFrame(
        dict(
            fold=fold,
            candidate=candidate,
            origin=panel.index[origins[sample]],
            target_date=panel.index[targets],
            lead=np.asarray(config.leads)[output],
            actual=anchors * np.exp(labels[sample, output]),
            prediction=anchors * np.exp(predictions[sample, output]),
            baseline=anchors,
        )
    )


def select_best_external_feature_candidate(
    scores: pd.DataFrame,
    candidates: tuple[FeatureCandidate, ...],
    config: ExperimentConfig,
) -> tuple[str, pd.DataFrame]:
    """Rank only complete eligible ensembles using inner scores, never outer performance."""
    ensembles = scores.loc[scores["seed"].eq("ensemble")]
    # Require every eligible candidate to have a result for the same inner blocks.
    expected = set(zip(ensembles["fold"], ensembles["split"]))
    rows: list[dict[str, Any]] = []
    for candidate in candidates:
        if not candidate.uses_external_features:
            continue
        subset = ensembles.loc[ensembles.candidate.eq(candidate.identifier)]
        # A candidate must survive screening and finish every compared inner block.
        pairs = list(zip(subset["fold"], subset["split"]))
        eligible = (
            len(pairs) == len(expected)
            and set(pairs) == expected
            and not subset.empty
            and subset["eligible"].all()
            and np.isfinite(subset["selection_score"]).all()
        )
        rows.append(
            dict(
                candidate=candidate.identifier,
                eligible=bool(eligible),
                declared_columns=len(candidate.columns),
                mean_inner_relative_mae=float(subset.selection_score.mean())
                if eligible
                else np.nan,
            )
        )
    ranking = pd.DataFrame(rows)
    eligible_rows = ranking.loc[ranking.eligible]
    if eligible_rows.empty:
        raise ValueError(
            "No external candidate completed every required inner comparison."
        )
    # Within the tolerance, prefer fewer declared features and then a stable name.
    minimum = eligible_rows.mean_inner_relative_mae.min()
    tied = eligible_rows.loc[
        eligible_rows.mean_inner_relative_mae <= minimum + config.tie_tolerance
    ].sort_values(["declared_columns", "candidate"])
    winner = str(tied.iloc[0].candidate)
    ranking["selected"] = ranking.candidate.eq(winner)
    return winner, ranking.sort_values(
        ["selected", "mean_inner_relative_mae", "candidate"],
        ascending=[False, True, True],
    ).reset_index(drop=True)


def evaluate_candidates(
    panel: pd.DataFrame,
    features: pd.DataFrame,
    folds: pd.DataFrame,
    config: ExperimentConfig,
    hooks: RecipeHooks,
    progress: Callable[[str], None] = print,
) -> EvaluationResult:
    """Compare fixed candidates and seed ensembles, then report the selection on later folds.

    Inner blocks receive equal weight. Outer scores never enter the final ranking.
    Smoke mode reduces folds/seeds/epochs but retains all five feature candidates.
    All backend work enters through ``hooks``, so this driver is recipe-agnostic.
    """
    # Define the same candidate sets for every fold and extract observed prices.
    candidates = define_feature_candidate_sets()
    prices = panel["y"].to_numpy(dtype=float)
    inner_metrics: list[pd.DataFrame] = []
    inner_scores: list[dict[str, Any]] = []
    screening: list[pd.DataFrame] = []
    outer_metrics: list[pd.DataFrame] = []
    predictions: list[pd.DataFrame] = []
    importance: list[pd.DataFrame] = []
    split_records: list[dict[str, Any]] = []
    # The previously viewed holdout is excluded from development comparisons.
    development = folds.loc[folds["fold"].ne("holdout")]

    if config.smoke:
        development = development.iloc[:1]

    for fold in development.itertuples(index=False):
        fold_scores: list[dict[str, Any]] = []

        # Each inner block uses earlier rows for fitting and later rows for scoring.
        for split in build_inner_validation_splits(int(fold.cutoff), config):
            origins = select_evaluation_forecast_origins(prices, split, config)
            labels, mask = build_cumulative_log_return_targets(
                prices, origins, split.stop, config.leads
            )
            split_records.append(dict(fold=fold.fold, stage="inner", **asdict(split)))

            # All candidates share these origins and observed-target masks.
            for candidate in candidates:
                # Screen features using this split's training history only.
                columns, decisions = screen_candidate_training_columns(
                    features, candidate, split.cutoff, config
                )
                screening.append(
                    decisions.assign(
                        fold=fold.fold,
                        split=split.identifier,
                        candidate=candidate.identifier,
                    )
                )
                eligible = not candidate.uses_external_features or bool(
                    set(columns) - set(GOLD_COLUMNS)
                )
                metadata = dict(
                    fold=fold.fold,
                    split=split.identifier,
                    candidate=candidate.identifier,
                )
                if not eligible:
                    record = dict(
                        **metadata,
                        seed="ensemble",
                        eligible=False,
                        selection_score=np.nan,
                    )
                    inner_scores.append(record)
                    fold_scores.append(record)
                    continue
                seed_predictions: list[Array] = []
                bundles: list[FittedSeedModel] = []
                # Refit the same candidate with each seed to measure training variation.
                for seed in config.seeds:
                    progress(
                        f"{fold.fold}/{split.identifier}: {candidate.identifier}, seed {seed}"
                    )
                    try:
                        bundle = hooks.fit_frozen(
                            features, prices, columns, split.cutoff, seed, config
                        )
                        estimated = hooks.predict_log_returns(
                            bundle, features, origins, config
                        )
                    except Exception as exc:
                        raise RuntimeError(
                            f"Cross-validation failed: fold={fold.fold}, "
                            f"split={split.identifier}, candidate={candidate.identifier}, "
                            f"seed={seed}, training cutoff={split.cutoff}."
                        ) from exc
                    seed_predictions.append(estimated)
                    bundles.append(bundle)
                    metrics = calculate_forecast_metrics(
                        estimated, labels, mask, prices[origins], config
                    )
                    inner_metrics.append(metrics.assign(**metadata, seed=str(seed)))
                    inner_scores.append(
                        dict(
                            **metadata,
                            seed=str(seed),
                            eligible=True,
                            best_epochs=bundle.best_epochs,
                            selection_score=calculate_checkpoint_selection_score(
                                metrics, config
                            ),
                        )
                    )
                # Average log-return predictions before scoring the ensemble.
                ensemble = np.mean(seed_predictions, axis=0)
                metrics = calculate_forecast_metrics(
                    ensemble, labels, mask, prices[origins], config
                )
                inner_metrics.append(metrics.assign(**metadata, seed="ensemble"))
                record = dict(
                    **metadata,
                    seed="ensemble",
                    eligible=True,
                    selection_score=calculate_checkpoint_selection_score(
                        metrics, config
                    ),
                )
                inner_scores.append(record)
                fold_scores.append(record)
                # Importance explains the fitted model; it does not decide selection.
                if candidate.uses_external_features:
                    group_table = hooks.measure_importance(
                        bundles,
                        features,
                        prices,
                        origins,
                        split.stop,
                        candidate,
                        config,
                    )
                    importance.append(group_table.assign(**metadata))
                del bundles
        # Choose from inner scores before looking at the later outer evaluation.
        selected, _ = select_best_external_feature_candidate(
            pd.DataFrame(fold_scores), candidates, config
        )
        outer_split = ChronologicalSplit("outer", int(fold.cutoff), int(fold.stop))
        split_records.append(dict(fold=fold.fold, stage="outer", **asdict(outer_split)))
        origins = select_evaluation_forecast_origins(prices, outer_split, config)
        labels, mask = build_cumulative_log_return_targets(
            prices, origins, outer_split.stop, config.leads
        )
        # Compare the chosen model and both references on identical outer origins.
        for identifier in ("gold_only", selected, "persistence"):
            if identifier == "persistence":
                # Zero log returns mean "price unchanged": the no-skill reference.
                ensemble = np.zeros(labels.shape)
            else:
                candidate = next(c for c in candidates if c.identifier == identifier)
                columns, decisions = screen_candidate_training_columns(
                    features, candidate, outer_split.cutoff, config
                )
                if identifier != "gold_only" and not (set(columns) - set(GOLD_COLUMNS)):
                    raise ValueError(
                        "Selected outer candidate lost all external columns."
                    )
                screening.append(
                    decisions.assign(
                        fold=fold.fold, split="outer", candidate=identifier
                    )
                )
                returns = []
                for seed in config.seeds:
                    progress(f"{fold.fold}/outer: {identifier}, seed {seed}")
                    try:
                        bundle = hooks.fit_frozen(
                            features, prices, columns, outer_split.cutoff, seed, config
                        )
                        estimated = hooks.predict_log_returns(
                            bundle, features, origins, config
                        )
                    except Exception as exc:
                        raise RuntimeError(
                            f"Cross-validation failed: fold={fold.fold}, "
                            f"split=outer, candidate={identifier}, "
                            f"seed={seed}, training cutoff={outer_split.cutoff}."
                        ) from exc
                    returns.append(estimated)
                    per_seed = calculate_forecast_metrics(
                        estimated, labels, mask, prices[origins], config
                    )
                    outer_metrics.append(
                        per_seed.assign(
                            fold=fold.fold,
                            candidate=identifier,
                            role="reference"
                            if identifier == "gold_only"
                            else "selected",
                            seed=str(seed),
                        )
                    )
                    del bundle
                ensemble = np.mean(returns, axis=0)
            metrics = calculate_forecast_metrics(
                ensemble, labels, mask, prices[origins], config
            )
            role = "selected" if identifier == selected else "reference"
            outer_metrics.append(
                metrics.assign(
                    fold=fold.fold, candidate=identifier, role=role, seed="ensemble"
                )
            )
            predictions.append(
                build_prediction_rows(
                    panel,
                    origins,
                    ensemble,
                    outer_split.stop,
                    fold.fold,
                    identifier,
                    config,
                ).assign(role=role)
            )
    # The final candidate uses inner evidence across folds, not outer scores.
    score_table = pd.DataFrame(inner_scores)
    selected, ranking = select_best_external_feature_candidate(
        score_table, candidates, config
    )
    return EvaluationResult(
        pd.concat(inner_metrics, ignore_index=True),
        score_table,
        pd.concat(screening, ignore_index=True),
        pd.concat(outer_metrics, ignore_index=True),
        pd.concat(predictions, ignore_index=True),
        pd.concat(importance, ignore_index=True) if importance else pd.DataFrame(),
        pd.DataFrame(split_records),
        ranking,
        selected,
    )


def summarize_candidate_comparisons(
    result: EvaluationResult,
    config: ExperimentConfig,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return descriptive seed/block variability and paired outer benchmark differences.

    These summaries do not change selection or claim statistical significance.
    Comparisons are paired by fold and lead so unrelated periods are never mixed.
    """
    seed_rows = result.inner_scores.loc[result.inner_scores.seed.ne("ensemble")]
    variability = (
        seed_rows.groupby(["fold", "split", "candidate"])
        .agg(
            mean_seed_relative_mae=("selection_score", "mean"),
            std_seed_relative_mae=("selection_score", "std"),
            min_seed_relative_mae=("selection_score", "min"),
            max_seed_relative_mae=("selection_score", "max"),
        )
        .reset_index()
    )
    outer = result.outer_metrics.loc[result.outer_metrics.seed.eq("ensemble")]
    selected = outer.loc[outer.role.eq("selected")].copy()
    for reference in ("gold_only", "persistence"):
        baseline = outer.loc[
            outer.candidate.eq(reference),
            ["fold", "lead", "relative_mae", "price_mae", "directional_accuracy"],
        ]
        baseline = baseline.rename(
            columns={
                name: f"{reference}_{name}"
                for name in ("relative_mae", "price_mae", "directional_accuracy")
            }
        )
        selected = selected.merge(baseline, on=["fold", "lead"], validate="one_to_one")
        # Positive error improvement means the selected model has a smaller error.
        selected[f"relative_mae_improvement_vs_{reference}"] = (
            selected[f"{reference}_relative_mae"] - selected["relative_mae"]
        )
        selected[f"price_mae_improvement_vs_{reference}"] = (
            selected[f"{reference}_price_mae"] - selected["price_mae"]
        )
    selected["checkpoint"] = selected.lead.isin(config.checkpoints)
    return variability, selected
