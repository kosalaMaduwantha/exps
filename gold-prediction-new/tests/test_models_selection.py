"""Checks for the generic candidate-selection driver and its scoring policy."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd

from model_lib.models import data
from model_lib.models.config import ExperimentConfig
from model_lib.models.selection import (
    RecipeHooks,
    calculate_checkpoint_selection_score,
    calculate_forecast_metrics,
    evaluate_candidates,
    select_best_external_feature_candidate,
    summarize_candidate_comparisons,
)


def fake_fit(calls: list, features, prices, columns, cutoff, seed, config):
    """Record the fit call and return a stand-in bundle for the driver."""
    calls.append((cutoff, seed, tuple(columns)))
    return SimpleNamespace(columns=columns, best_epochs=1, cutoff=cutoff, seed=seed)


def fake_predict(calls: list, bundle, features, origins, config):
    """Record the prediction call and return a constant log-return matrix."""
    calls.append((bundle.cutoff, bundle.seed, tuple(origins)))
    return np.full((len(origins), 21), 0.001)


def fake_hooks(fit_calls: list, predict_calls: list) -> RecipeHooks:
    """Return hooks whose fit/predict are cheap stand-ins for the LSTM recipe."""
    return RecipeHooks(
        fit_frozen=lambda *args: fake_fit(fit_calls, *args),
        predict_log_returns=lambda *args: fake_predict(predict_calls, *args),
        measure_importance=lambda *args, **kwargs: pd.DataFrame(),
    )


class ScoringPolicyTests(unittest.TestCase):
    """Check ranking, benchmark handling and shared-origin evaluation."""

    def setUp(self) -> None:
        self.config = ExperimentConfig()
        self.prices = np.linspace(100, 200, 500)

    def test_ranking_requires_external_complete_ensembles_and_respects_ties(
        self,
    ) -> None:
        candidates = data.define_feature_candidate_sets()
        records = []
        for split in ("inner_1", "inner_2", "inner_3"):
            for candidate, value in zip(candidates, (0.1, 0.9505, 0.95, 0.98, 1.0)):
                records.append(
                    dict(
                        fold="cv_1",
                        split=split,
                        candidate=candidate.identifier,
                        seed="ensemble",
                        eligible=True,
                        selection_score=value,
                        outer_score=-999
                        if candidate.identifier == "broad_external"
                        else 999,
                    )
                )
        selected, _ = select_best_external_feature_candidate(
            pd.DataFrame(records), candidates, self.config
        )
        self.assertEqual(selected, "rates_dollar")  # Smaller candidate within 0.001.
        table = pd.DataFrame(records)
        table.loc[table.candidate.eq("rates_dollar"), "eligible"] = False
        table = table.loc[
            ~(table.candidate.eq("market_risk") & table.split.eq("inner_3"))
        ]
        selected, _ = select_best_external_feature_candidate(
            table, candidates, self.config
        )
        self.assertEqual(selected, "macro_drivers")

    def test_persistence_and_missing_checkpoint_rejected(self) -> None:
        labels, mask = data.build_cumulative_log_return_targets(
            self.prices, np.array([100, 150]), 200, self.config.leads
        )
        metrics = calculate_forecast_metrics(
            np.zeros_like(labels), labels, mask, self.prices[[100, 150]], self.config
        )
        self.assertEqual(calculate_checkpoint_selection_score(metrics, self.config), 1)
        with self.assertRaisesRegex(ValueError, "checkpoint"):
            calculate_checkpoint_selection_score(metrics.iloc[1:], self.config)

    def test_comparison_shares_origins_seeds_and_reports_paired_references(
        self,
    ) -> None:
        candidates = data.define_feature_candidate_sets()
        index = pd.bdate_range("2020-01-01", periods=1400)
        panel = pd.DataFrame({"y": np.linspace(100, 200, len(index))}, index=index)
        features = pd.DataFrame(
            {
                column: np.arange(len(index), dtype=float)
                for candidate in candidates
                for column in candidate.columns
            },
            index=index,
        )
        folds = pd.DataFrame([dict(fold="cv_1", cutoff=1000, stop=1360)])
        fit_calls: list = []
        predict_calls: list = []
        result = evaluate_candidates(
            panel,
            features,
            folds,
            self.config,
            fake_hooks(fit_calls, predict_calls),
            progress=lambda message: None,
        )
        self.assertEqual(result.selected_candidate, "rates_dollar")
        # Every candidate/seed refit for a split uses that split's cutoff, and
        # all predictions inside one split share identical origins.
        for cutoff, expected_fits in ((640, 15), (760, 15), (880, 15), (1000, 6)):
            fits = [entry for entry in fit_calls if entry[0] == cutoff]
            self.assertEqual(len(fits), expected_fits)
            self.assertEqual({seed for _, seed, _ in fits}, {42, 43, 44})
            origin_sets = {
                origins
                for fit_cutoff, _, origins in predict_calls
                if fit_cutoff == cutoff
            }
            self.assertEqual(len(origin_sets), 1, f"origins shared for {cutoff}")
        variability, paired = summarize_candidate_comparisons(result, self.config)
        self.assertEqual(len(variability), 15)
        self.assertEqual(len(paired), 21)
        self.assertTrue((paired.relative_mae_improvement_vs_gold_only == 0).all())
        self.assertEqual(paired.checkpoint.sum(), 4)

        # Exercise final publication with cheap fake fits, including diagnostics.
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            inventory = pd.DataFrame({"series": ["dxy"], "frequency": ["monthly"]})
            from model_lib.models import publishing
            from model_lib.models.recipes import ModelRecipe

            latest = int(
                np.flatnonzero(np.isfinite(panel["y"].to_numpy(dtype=float)))[-1]
            )
            origin_date = panel.index[latest]
            fake_bundle = SimpleNamespace(
                columns=(), best_epochs=1, seed=42, cutoff=latest
            )

            def fake_forecast_future(bundles, panel, features, config):
                return pd.DataFrame(
                    dict(
                        origin=[origin_date] * 21,
                        lead=list(range(1, 22)),
                        target_date=[
                            origin_date + pd.offsets.BDay(lead) for lead in range(1, 22)
                        ],
                        origin_price=[panel["y"].iloc[latest]] * 21,
                        forecast=[101.0] * 21,
                        checkpoint=[lead in (1, 5, 10, 21) for lead in range(1, 22)],
                    )
                )

            recipe = ModelRecipe(
                model_id="lstm",
                recipe_name="lstm_21_day_external",
                evaluate=lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError),
                fit_frozen=lambda *args: fake_fit(fit_calls, *args),
                predict_log_returns=lambda *args: np.full((1, 21), 0.001),
                forecast_future=fake_forecast_future,
                measure_importance=lambda *args, **kwargs: pd.DataFrame(),
                validate_bundle=lambda *args: None,
            )
            with (
                patch.object(
                    publishing,
                    "save_ensemble",
                    side_effect=lambda *args, **kwargs: output.mkdir(exist_ok=True),
                ),
                patch.object(
                    publishing,
                    "load_ensemble",
                    return_value=([fake_bundle], self.config, {}),
                ),
                patch.object(publishing, "prepared_data_digest", return_value="digest"),
            ):
                forecast = publishing.publish_frozen_selection(
                    result, panel, features, output, self.config, {}, inventory, recipe
                )
            self.assertEqual(len(forecast), 21)
            self.assertTrue((output / "inner_seed_variability.csv").exists())
            self.assertTrue((output / "outer_paired_comparisons.csv").exists())
            self.assertIn("rates_dollar", (output / "selection_report.md").read_text())


if __name__ == "__main__":
    unittest.main()
