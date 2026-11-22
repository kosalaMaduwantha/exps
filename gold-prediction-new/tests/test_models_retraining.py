"""No-CV retrain guarantee: frozen selection is reused, selection never reruns."""

import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from model_lib.models.config import FrozenTrainingConfig
from model_lib.models.recipes import ModelRecipe, get_recipe
from model_lib.models.retraining import (
    FrozenSelectionError,
    load_frozen_selection,
    retrain_from_frozen,
)


def fake_recipe(fit_calls: list) -> ModelRecipe:
    """A registered-shape recipe whose fit is a cheap stand-in."""

    def fake_fit(features, prices, columns, cutoff, seed, config):
        fit_calls.append((cutoff, seed, tuple(columns)))
        return SimpleNamespace(
            columns=columns,
            best_epochs=1,
            seed=seed,
            cutoff=cutoff,
            # save_ensemble serializes each member's native model object.
            model=SimpleNamespace(save=lambda path: None),
        )

    return ModelRecipe(
        model_id="fake",
        recipe_name="fake_recipe",
        evaluate=lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("selection must never rerun")
        ),
        fit_frozen=fake_fit,
        predict_log_returns=lambda *args: np.zeros((len(args[2]), 21)),
        forecast_future=lambda *args: pd.DataFrame(),
        measure_importance=lambda *args, **kwargs: pd.DataFrame(),
        validate_bundle=lambda bundles, frozen: None,
    )


def freeze_initial(frozen_root: Path, config: FrozenTrainingConfig) -> None:
    """Write a minimal active frozen bundle for the fake recipe."""
    version = frozen_root / "fake" / "v0"
    version.mkdir(parents=True)
    manifest = config.to_manifest()
    manifest["members"] = []
    (version / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    (frozen_root / "fake" / "active").write_text("v0\n", encoding="utf-8")


def frozen_config() -> FrozenTrainingConfig:
    from model_lib.models.config import ExperimentConfig

    return FrozenTrainingConfig(
        model_id="fake",
        recipe="fake_recipe",
        selected_candidate="rates_dollar",
        feature_columns=("a", "b"),
        seeds=(7,),
        training_config=ExperimentConfig(seeds=(7,)),
        schema_digest="schema",
        data_digest="data-at-freeze",
        frozen_at="2026-01-01T00:00:00+00:00",
        training_cutoff="2026-01-01",
    )


class RetrainGuaranteeTests(unittest.TestCase):
    """Retrain reuses the frozen selection and never invokes cross-validation."""

    def test_retrain_refits_full_history_and_bumps_pointer(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            frozen_root = root / "frozen"
            freeze_initial(frozen_root, frozen_config())
            index = pd.bdate_range("2020-01-01", periods=500)
            panel = pd.DataFrame({"y": np.linspace(100, 200, len(index))}, index=index)
            features = pd.DataFrame({"a": np.arange(500.0), "b": np.arange(500.0)})
            fit_calls: list = []
            new_version = retrain_from_frozen(
                "fake",
                panel,
                features,
                recipe=fake_recipe(fit_calls),
                frozen_root=frozen_root,
                progress=lambda message: None,
            )
            # One refit per frozen seed, through the latest observed row.
            self.assertEqual(fit_calls, [(499, 7, ("a", "b"))])
            self.assertTrue((new_version / "manifest.json").is_file())
            _, selection = load_frozen_selection("fake", frozen_root)
            # The selection identity is unchanged; only the data identity is new.
            self.assertEqual(selection.selected_candidate, "rates_dollar")
            self.assertEqual(selection.feature_columns, ("a", "b"))
            self.assertEqual(selection.schema_digest, "schema")
            self.assertNotEqual(selection.data_digest, "data-at-freeze")

    def test_retrain_preserves_previous_version_in_place(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            frozen_root = root / "frozen"
            freeze_initial(frozen_root, frozen_config())
            index = pd.bdate_range("2020-01-01", periods=500)
            panel = pd.DataFrame({"y": np.linspace(100, 200, len(index))}, index=index)
            features = pd.DataFrame({"a": np.arange(500.0), "b": np.arange(500.0)})
            retrain_from_frozen(
                "fake",
                panel,
                features,
                recipe=fake_recipe([]),
                frozen_root=frozen_root,
                progress=lambda message: None,
            )
            # Retrain versions are not archived: the replaced version stays.
            self.assertTrue((frozen_root / "fake" / "v0" / "manifest.json").is_file())
            self.assertFalse((frozen_root / "fake" / "archive").exists())

    def test_retrain_refuses_missing_active_selection(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            frozen_root = Path(directory) / "frozen"
            with self.assertRaisesRegex(FrozenSelectionError, "No frozen selection"):
                retrain_from_frozen(
                    "fake",
                    pd.DataFrame({"y": [1.0]}),
                    pd.DataFrame({"a": [1.0]}),
                    recipe=fake_recipe([]),
                    frozen_root=frozen_root,
                )

    def test_retrain_refuses_recipe_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            frozen_root = Path(directory) / "frozen"
            mismatched = replace(frozen_config(), recipe="other_recipe")
            freeze_initial(frozen_root, mismatched)
            with self.assertRaisesRegex(FrozenSelectionError, "does not match"):
                retrain_from_frozen(
                    "fake",
                    pd.DataFrame({"y": [1.0]}),
                    pd.DataFrame({"a": [1.0]}),
                    recipe=fake_recipe([]),
                    frozen_root=frozen_root,
                )

    def test_real_registry_resolves_lstm_recipe(self) -> None:
        recipe = get_recipe("lstm")
        self.assertEqual(recipe.recipe_name, "lstm_21_day_external")
        # The recipe binding must be the moved implementation, not a copy.
        from model_lib.models.lstm import training

        self.assertIs(recipe.fit_frozen, training.refit_lstm_on_available_training_data)

    def test_selection_driver_not_reachable_from_retraining(self) -> None:
        # Structural guard: the retraining module never imports the selection
        # driver, so a future edit cannot accidentally reintroduce re-selection.
        import model_lib.models.retraining as retraining

        source_names = set(retraining.__dict__)
        self.assertNotIn("evaluate_candidates", source_names)
        self.assertNotIn("selection", source_names)
        with self.assertRaisesRegex(AssertionError, "selection must never rerun"):
            # Even the injected recipe's evaluate would explode if called.
            fake_recipe([]).evaluate()


if __name__ == "__main__":
    unittest.main()
