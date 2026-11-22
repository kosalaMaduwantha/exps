"""Checks for frozen-bundle persistence: manifest, parity, migration and archive."""

import json
import tempfile
import unittest
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pandas as pd

from model_lib.models import data
from model_lib.models.config import ExperimentConfig
from model_lib.models.frozen import (
    compute_schema_digest,
    load_ensemble,
    migrate_published_selection,
    resolve_active,
    save_ensemble,
    switch_active,
)
from model_lib.models.lstm.inference import FittedSeedModel, predict_seed_log_returns
from model_lib.models.lstm.training import create_lstm_model


def tiny_ensemble(
    directory: Path, config: ExperimentConfig
) -> tuple[list[FittedSeedModel], pd.DataFrame, tuple[str, ...]]:
    """Create and save a two-seed ensemble with real (tiny) networks and states."""
    candidate = data.define_feature_candidate_sets()[1]
    columns = candidate.columns
    features = pd.DataFrame({c: np.arange(100, dtype=float) for c in columns})
    preprocessing = data.fit_feature_preprocessor(features, columns, 80)
    bundles = []
    for seed in (42, 43):
        model = create_lstm_model(len(columns), config)
        bundles.append(
            FittedSeedModel(
                model,
                preprocessing,
                columns,
                np.zeros(21),
                np.ones(21),
                1,
                seed,
                80,
            )
        )
    save_ensemble(
        bundles,
        directory,
        config,
        model_id="lstm",
        recipe="lstm_21_day_external",
        selected_candidate="rates_dollar",
        schema_digest=compute_schema_digest("lstm_21_day_external", columns, config),
        data_digest="digest",
        training_cutoff="2026-01-01",
    )
    return bundles, features, columns


class FrozenPersistenceTests(unittest.TestCase):
    """Save/load parity, smoke guard, migration and archival behavior."""

    def setUp(self) -> None:
        self.config = ExperimentConfig()

    def test_smoke_publication_blocked(self) -> None:
        with self.assertRaisesRegex(ValueError, "Smoke"), tempfile.TemporaryDirectory():
            save_ensemble(
                [],
                Path("unused"),
                replace(self.config, smoke=True),
                model_id="lstm",
                recipe="lstm_21_day_external",
                selected_candidate="rates_dollar",
                schema_digest="x",
                data_digest="y",
                training_cutoff="2026-01-01",
            )

    def test_keras_mask_and_saved_ensemble_parity(self) -> None:
        # Tiny real networks exercise Keras weighting and the actual manifest loader.
        candidate = data.define_feature_candidate_sets()[1]
        columns = candidate.columns
        features = pd.DataFrame({c: np.arange(100, dtype=float) for c in columns})
        preprocessing = data.fit_feature_preprocessor(features, columns, 80)
        bundles = []
        for seed in (42, 43):
            model = create_lstm_model(len(columns), self.config)
            inputs = np.ones((2, 20, len(columns)), dtype="float32")
            # With zero weights even deliberately wrong placeholders contribute no loss.
            loss = model.test_on_batch(
                inputs,
                np.full((2, 21), 1e5, dtype="float32"),
                sample_weight=np.zeros((2, 21), dtype="float32"),
            )
            self.assertEqual(float(loss), 0)
            bundles.append(
                FittedSeedModel(
                    model,
                    preprocessing,
                    columns,
                    np.zeros(21),
                    np.ones(21),
                    1,
                    seed,
                    80,
                )
            )
        origins = np.array([90])
        expected = np.mean(
            [
                predict_seed_log_returns(b, features, origins, self.config)
                for b in bundles
            ],
            axis=0,
        )
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            save_ensemble(
                bundles,
                output,
                replace(self.config, seeds=(42, 43)),
                model_id="lstm",
                recipe="lstm_21_day_external",
                selected_candidate="rates_dollar",
                schema_digest="x",
                data_digest="y",
                training_cutoff="2026-01-01",
            )
            from model_lib.models.frozen import forecast_from_saved_ensemble

            actual = forecast_from_saved_ensemble(output, features, origins)
        np.testing.assert_allclose(expected, actual, rtol=1e-5, atol=1e-6)

    def test_migration_registers_legacy_bundle_without_retraining(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "legacy_bundle"
            source.mkdir()
            bundles, features, columns = tiny_ensemble(source, self.config)
            # Rewrite the new-style artifacts as the legacy manifest/experiment pair.
            (source / "manifest.json").unlink()
            members = [
                dict(
                    seed=b.seed,
                    network=f"network_seed_{b.seed}.keras",
                    preprocessing=f"preprocessing_seed_{b.seed}.joblib",
                )
                for b in bundles
            ]
            legacy = dict(
                schema_version=1,
                aggregation="mean_log_return",
                config=asdict(replace(self.config, seeds=(42, 43))),
                members=members,
            )
            (source / "ensemble.json").write_text(json.dumps(legacy), encoding="utf-8")
            (source / "experiment.json").write_text(
                json.dumps(
                    dict(
                        recipe="lstm_21_day_external",
                        selected_candidate="rates_dollar",
                        columns=list(columns),
                    )
                ),
                encoding="utf-8",
            )
            frozen_root = root / "frozen"
            with patch_prepared_digest():
                version = migrate_published_selection(source, "lstm", frozen_root)
            self.assertTrue((version / "manifest.json").is_file())
            # Original model files were copied, not refitted.
            self.assertEqual(
                {p.name for p in version.glob("network_seed_*.keras")},
                {"network_seed_42.keras", "network_seed_43.keras"},
            )
            loaded, loaded_config, manifest = load_ensemble(version)
            self.assertEqual(manifest["selected_candidate"], "rates_dollar")
            self.assertEqual(loaded_config, replace(self.config, seeds=(42, 43)))
            self.assertEqual(
                manifest["schema_digest"],
                compute_schema_digest("lstm_21_day_external", columns, self.config),
            )
            self.assertEqual(resolve_active(frozen_root / "lstm"), version.resolve())
            # Reload parity: the migrated bundle reproduces the in-memory forecast.
            origins = np.array([90])
            expected = np.mean(
                [
                    predict_seed_log_returns(b, features, origins, self.config)
                    for b in bundles
                ],
                axis=0,
            )
            from model_lib.models.frozen import forecast_from_saved_ensemble

            actual = forecast_from_saved_ensemble(version, features, origins)
            np.testing.assert_allclose(expected, actual, rtol=1e-5, atol=1e-6)

    def test_switch_active_archives_previous_and_appends_index(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model_dir = root / "frozen" / "lstm"
            first = model_dir / "v1"
            first.mkdir(parents=True)
            (first / "manifest.json").write_text(
                json.dumps(
                    dict(
                        selected_candidate="rates_dollar",
                        data_digest="d1",
                        schema_digest="s",
                    )
                ),
                encoding="utf-8",
            )
            switch_active(model_dir, "v1")
            self.assertEqual(resolve_active(model_dir), first.resolve())
            second = model_dir / "v2"
            second.mkdir()
            switch_active(model_dir, "v2")
            # v1 moved intact under archive/ and the pointer follows v2.
            self.assertTrue((model_dir / "archive" / "v1" / "manifest.json").is_file())
            self.assertFalse(first.exists())
            self.assertEqual(resolve_active(model_dir), second.resolve())
            events = json.loads(
                (model_dir / "archive" / "archive_index.json").read_text()
            )
            self.assertEqual(
                events,
                [
                    dict(
                        archived_at=events[0]["archived_at"],
                        archived_version="v1",
                        superseded_by="v2",
                        selected_candidate="rates_dollar",
                        data_digest="d1",
                    )
                ],
            )


def patch_prepared_digest():
    """Avoid reading the real prepared data during migration tests."""
    from unittest.mock import patch

    from model_lib.models import frozen

    return patch.object(frozen, "prepared_data_digest", return_value="digest")


if __name__ == "__main__":
    unittest.main()
