"""Fixture-based checks for the v2 frozen-model service and routes."""

import json
import tempfile
import unittest
from datetime import date, datetime
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from gold_api.app_latest import create_app
from gold_api.model_service import (
    FrozenModelService,
    FrozenModelUnavailable,
    InvalidOrigin,
    SchemaMismatch,
)
from gold_contracts.v2 import LeadForecastRequest, LeadPoint, LeadSnapshot
from model_lib.models.config import FrozenTrainingConfig
from model_lib.models.recipes import ModelRecipe
from model_lib.models import snapshots

INDEX = pd.bdate_range("2020-01-01", periods=600)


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
        training_cutoff="2020-02-01",
    )


def fake_recipe() -> ModelRecipe:
    """Recipe whose prediction is a constant standardized log return."""

    def predict(bundles, features, origins, config):
        return np.full((len(origins), len(config.leads)), 0.01)

    return ModelRecipe(
        model_id="fake",
        recipe_name="fake_recipe",
        evaluate=lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError),
        fit_frozen=lambda *args: None,
        predict_log_returns=predict,
        forecast_future=lambda *args: pd.DataFrame(),
        measure_importance=lambda *args, **kwargs: pd.DataFrame(),
        validate_bundle=lambda bundles, frozen: None,
    )


class ServiceEnvironment:
    """Builds a temporary frozen store, prepared data and an injectable service."""

    def __init__(self, data_digest: str = "data-at-freeze") -> None:
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.frozen_root = root / "frozen"
        version = self.frozen_root / "fake" / "v1"
        version.mkdir(parents=True)
        manifest = frozen_config().to_manifest()
        # The schema digest must be the real computed value so the hard gate
        # passes; the data digest stays at the freeze-time identity while the
        # injected loader reports the current one for staleness tests.
        from model_lib.models.frozen import compute_schema_digest

        manifest["schema_digest"] = compute_schema_digest(
            manifest["recipe"],
            tuple(manifest["feature_columns"]),
            frozen_config().training_config,
        )
        manifest["data_digest"] = "data-at-freeze"
        manifest["members"] = []
        (version / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        (self.frozen_root / "fake" / "active").write_text("v1\n", encoding="utf-8")
        index = INDEX
        panel = pd.DataFrame({"y": np.linspace(100, 200, len(index))}, index=index)
        panel["target_observed"] = panel["y"].notna().astype(int)
        features = pd.DataFrame({"a": np.arange(len(index), dtype=float), "b": 1.0})
        self.service = FrozenModelService(
            project_root=root,
            prepared_loader=lambda: (panel, features, pd.DataFrame()),
            bundle_loader=lambda directory: (
                [],
                frozen_config().training_config,
                manifest,
            ),
            predictor=lambda bundles, context, origins, config: np.full((1, 21), 0.01),
            serving_root=root / "serving_v2",
            digest_loader=lambda project_root: data_digest,
            recipe_loader=lambda model_id: fake_recipe(),
            known_models=lambda: ("fake",),
            frozen_root=self.frozen_root,
            features_builder=lambda panel, prepared: features,
        )
        self.panel = panel
        self.serving_root = root / "serving_v2"

    def __enter__(self) -> "ServiceEnvironment":
        return self

    def __exit__(self, *args) -> None:
        self.tmp.cleanup()


class FrozenModelServiceTests(unittest.TestCase):
    """Metadata, staleness, eligibility and inference-only prediction."""

    def test_metadata_reports_frozen_identity_and_staleness(self) -> None:
        with ServiceEnvironment() as env:
            metadata = env.service.metadata("fake")
            self.assertEqual(metadata.version, "v1")
            self.assertEqual(metadata.selected_candidate, "rates_dollar")
            self.assertFalse(metadata.data_updated_since_freeze)
            with ServiceEnvironment(data_digest="changed") as env2:
                self.assertTrue(env2.service.metadata("fake").data_updated_since_freeze)

    def test_predict_returns_lead_path_from_observed_origin(self) -> None:
        with ServiceEnvironment() as env:
            response = env.service.predict("fake", LeadForecastRequest())
            self.assertEqual(response.origin_date, INDEX[-1].date())
            self.assertEqual(len(response.points), 21)
            first = response.points[0]
            self.assertTrue(first.checkpoint)
            self.assertAlmostEqual(
                first.prediction,
                float(env.panel["y"].iloc[-1]) * float(np.exp(0.01)),
            )
            # Checkpoint leads are exactly 1, 5, 10, 21.
            self.assertEqual(
                sorted(point.lead for point in response.points if point.checkpoint),
                [1, 5, 10, 21],
            )

    def test_predict_rejects_ineligible_origin(self) -> None:
        with ServiceEnvironment() as env:
            with self.assertRaises(InvalidOrigin):
                env.service.predict(
                    "fake", LeadForecastRequest(origin_date=date(2019, 1, 1))
                )

    def test_predict_hard_fails_on_schema_mismatch(self) -> None:
        with ServiceEnvironment() as env:
            version = env.frozen_root / "fake" / "v1"
            manifest = json.loads((version / "manifest.json").read_text())
            # A tampered schema digest can never match the recomputed contract.
            manifest["schema_digest"] = "tampered"
            (version / "manifest.json").write_text(json.dumps(manifest))
            env.service._manifests.clear()
            with self.assertRaises(SchemaMismatch):
                env.service.predict("fake", LeadForecastRequest())

    def test_unknown_model_is_invalid_request(self) -> None:
        with ServiceEnvironment() as env:
            with self.assertRaises(InvalidOrigin):
                env.service.metadata("nonexistent")

    def test_missing_active_bundle_is_unavailable(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            service = FrozenModelService(
                project_root=root,
                prepared_loader=lambda: (
                    pd.DataFrame({"y": [1.0]}),
                    pd.DataFrame({"a": [1.0]}),
                    pd.DataFrame(),
                ),
                known_models=lambda: ("fake",),
                frozen_root=root / "frozen",
                digest_loader=lambda project_root: "digest",
            )
            with self.assertRaises(FrozenModelUnavailable):
                service.metadata("fake")

    def test_snapshots_publish_list_read(self) -> None:
        with ServiceEnvironment() as env:
            provenance = SimpleNamespace(
                model_id="fake",
                version="v1",
                recipe="fake_recipe",
                selected_candidate="rates_dollar",
                schema_digest="schema",
                data_digest="d",
                training_cutoff=date(2020, 2, 1),
                frozen_at=datetime(2026, 1, 1),
                assumptions="test",
                created_at=datetime(2026, 1, 1),
            )
            from gold_contracts.v2 import FrozenProvenance

            snapshot = LeadSnapshot(
                snapshot_id="snap-1",
                provenance=FrozenProvenance(**vars(provenance)),
                origin_date=INDEX[-1].date(),
                origin_price=200.0,
                points=[
                    LeadPoint(
                        target_date=INDEX[-1].date(),
                        lead=1,
                        prediction=1.0,
                        checkpoint=True,
                    )
                ],
            )
            snapshots.publish_snapshot(snapshot, env.serving_root)
            items = env.service.snapshot_list("fake")
            self.assertEqual([item.snapshot_id for item in items], ["snap-1"])
            read = env.service.snapshot("fake", "snap-1")
            self.assertEqual(read.points[0].lead, 1)


class V2RouteTests(unittest.TestCase):
    """Route wiring, error mapping and payload validation with fixtures."""

    def _client(self) -> tuple[TestClient, ServiceEnvironment]:
        env = ServiceEnvironment()
        app = create_app(env.service)
        return TestClient(app), env

    def test_health_ready_models(self) -> None:
        client, env = self._client()
        self.addCleanup(env.tmp.cleanup)
        self.assertEqual(client.get("/health").json()["stack"], "v2")
        ready = client.get("/ready")
        self.assertEqual(ready.status_code, 200)
        models = client.get("/models").json()
        self.assertEqual(models["items"][0]["model_id"], "fake")

    def test_forecast_route_and_validation_errors(self) -> None:
        client, env = self._client()
        self.addCleanup(env.tmp.cleanup)
        response = client.post("/models/fake/forecast", json={})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(len(response.json()["points"]), 21)
        bad = client.post("/models/fake/forecast", json={"origin_date": "2019-01-01"})
        self.assertEqual(bad.status_code, 422)
        self.assertEqual(bad.json()["code"], "invalid_request")
        unknown = client.post("/models/nope/forecast", json={})
        self.assertEqual(unknown.status_code, 422)

    def test_history_filters_dates_and_preserves_gaps(self) -> None:
        client, env = self._client()
        self.addCleanup(env.tmp.cleanup)
        env.panel.loc[INDEX[1], "target_observed"] = 0
        response = client.get("/history", params={
            "start_date": str(INDEX[0].date()), "end_date": str(INDEX[2].date())
        })
        self.assertEqual(response.status_code, 200, response.text)
        rows = response.json()["items"]
        self.assertEqual(len(rows), 3)
        self.assertTrue(rows[0]["observed"])
        self.assertIsNone(rows[1]["price"])
        self.assertFalse(rows[1]["observed"])
        self.assertEqual(client.get("/history", params={
            "start_date": "2019-01-01", "end_date": "2019-01-02"
        }).json()["items"], [])
        self.assertEqual(client.get("/history", params={
            "start_date": "2020-02-01", "end_date": "2020-01-01"
        }).status_code, 422)

    def test_snapshot_routes(self) -> None:
        client, env = self._client()
        self.addCleanup(env.tmp.cleanup)
        self.assertEqual(client.get("/models/fake/snapshots").json()["items"], [])
        missing = client.get("/models/fake/snapshots/absent")
        self.assertEqual(missing.status_code, 404)


if __name__ == "__main__":
    unittest.main()
