"""Frozen-model inference service for the v2 stack, independent of HTTP.

Consumers: ``gold_api.model_routes`` and ``gold_api.main_v2``. All reads are
inference-only: the frozen manifest supplies the prediction contract, inputs
are built from the latest prepared panel (so new external-factor values reach
the model), and no refit is reachable. A ``schema_digest`` mismatch raises
``SchemaMismatch`` (HTTP 409); a stale ``data_digest`` is reported as
staleness, never a block.
"""

from __future__ import annotations

from datetime import date, datetime
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from gold_contracts.v2 import (
    FrozenModelList,
    FrozenModelMetadata,
    History,
    HistoryRow,
    LeadForecastRequest,
    LeadForecastResponse,
    LeadPoint,
    LeadSnapshot,
    LeadSnapshotSummary,
)
from model_lib.artifacts.registry import (
    ArtifactNotFound,
    load_data_identity_aliases,
    prepared_digest,
)
from model_lib.models.config import FrozenTrainingConfig
from model_lib.models.frozen import (
    compute_schema_digest,
    load_ensemble,
    model_root,
    resolve_active,
)
from model_lib.models.data import prepare_experiment_features
from model_lib.models.recipes import (
    ModelRecipe,
    get_recipe,
    registered_model_ids,
)
from model_lib.models.retraining import FrozenSelectionError
from model_lib.models import snapshots
from model_lib.preprocessing import ROOT, load_prepared

Array = NDArray[np.float64]


class FrozenModelUnavailable(RuntimeError):
    """Required frozen data is absent, corrupt, or incompatible."""


class SchemaMismatch(ValueError):
    """The prepared schema no longer matches the frozen prediction contract."""


class InvalidOrigin(ValueError):
    """The requested origin is not an eligible observed weekday."""


class FrozenModelService:
    """Lazy bundle cache with injectable loaders for no-training tests.

    Args:
        project_root: Root containing prepared data and the source manifest.
        prepared_loader: Aligned panel/features/folds loader; injectable in tests.
        bundle_loader: Optional native deserializer for tests.
        predictor: Optional native prediction function for tests.
        serving_root: Optional override for the v2 snapshot store root.
    """

    def __init__(
        self,
        project_root: Path = ROOT,
        *,
        prepared_loader: Callable[
            [], tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]
        ] = load_prepared,
        bundle_loader: Callable[[Path], tuple] | None = None,
        predictor: Callable[..., Array] | None = None,
        serving_root: Path | None = None,
        digest_loader: Callable[[Path], str] = prepared_digest,
        identity_aliases: dict[str, str] | None = None,
        recipe_loader: Callable[[str], ModelRecipe] = get_recipe,
        known_models: Callable[[], tuple[str, ...]] = registered_model_ids,
        frozen_root: Path | None = None,
        features_builder: Callable[
            [pd.DataFrame, pd.DataFrame], pd.DataFrame
        ] = prepare_experiment_features,
    ) -> None:
        self.project_root = project_root
        self._prepared_loader = prepared_loader
        self._bundle_loader = bundle_loader
        self._predictor = predictor
        self._serving_root = serving_root
        self._digest_loader = digest_loader
        self._identity_aliases = (
            load_data_identity_aliases()
            if identity_aliases is None
            else identity_aliases
        )
        self._recipe_loader = recipe_loader
        self._known_models = known_models
        self._frozen_root = frozen_root
        self._features_builder = features_builder
        self._manifests: dict[tuple[str, str], dict] = {}

    def prepared(self) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """Validate prepared-data freshness each call; stale data raises."""
        try:
            return self._prepared_loader()
        except (OSError, ValueError, KeyError, AssertionError) as exc:
            raise FrozenModelUnavailable(
                "Prepared data is unavailable or stale; rerun notebook 01."
            ) from exc

    def _data_identity_matches(self, data_digest: str) -> bool:
        """Accept current data or a legacy digest aliased to it."""
        current = self._digest_loader(self.project_root)
        return data_digest == current or self._identity_aliases.get(data_digest) == current

    def _active_version(self, model_id: str) -> Path:
        """Resolve the active frozen version; missing bundles are 503, not 404."""
        if model_id not in self._known_models():
            raise InvalidOrigin(f"Unknown frozen model {model_id!r}.")
        try:
            version = resolve_active(model_root(model_id, self._frozen_root))
        except (ValueError, FileNotFoundError, OSError) as exc:
            raise FrozenModelUnavailable(
                f"The frozen bundle for {model_id!r} is missing or invalid."
            ) from exc
        if version is None:
            raise FrozenModelUnavailable(
                f"No frozen selection is active for {model_id!r}; "
                "run the training pipeline."
            )
        return version

    def _manifest(self, model_id: str, version: Path) -> dict:
        """Read and cache the raw manifest; malformed manifests are 503."""
        import json

        key = (model_id, version.name)
        if key not in self._manifests:
            try:
                manifest = json.loads(
                    (version / "manifest.json").read_text(encoding="utf-8")
                )
                # Validate the manifest shape; the object is rebuilt on demand.
                FrozenTrainingConfig.from_manifest(manifest)
            except (OSError, ValueError, KeyError, TypeError) as exc:
                raise FrozenModelUnavailable(
                    f"The frozen manifest for {model_id!r} is invalid."
                ) from exc
            self._manifests[key] = manifest
        return self._manifests[key]

    def metadata(self, model_id: str) -> FrozenModelMetadata:
        """Return typed metadata for the active frozen bundle with staleness."""
        version = self._active_version(model_id)
        manifest = self._manifest(model_id, version)
        return FrozenModelMetadata(
            model_id=model_id,
            version=version.name,
            recipe=manifest["recipe"],
            selected_candidate=manifest["selected_candidate"],
            feature_columns=list(manifest["feature_columns"]),
            seeds=list(manifest["seeds"]),
            training_cutoff=pd.Timestamp(manifest["training_cutoff"]).date(),
            frozen_at=datetime.fromisoformat(manifest["frozen_at"]),
            schema_digest=manifest["schema_digest"],
            data_digest=manifest["data_digest"],
            data_updated_since_freeze=(
                not self._data_identity_matches(manifest["data_digest"])
            ),
        )

    def models(self) -> FrozenModelList:
        """List every registered model that has an active frozen bundle."""
        items = []
        for model_id in self._known_models():
            try:
                items.append(self.metadata(model_id))
            except FrozenModelUnavailable:
                continue
        return FrozenModelList(items=items)

    def history(self, start_date: date, end_date: date) -> History:
        """Return current observed history with gaps for unobserved prices."""
        if start_date > end_date:
            raise InvalidOrigin("Start date must not be after end date.")
        panel, _, _ = self.prepared()
        rows = []
        for stamp, row in panel.sort_index().iterrows():
            day = stamp.date()
            if start_date <= day <= end_date:
                observed = bool(row.target_observed) and pd.notna(row.y)
                rows.append(HistoryRow(
                    date=day, price=float(row.y) if observed else None,
                    observed=observed,
                ))
        return History(items=rows)

    def eligible(
        self, frozen: FrozenTrainingConfig, panel: pd.DataFrame, features: pd.DataFrame
    ) -> list[date]:
        """Observed origins with complete recurrent context; no target lookahead.

        Mirrors the v1 recurrent rule: the first ``lookback - 1`` rows are
        excluded and any origin whose context window crosses a six-row target
        gap is ineligible.
        """
        missing = set(frozen.feature_columns) - set(features.columns)
        if missing:
            raise SchemaMismatch(
                "Prepared features do not match the frozen feature schema."
            )
        lookback = frozen.training_config.lookback # 10
        valid = panel.y.notna().to_numpy().copy()
        valid[: lookback - 1] = False 
        long_gap = panel.y.isna().rolling(6, min_periods=6).sum().ge(6)
        for index in range(lookback - 1, len(panel)): # 9 -> len of the panel
            if long_gap.iloc[index - lookback + 1 : index + 1].any():
                valid[index] = False
        return [stamp.date() for stamp in panel.index[valid]]

    def _predict(
        self,
        model_id: str,
        version: Path,
        frozen: FrozenTrainingConfig,
        features: pd.DataFrame,
        origin: int,
    ) -> Array:
        """Run one frozen inference through ``origin``; never refits."""
        if self._bundle_loader is None:
            bundles, config, _ = load_ensemble(version)
        else:
            bundles, config, _ = self._bundle_loader(version)
        recipe = self._recipe_loader(model_id)
        recipe.validate_bundle(bundles, frozen)
        context = features.iloc[: origin + 1]
        try:
            if self._predictor is None:
                values = np.mean(
                    [
                        recipe.predict_log_returns(
                            bundle, context, np.array([origin]), config
                        )
                        for bundle in bundles
                    ],
                    axis=0,
                )
            else:
                values = self._predictor(bundles, context, np.array([origin]), config)
            if (
                len(values[0]) != len(frozen.training_config.leads)
                or not np.isfinite(values).all()
            ):
                raise ValueError("Invalid frozen model output.")
        except FrozenModelUnavailable:
            raise
        except Exception as exc:
            raise FrozenModelUnavailable("Frozen model inference failed.") from exc
        return values

    def predict(
        self, model_id: str, request: LeadForecastRequest
    ) -> LeadForecastResponse:
        """Return the lead-level path from one observed origin; inference only."""
        version = self._active_version(model_id)
        manifest = self._manifest(model_id, version)
        frozen = FrozenTrainingConfig.from_manifest(manifest)
        # Hard gate: schema/config drift must never predict silently.
        current_schema = compute_schema_digest(
            frozen.recipe, frozen.feature_columns, frozen.training_config
        )
        if current_schema != frozen.schema_digest:
            raise SchemaMismatch(
                "Prepared feature schema no longer matches the frozen bundle; "
                "rerun the training or retraining pipeline."
            )
        panel, features = self._panel_features()
        eligible = self.eligible(frozen, panel, features)
        origin_date = request.origin_date or eligible[-1]
        if origin_date not in eligible:
            raise InvalidOrigin(
                "Origin must be an observed weekday with complete model context."
            )
        origin = int(panel.index.get_loc(pd.Timestamp(origin_date)))
        values = self._predict(model_id, version, frozen, features, origin)
        prices = panel.y.to_numpy(dtype=float)
        origin_price = float(prices[origin])
        points = [
            LeadPoint(
                target_date=(pd.Timestamp(origin_date) + pd.offsets.BDay(lead)).date(),
                lead=int(lead),
                prediction=origin_price * float(np.exp(value)),
                checkpoint=bool(lead in frozen.training_config.checkpoints),
            )
            for lead, value in zip(frozen.training_config.leads, values[0])
        ]
        return LeadForecastResponse(
            model_id=model_id,
            version=version.name,
            origin_date=origin_date,
            origin_price=origin_price,
            training_cutoff=pd.Timestamp(manifest["training_cutoff"]).date(),
            frozen_at=datetime.fromisoformat(manifest["frozen_at"]),
            data_updated_since_freeze=(
                not self._data_identity_matches(manifest["data_digest"])
            ),
            points=points,
        )

    def snapshot_list(self, model_id: str) -> list[LeadSnapshotSummary]:
        """List published v2 snapshots; unknown models are 404 at the route."""
        if model_id not in self._known_models():
            raise InvalidOrigin(f"Unknown frozen model {model_id!r}.")
        return snapshots.list_snapshots(model_id, self._serving_root)

    def snapshot(self, model_id: str, snapshot_id: str) -> LeadSnapshot:
        """Read one immutable v2 snapshot without invoking inference."""
        if model_id not in self._known_models():
            raise InvalidOrigin(f"Unknown frozen model {model_id!r}.")
        try:
            return snapshots.read_snapshot(model_id, snapshot_id, self._serving_root)
        except snapshots.SnapshotNotFound as exc:
            raise ArtifactNotFound(str(exc)) from exc

    def _panel_features(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Return the panel and its experiment features (adds the derived return)."""
        panel, prepared, _ = self.prepared()
        return panel, self._features_builder(panel, prepared)

    def ready(self) -> None:
        """Validate prepared data, every active bundle, and the schema contract."""
        panel, features = self._panel_features()
        items = self.models().items
        if not items:
            raise FrozenModelUnavailable("No frozen model has been registered.")
        # The last row exercises the real inference path end to end.
        origin = len(panel) - 1
        for metadata in items:
            version = self._active_version(metadata.model_id)
            frozen = FrozenTrainingConfig.from_manifest(
                self._manifest(metadata.model_id, version)
            )
            current_schema = compute_schema_digest(
                frozen.recipe, frozen.feature_columns, frozen.training_config
            )
            if current_schema != frozen.schema_digest:
                raise SchemaMismatch(
                    f"The frozen bundle for {metadata.model_id!r} no longer "
                    "matches the prepared schema."
                )
            self._predict(metadata.model_id, version, frozen, features, origin)


__all__ = [
    "FrozenModelService",
    "FrozenModelUnavailable",
    "InvalidOrigin",
    "SchemaMismatch",
    "FrozenSelectionError",
]
