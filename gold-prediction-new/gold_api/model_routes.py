"""HTTP routes for the v2 frozen-model stack (plan §8).

Consumers: ``gold_api.main_v2`` mounts these routes; the legacy
``gold_api.main`` application never imports this module. Same pagination and
error-contract philosophy as v1, with v2 payload schemas.
"""

from __future__ import annotations

from typing import Any
from datetime import date

from fastapi import APIRouter

from gold_contracts.v2 import (
    ErrorResponse,
    FrozenModelList,
    FrozenModelMetadata,
    Health,
    History,
    LeadForecastRequest,
    LeadForecastResponse,
    LeadSnapshot,
    LeadSnapshotList,
)
from gold_api.model_service import (
    FrozenModelService,
    InvalidOrigin,
    SchemaMismatch,
)

# FastAPI's OpenAPI response metadata is a third-party heterogeneous mapping.
ERRORS: dict[int | str, dict[str, Any]] = {
    code: {"model": ErrorResponse} for code in (404, 409, 422, 503)
}


def create_routes(service: FrozenModelService) -> APIRouter:
    """Build the v2 router against an injectable service (tests supply fixtures)."""
    router = APIRouter(responses=ERRORS)

    @router.get("/health", response_model=Health)
    def health() -> Health:
        """Liveness only; no disk reads or native model imports."""
        return Health(status="ok", message="v2 API is running.")

    @router.get("/ready", response_model=Health)
    def ready() -> Health:
        """Readiness validates prepared data and every active frozen bundle."""
        service.ready()
        return Health(status="ok", message="Prepared data and frozen models are ready.")

    @router.get("/history", response_model=History)
    def history(start_date: date, end_date: date) -> History:
        """Return current prepared observed history for the requested dates."""
        return service.history(start_date, end_date)

    @router.get("/models", response_model=FrozenModelList)
    def models() -> FrozenModelList:
        """List frozen models with an active bundle and their staleness state."""
        return service.models()

    @router.get("/models/{model_id}", response_model=FrozenModelMetadata)
    def model(model_id: str) -> FrozenModelMetadata:
        """Return the frozen manifest metadata for one registered model."""
        return service.metadata(model_id)

    @router.post("/models/{model_id}/forecast", response_model=LeadForecastResponse)
    def forecast(model_id: str, request: LeadForecastRequest) -> LeadForecastResponse:
        """Inference-only lead forecast from one observed origin; no refit."""
        return service.predict(model_id, request)

    @router.get("/models/{model_id}/snapshots", response_model=LeadSnapshotList)
    def snapshot_list(model_id: str) -> LeadSnapshotList:
        """List published v2 snapshots; an empty list is a valid result."""
        return LeadSnapshotList(items=service.snapshot_list(model_id))

    @router.get(
        "/models/{model_id}/snapshots/{snapshot_id}", response_model=LeadSnapshot
    )
    def snapshot(model_id: str, snapshot_id: str) -> LeadSnapshot:
        """Read one immutable snapshot without invoking inference."""
        return service.snapshot(model_id, snapshot_id)

    return router


__all__ = ["ERRORS", "create_routes", "InvalidOrigin", "SchemaMismatch"]
