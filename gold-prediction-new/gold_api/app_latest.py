"""FastAPI v2 application: the frozen-model serving stack.

Run ``uvicorn gold_api.main:app`` with ``GOLD_SERVING_STACK=v2``.
Import/startup creates no artifacts and performs no model fitting.
"""

from __future__ import annotations

import logging

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from gold_api.model_routes import ERRORS, create_routes
from gold_api.model_service import (
    FrozenModelService,
    FrozenModelUnavailable,
    InvalidOrigin,
    SchemaMismatch,
)
from gold_contracts.v2 import ErrorResponse
from model_lib.artifacts.registry import ArtifactNotFound

logger = logging.getLogger(__name__)


def create_app(service: FrozenModelService | None = None) -> FastAPI:
    """Create an injectable v2 application; tests supply fixture-backed services."""
    if service is None:
        service = FrozenModelService()
    api = FastAPI(
        title="Gold Forecast API (v2 frozen models)",
        version="2.0.0",
        responses=ERRORS,
    )

    @api.exception_handler(FrozenModelUnavailable)
    async def unavailable(
        request: Request, exc: FrozenModelUnavailable
    ) -> JSONResponse:
        """Log the failure and map missing/corrupt frozen data to 503."""
        logger.warning(
            "Frozen artifact unavailable for %s %s: %s",
            request.method,
            request.url.path,
            exc,
            exc_info=(type(exc), exc, exc.__traceback__),
        )
        return JSONResponse(
            status_code=503,
            content=ErrorResponse(code="unavailable", message=str(exc)).model_dump(),
        )

    @api.exception_handler(ArtifactNotFound)
    async def not_found(_request: Request, exc: ArtifactNotFound) -> JSONResponse:
        """Unknown snapshot identity is 404."""
        return JSONResponse(
            status_code=404,
            content=ErrorResponse(code="not_found", message=str(exc)).model_dump(),
        )

    @api.exception_handler(SchemaMismatch)
    async def schema_conflict(_request: Request, exc: SchemaMismatch) -> JSONResponse:
        """The frozen contract no longer matches the prepared schema: 409."""
        return JSONResponse(
            status_code=409,
            content=ErrorResponse(
                code="schema_conflict", message=str(exc)
            ).model_dump(),
        )

    @api.exception_handler(InvalidOrigin)
    async def invalid(_request: Request, exc: InvalidOrigin) -> JSONResponse:
        """Domain input validation follows the same typed error shape as schemas."""
        return JSONResponse(
            status_code=422,
            content=ErrorResponse(
                code="invalid_request", message=str(exc)
            ).model_dump(),
        )

    @api.exception_handler(RequestValidationError)
    async def schema_invalid(
        _request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        """Avoid serializing non-finite invalid input inside validation error bodies."""
        fields = ", ".join(".".join(map(str, error["loc"])) for error in exc.errors())
        return JSONResponse(
            status_code=422,
            content=ErrorResponse(
                code="invalid_request",
                message=f"Invalid fields: {fields}",
            ).model_dump(),
        )

    api.include_router(create_routes(service))
    return api


app_latest = create_app()
