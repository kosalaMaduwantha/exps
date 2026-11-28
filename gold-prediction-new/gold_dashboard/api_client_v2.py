"""Typed HTTPX client for the v2 frozen-model API. Parses every response.

Same patterns as the v1 client (connection lifecycle, bounded GET cache,
actionable errors) but bound to the v2 contracts; the two clients never share
schema expectations. This module depends only on HTTPX and the v2 contracts.
"""

from __future__ import annotations

from datetime import date
from threading import RLock
from typing import TypeVar

import httpx
from cachetools import TTLCache
from pydantic import BaseModel, ValidationError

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

T = TypeVar("T", bound=BaseModel)
ReadCacheKey = tuple[tuple[str, str], str, tuple[tuple[str, str | int], ...]]
_cache: TTLCache[ReadCacheKey, bytes] = TTLCache(maxsize=128, ttl=60)
_cache_lock = RLock()


def clear_read_cache() -> None:
    """Clear bounded read-only response caching after an explicit refresh."""
    with _cache_lock:
        _cache.clear()


class ApiError(RuntimeError):
    """Actionable client error, with optional HTTP status for conflict handling."""

    def __init__(self, message: str, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class V2ApiClient:
    """Context-managed validated v2 API client with bounded network waits."""

    def __init__(
        self,
        base_url: str,
        *,
        transport: httpx.BaseTransport | None = None,
        cache_version: str = "",
    ) -> None:
        self._cache_key = (base_url.rstrip("/"), cache_version)
        self._cache_enabled = transport is None
        self._http = httpx.Client(
            base_url=base_url.rstrip("/"),
            transport=transport,
            timeout=httpx.Timeout(60.0, connect=5.0),
            trust_env=False,
        )

    def __enter__(self) -> "V2ApiClient":
        return self

    def __exit__(self, *args: object) -> None:
        self._http.close()

    def _request(
        self,
        method: str,
        path: str,
        schema: type[T],
        *,
        body: BaseModel | None = None,
    ) -> T:
        cache_key = (self._cache_key, path, ())
        if method == "GET" and self._cache_enabled:
            with _cache_lock:
                cached = _cache.get(cache_key)
            if cached is not None:
                return schema.model_validate_json(cached)
        try:
            response = self._http.request(
                method, path, json=body.model_dump(mode="json") if body else None
            )
        except httpx.HTTPError as exc:
            raise ApiError(
                "Cannot reach the v2 API. Check its URL and that Uvicorn is running."
            ) from exc
        if response.is_error:
            try:
                error = ErrorResponse.model_validate_json(response.content)
                message = error.message
            except ValidationError:
                message = f"API returned HTTP {response.status_code}."
            raise ApiError(message, response.status_code)
        try:
            parsed = schema.model_validate_json(response.content)
            if method == "GET" and self._cache_enabled:
                with _cache_lock:
                    _cache[cache_key] = response.content
            return parsed
        except ValidationError as exc:
            raise ApiError(
                "API response does not match schema v2; check client/server versions."
            ) from exc

    def health(self) -> Health:
        """Return stack liveness; the dashboard verifies the serving stack."""
        return self._request("GET", "/health", Health)

    def models(self) -> FrozenModelList:
        """Return frozen models with an active bundle and their staleness state."""
        return self._request("GET", "/models", FrozenModelList)

    def model(self, model_id: str) -> FrozenModelMetadata:
        """Refresh one frozen model's metadata, notably after a 409 conflict."""
        return self._request("GET", f"/models/{model_id}", FrozenModelMetadata)

    def history(self, start_date: date, end_date: date) -> History:
        """Read current prepared history for the chart."""
        return self._request(
            "GET", f"/history?start_date={start_date.isoformat()}&end_date={end_date.isoformat()}",
            History,
        )

    def forecast(
        self, model_id: str, request: LeadForecastRequest
    ) -> LeadForecastResponse:
        """Submit an inference-only lead forecast; POSTs are never cached."""
        return self._request(
            "POST", f"/models/{model_id}/forecast", LeadForecastResponse, body=request
        )

    def snapshots(self, model_id: str) -> LeadSnapshotList:
        """Return published v2 snapshots in newest-origin order."""
        return self._request("GET", f"/models/{model_id}/snapshots", LeadSnapshotList)

    def snapshot(self, model_id: str, snapshot_id: str) -> LeadSnapshot:
        """Read one immutable published snapshot; never requests inference."""
        return self._request(
            "GET",
            f"/models/{model_id}/snapshots/{snapshot_id}",
            LeadSnapshot,
        )
