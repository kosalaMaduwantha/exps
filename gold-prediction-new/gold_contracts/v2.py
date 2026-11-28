"""API schema v2 for the frozen-model serving stack (plan §8).

v2 payloads are model-generic: any registered frozen recipe (LSTM today,
XGBoost later) is described by the same shapes. A forecast is a lead-level
price path from one observed origin — structurally different from the v1
five-horizon contract, so v2 defines its own schemas here and v1 stays
untouched. Same rules as v1: ISO dates, finite JSON numbers, explicit nulls,
unknown fields rejected. No modeling or server dependencies live here.
"""

from datetime import date, datetime
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, FiniteFloat

Identifier = Annotated[str, Field(pattern=r"^[a-zA-Z0-9][a-zA-Z0-9_.-]{0,99}$")]
PositiveInt = Annotated[int, Field(strict=True, gt=0)]


class V2Contract(BaseModel):
    """Strict schema base for v2 payloads; same JSON-safety rules as v1."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    schema_version: Literal[2] = 2


class FrozenModelMetadata(V2Contract):
    """The active frozen bundle identity, feature set and staleness report."""

    model_id: str
    version: Identifier
    recipe: str
    selected_candidate: str
    feature_columns: list[str] = Field(min_length=1)
    seeds: list[int] = Field(min_length=1)
    training_cutoff: date
    frozen_at: datetime
    schema_digest: str
    data_digest: str
    data_updated_since_freeze: bool
    calendar: Literal["weekday_grid"] = "weekday_grid"
    currency: Literal["USD"] = "USD"


class FrozenModelList(V2Contract):
    """Every registered frozen model with an active bundle."""

    items: list[FrozenModelMetadata]


class HistoryRow(V2Contract):
    """Observed target price; unobserved rows have no price."""

    date: date
    price: FiniteFloat | None
    observed: bool


class History(V2Contract):
    """Current prepared target history within the requested dates."""

    items: list[HistoryRow]


class LeadForecastRequest(V2Contract):
    """Inference-only request; the origin must be an observed weekday.

    No scenario overrides in v2: the frozen recipe predicts from observed
    inputs only. Omitting ``origin_date`` uses the latest observed origin.
    """

    origin_date: date | None = None


class LeadPoint(V2Contract):
    """One lead-step price forecast; not an interpolated daily row."""

    target_date: date
    lead: PositiveInt
    prediction: FiniteFloat
    checkpoint: bool


class LeadForecastResponse(V2Contract):
    """Frozen-inference response with frozen-bundle provenance and staleness."""

    model_id: str
    version: Identifier
    origin_date: date
    origin_price: FiniteFloat
    training_cutoff: date
    frozen_at: datetime
    data_updated_since_freeze: bool
    calendar: Literal["weekday_grid"] = "weekday_grid"
    currency: Literal["USD"] = "USD"
    points: list[LeadPoint] = Field(min_length=1)


class FrozenProvenance(V2Contract):
    """Published v2 snapshot provenance; no inferred accuracy claims."""

    model_id: str
    version: Identifier
    recipe: str
    selected_candidate: str
    schema_digest: str
    data_digest: str
    training_cutoff: date
    frozen_at: datetime
    assumptions: str
    created_at: datetime


class LeadSnapshot(V2Contract):
    """Published future lead forecast; retrieval never executes inference."""

    snapshot_id: Identifier
    provenance: FrozenProvenance
    origin_date: date
    origin_price: FiniteFloat
    points: list[LeadPoint] = Field(min_length=1)


class LeadSnapshotSummary(V2Contract):
    """Small immutable v2 snapshot selector payload."""

    snapshot_id: Identifier
    provenance: FrozenProvenance
    origin_date: date
    leads: list[int]


class LeadSnapshotList(V2Contract):
    """Available published v2 snapshots, newest origin first."""

    items: list[LeadSnapshotSummary]


class ErrorResponse(V2Contract):
    """Uniform machine-readable v2 errors; details do not expose local paths."""

    code: str
    message: str


class Health(V2Contract):
    """Liveness/readiness status with the serving stack identified."""

    status: Literal["ok", "unavailable"]
    message: str
    stack: Literal["v2"] = "v2"
