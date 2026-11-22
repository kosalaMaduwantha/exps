"""Typed configuration for the frozen-model pipelines.

Consumers: ``model_lib.models.data``, ``model_lib.models.selection``,
``model_lib.models.frozen``, ``model_lib.models.retraining``,
``model_lib.models.lstm`` and the pipeline scripts in ``scripts/``.

``ExperimentConfig`` holds the recipe-level training settings used by the LSTM
recipe; its validation encodes that recipe's 20-row context and 1..21 leads.
``FrozenTrainingConfig`` is the model-generic manifest view: it identifies *what*
was selected (model, recipe, feature set) and *when* (digests, freeze timestamp),
and never changes after the training pipeline freezes it.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

MANIFEST_SCHEMA_VERSION = 1
MANIFEST_AGGREGATION = "mean_log_return"
# Manifest keys every frozen bundle must carry, independent of the recipe.
REQUIRED_MANIFEST_KEYS = (
    "schema_version",
    "aggregation",
    "model_id",
    "recipe",
    "selected_candidate",
    "feature_columns",
    "schema_digest",
    "data_digest",
    "frozen_at",
    "training_cutoff",
    "config",
    "members",
)


@dataclass(frozen=True)
class ExperimentConfig:
    """Fixed comparison settings; smoke mode is a wiring check, never evidence."""

    lookback: int = 20
    leads: tuple[int, ...] = tuple(range(1, 22))
    checkpoints: tuple[int, ...] = (1, 5, 10, 21)
    seeds: tuple[int, ...] = (42, 43, 44)
    validation_steps: int = 360
    inner_splits: int = 3
    stride: int = 5
    max_epochs: int = 40
    patience: int = 8
    minimum_coverage: float = 0.60
    minimum_distinct: int = 3
    tie_tolerance: float = 0.001
    importance_repeats: int = 5
    smoke: bool = False

    def __post_init__(self) -> None:
        """Reject configurations that would silently alter the experiment contract."""
        # The recipe requires exactly 20 context rows and leads 1..21; anything
        # else would change the meaning of every saved artifact and forecast.
        if self.leads != tuple(range(1, 22)) or self.lookback != 20:
            raise ValueError(
                "This experiment requires 20 context rows and leads 1..21."
            )
        if self.checkpoints != (1, 5, 10, 21):
            raise ValueError("Required checkpoints are 1, 5, 10 and 21.")
        if not self.seeds or len(set(self.seeds)) != len(self.seeds):
            raise ValueError("Provide distinct training seeds.")
        if min(self.inner_splits, self.stride, self.max_epochs) < 1:
            raise ValueError("Split count, stride and epoch count must be positive.")
        if self.validation_steps // self.inner_splits <= max(self.leads):
            raise ValueError(
                "Each inner validation block must exceed the forecast horizon."
            )


@dataclass(frozen=True)
class FeatureCandidate:
    """A predeclared feature set; group membership identifies genuine external inputs."""

    identifier: str
    groups: tuple[str, ...]
    columns: tuple[str, ...]

    @property
    def uses_external_features(self) -> bool:
        """Distinguish the gold reference from eligible forecasting candidates."""
        return bool(self.groups)


@dataclass(frozen=True)
class ChronologicalSplit:
    """Inclusive training cutoff and evaluation stop, both positional row indices."""

    identifier: str
    cutoff: int
    stop: int


@dataclass(frozen=True)
class FrozenTrainingConfig:
    """The frozen selection identity stored in every manifest, and read downstream.

    Downstream pipelines (retrain, forecast, v2 serving) consume this object and
    are forbidden from reopening candidate selection. ``schema_digest`` identifies
    the prediction contract (recipe + ordered feature columns + training shape)
    and is a hard gate; ``data_digest`` is provenance for the data rows at freeze
    time and only drives staleness reporting.
    """

    model_id: str
    recipe: str
    selected_candidate: str
    feature_columns: tuple[str, ...]
    seeds: tuple[int, ...]
    training_config: ExperimentConfig
    schema_digest: str
    data_digest: str
    frozen_at: str
    training_cutoff: str

    def to_manifest(self) -> dict[str, Any]:
        """Return the manifest dictionary; members are added by the saver."""
        return dict(
            schema_version=MANIFEST_SCHEMA_VERSION,
            aggregation=MANIFEST_AGGREGATION,
            model_id=self.model_id,
            recipe=self.recipe,
            selected_candidate=self.selected_candidate,
            feature_columns=list(self.feature_columns),
            seeds=list(self.seeds),
            schema_digest=self.schema_digest,
            data_digest=self.data_digest,
            frozen_at=self.frozen_at,
            training_cutoff=self.training_cutoff,
            config=asdict(self.training_config),
        )

    @classmethod
    def from_manifest(cls, manifest: dict[str, Any]) -> FrozenTrainingConfig:
        """Rebuild the typed view; missing or foreign manifests raise ``ValueError``."""
        missing = set(REQUIRED_MANIFEST_KEYS) - set(manifest)
        if missing:
            raise ValueError(f"Frozen manifest is missing keys: {sorted(missing)}")
        if manifest["schema_version"] != MANIFEST_SCHEMA_VERSION:
            raise ValueError("Unsupported frozen-manifest schema version.")
        if manifest["aggregation"] != MANIFEST_AGGREGATION:
            raise ValueError("Unsupported frozen-manifest aggregation.")
        settings = dict(manifest["config"])
        # JSON round-trips tuples as lists; restore the dataclass's tuple contract.
        for key in ("leads", "checkpoints", "seeds"):
            settings[key] = tuple(settings[key])
        return cls(
            model_id=str(manifest["model_id"]),
            recipe=str(manifest["recipe"]),
            selected_candidate=str(manifest["selected_candidate"]),
            feature_columns=tuple(manifest["feature_columns"]),
            seeds=tuple(settings["seeds"]),
            training_config=ExperimentConfig(**settings),
            schema_digest=str(manifest["schema_digest"]),
            data_digest=str(manifest["data_digest"]),
            frozen_at=str(manifest["frozen_at"]),
            training_cutoff=str(manifest["training_cutoff"]),
        )
