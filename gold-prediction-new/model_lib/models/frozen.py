"""Generic frozen-bundle persistence: manifest save/load, active pointer, archive.

Consumers: ``model_lib.models.lstm.publishing``, ``model_lib.models.retraining``,
the pipeline scripts and v2 serving. This module owns the on-disk layout under
``artifacts/frozen/{model_id}/``:

- ``v{stamp}/`` immutable version directories (manifest, model files, diagnostics)
- ``active`` a one-line pointer file naming the current version
- ``archive/`` superseded selections, moved intact before the pointer switches

Smoke results can never reach any publication path here.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from numpy.typing import NDArray

from model_lib.models.config import (
    MANIFEST_SCHEMA_VERSION,
    ExperimentConfig,
    FrozenTrainingConfig,
)
from model_lib.models.lstm.inference import (
    FittedSeedModel,
    predict_seed_log_returns,
)
from model_lib.settings import ROOT

Array = NDArray[Any]

# One component of a path only: no slashes, no traversal.
IDENTIFIER = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,99}$")


def validate_identifier(value: str) -> str:
    """Return ``value`` when it is a safe single path component; raise otherwise."""
    if not IDENTIFIER.fullmatch(value):
        raise ValueError(f"Unsafe artifact identifier: {value!r}")
    return value


def model_root(model_id: str, frozen_root: Path | None = None) -> Path:
    """Return the frozen-bundle root for one model (default under ``ROOT/artifacts/frozen``).

    ``frozen_root`` is injectable so tests and tooling can exercise the layout
    against a temporary directory without touching the published store.
    """
    base = frozen_root if frozen_root is not None else ROOT / "artifacts" / "frozen"
    return base / validate_identifier(model_id)


def compute_schema_digest(
    recipe: str, columns: tuple[str, ...], config: ExperimentConfig
) -> str:
    """Digest the prediction contract: recipe, ordered feature columns and training shape.

    This is the hard gate downstream: a mismatch means the prepared schema no
    longer matches the frozen model, and prediction must fail rather than
    silently use a different feature order or target definition.
    """
    payload = json.dumps(
        {
            "recipe": recipe,
            "feature_columns": list(columns),
            "lookback": config.lookback,
            "leads": list(config.leads),
        },
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode()).hexdigest()


def _atomic_write_text(path: Path, text: str) -> None:
    """Write text through a temporary file and an atomic replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(dir=path.parent, prefix=".frozen-")
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as stream:
            stream.write(text)
        os.replace(temporary, path)
    finally:
        # The replace consumed the temporary name on success; clean up on failure.
        if os.path.exists(temporary):
            os.unlink(temporary)


def resolve_active(model_root: Path) -> Path | None:
    """Resolve the ``active`` pointer to an existing version directory, or ``None``."""
    pointer = model_root / "active"
    if not pointer.is_file():
        return None
    version = validate_identifier(pointer.read_text(encoding="utf-8").strip())
    version_dir = model_root / version
    if not version_dir.is_dir():
        raise FileNotFoundError(
            f"Active version {version!r} is missing under {model_root}."
        )
    return version_dir


def _read_manifest(version_dir: Path) -> dict[str, Any]:
    """Read and return the manifest of a frozen version directory."""
    return json.loads((version_dir / "manifest.json").read_text(encoding="utf-8"))


def archive_active_version(model_root: Path, superseded_by: str) -> str | None:
    """Move the currently active version into ``archive/`` and log the event.

    The move happens *before* any pointer change so a crash can never leave a
    selection unarchived. Returns the archived directory name, or ``None`` when
    there was no previous active version.
    """
    previous = resolve_active(model_root)
    if previous is None:
        return None
    archive_dir = model_root / "archive"
    archive_dir.mkdir(parents=True, exist_ok=True)
    target = archive_dir / previous.name
    # Keep every archived version intact; on a name collision, add a suffix
    # instead of overwriting history.
    suffix = 1
    while target.exists():
        target = archive_dir / f"{previous.name}_{suffix}"
        suffix += 1
    previous.rename(target)
    manifest = _read_manifest(target)
    append_archive_index(
        model_root,
        dict(
            archived_at=datetime.now(timezone.utc).isoformat(),
            archived_version=target.name,
            superseded_by=superseded_by,
            selected_candidate=manifest.get("selected_candidate"),
            data_digest=manifest.get("data_digest"),
        ),
    )
    return target.name


def append_archive_index(model_root: Path, record: dict[str, Any]) -> None:
    """Append one archive event to ``archive/archive_index.json``; records are never removed."""
    index_path = model_root / "archive" / "archive_index.json"
    if index_path.is_file():
        events: list[dict[str, Any]] = json.loads(
            index_path.read_text(encoding="utf-8")
        )
    else:
        events = []
    events.append(record)
    _atomic_write_text(index_path, json.dumps(events, indent=2))


def switch_active(
    model_root: Path, version_name: str, *, archive_previous: bool = True
) -> None:
    """Point ``active`` at ``version_name``, optionally archiving the previous version.

    Order is deliberate: archive first, pointer second. A crash between the two
    steps leaves the pointer on a still-valid (now-archived) version rather than
    dangling on a moved one. Retrains pass ``archive_previous=False``: they share
    the same selection as the previous version, whose history remains in its own
    immutable ``v{stamp}`` directory (plan §7 — archive is for superseded
    *selections* only).
    """
    validate_identifier(version_name)
    if not (model_root / version_name).is_dir():
        raise FileNotFoundError(f"Version {version_name!r} does not exist yet.")
    if archive_previous:
        archive_active_version(model_root, version_name)
    _atomic_write_text(model_root / "active", version_name + "\n")


def save_ensemble(
    bundles: list[FittedSeedModel],
    output: Path,
    config: ExperimentConfig,
    *,
    model_id: str,
    recipe: str,
    selected_candidate: str,
    schema_digest: str,
    data_digest: str,
    training_cutoff: str,
) -> None:
    """Save networks and preprocessing states plus a manifest with explicit feature order."""
    if config.smoke:
        raise ValueError("Smoke mode cannot publish a forecasting ensemble.")
    output.mkdir(parents=True, exist_ok=True)
    members = []
    for bundle in bundles:
        network_name = f"network_seed_{bundle.seed}.keras"
        state_name = f"preprocessing_seed_{bundle.seed}.joblib"
        bundle.model.save(output / network_name)
        state = {key: value for key, value in vars(bundle).items() if key != "model"}
        joblib.dump(state, output / state_name)
        members.append(
            dict(seed=bundle.seed, network=network_name, preprocessing=state_name)
        )
    frozen_config = FrozenTrainingConfig(
        model_id=model_id,
        recipe=recipe,
        selected_candidate=selected_candidate,
        feature_columns=tuple(bundles[0].columns) if bundles else (),
        seeds=tuple(bundle.seed for bundle in bundles),
        training_config=config,
        schema_digest=schema_digest,
        data_digest=data_digest,
        frozen_at=datetime.now(timezone.utc).isoformat(),
        training_cutoff=training_cutoff,
    )
    manifest = frozen_config.to_manifest()
    manifest["members"] = members
    _atomic_write_text(
        output / "manifest.json", json.dumps(manifest, indent=2, default=str)
    )


def load_ensemble(
    output: Path,
) -> tuple[list[FittedSeedModel], ExperimentConfig, dict[str, Any]]:
    """Reload trusted local frozen files; models are loaded for inference only.

    The typed ``FrozenTrainingConfig`` view validates the required generic keys,
    so a corrupt or foreign manifest fails here instead of during prediction.
    """
    import tensorflow as tf

    manifest = _read_manifest(output)
    frozen_config = FrozenTrainingConfig.from_manifest(manifest)
    bundles = []
    for member in manifest["members"]:
        model = tf.keras.models.load_model(output / member["network"], compile=False)
        state = joblib.load(output / member["preprocessing"])
        bundles.append(FittedSeedModel(model=model, **state))
    return bundles, frozen_config.training_config, manifest


def forecast_from_saved_ensemble(
    output: Path,
    features: pd.DataFrame,
    origins: Array,
) -> Array:
    """Return log-return predictions from the saved manifest, preserving its feature order."""
    bundles, config, _ = load_ensemble(output)
    return np.mean(
        [
            predict_seed_log_returns(bundle, features, origins, config)
            for bundle in bundles
        ],
        axis=0,
    )


def migrate_published_selection(
    source: Path, target_model: str, frozen_root: Path | None = None
) -> Path:
    """Register an existing published experiment bundle without any retraining.

    Reads the legacy ``ensemble.json`` plus ``experiment.json`` (selected
    candidate and columns), copies the whole version directory intact under
    ``artifacts/frozen/{model}/v{stamp}/``, writes the generic manifest, and
    switches the ``active`` pointer. This is a time-costly-selection rescue: the
    networks and preprocessing states are copied, never refitted.
    """
    model_id = validate_identifier(target_model)
    legacy_manifest = json.loads((source / "ensemble.json").read_text(encoding="utf-8"))
    experiment = json.loads((source / "experiment.json").read_text(encoding="utf-8"))
    settings = dict(legacy_manifest["config"])
    for key in ("leads", "checkpoints", "seeds"):
        settings[key] = tuple(settings[key])
    config = ExperimentConfig(**settings)
    columns = tuple(experiment["columns"])
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    version_dir = model_root(model_id, frozen_root) / f"v{stamp}"
    if version_dir.exists():
        raise ValueError("A frozen version already exists for this stamp.")
    shutil.copytree(source, version_dir)
    frozen_config = FrozenTrainingConfig(
        model_id=model_id,
        recipe=str(experiment["recipe"]),
        selected_candidate=str(experiment["selected_candidate"]),
        feature_columns=columns,
        seeds=config.seeds,
        training_config=config,
        schema_digest=compute_schema_digest(str(experiment["recipe"]), columns, config),
        data_digest=prepared_data_digest(),
        frozen_at=datetime.now(timezone.utc).isoformat(),
        training_cutoff=str(experiment.get("forecast_origin", "")),
    )
    manifest = frozen_config.to_manifest()
    # Preserve the legacy member mapping (network/preprocessing file names).
    manifest["members"] = legacy_manifest["members"]
    _atomic_write_text(
        version_dir / "manifest.json", json.dumps(manifest, indent=2, default=str)
    )
    # The source bundle keeps its original name; archival history starts here.
    _atomic_write_text(
        model_root(model_id, frozen_root) / "active", version_dir.name + "\n"
    )
    return version_dir


def prepared_data_digest() -> str:
    """Return the current prepared-data identity; a thin, test-friendly wrapper."""
    from model_lib.artifacts.registry import prepared_digest

    return prepared_digest(ROOT)


__all__ = [
    "MANIFEST_SCHEMA_VERSION",
    "archive_active_version",
    "append_archive_index",
    "compute_schema_digest",
    "forecast_from_saved_ensemble",
    "load_ensemble",
    "migrate_published_selection",
    "model_root",
    "prepared_data_digest",
    "resolve_active",
    "save_ensemble",
    "switch_active",
    "validate_identifier",
]
