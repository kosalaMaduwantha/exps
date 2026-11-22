"""No-CV retraining: refit an already frozen selection on the full updated history.

Consumers: ``scripts/retrain_model.py``. This module is deliberately forbidden
from importing the selection driver: selection happened once in the training
pipeline and is a time-costly operation, so retraining must reuse the frozen
manifest (model config, feature set, seeds) exactly as stored. Validation of
that rule is enforced by ``tests/test_models_retraining.py``.

Retrain refits on all eligible history — previously trained rows plus every new
row — from a fresh network, matching the established refit recipe. It never
performs new-rows-only incremental fitting.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from model_lib.models.config import FrozenTrainingConfig
from model_lib.models.frozen import (
    model_root,
    prepared_data_digest,
    resolve_active,
    save_ensemble,
    switch_active,
)
from model_lib.models.recipes import ModelRecipe, get_recipe, validate_recipe_bundle


class FrozenSelectionError(ValueError):
    """The frozen manifest is missing, invalid, or incompatible with the request."""


def load_frozen_selection(
    model_id: str, frozen_root: Path | None = None
) -> tuple[Path, FrozenTrainingConfig]:
    """Resolve and validate the active frozen manifest for one model.

    Returns the active version directory and its typed config. Raises
    ``FrozenSelectionError`` when there is no active bundle or the manifest is
    unreadable/foreign; downstream pipelines must never guess a selection.
    """
    root = model_root(model_id, frozen_root)
    version = resolve_active(root)
    if version is None:
        raise FrozenSelectionError(
            f"No frozen selection is active for model {model_id!r}; "
            "run the training pipeline first."
        )
    manifest = json.loads((version / "manifest.json").read_text(encoding="utf-8"))
    try:
        frozen_config = FrozenTrainingConfig.from_manifest(manifest)
    except (ValueError, KeyError, TypeError) as exc:
        raise FrozenSelectionError(
            f"The frozen manifest for {model_id!r} is invalid: {exc}"
        ) from exc
    return version, frozen_config


def retrain_from_frozen(
    model_id: str,
    panel: pd.DataFrame,
    features: pd.DataFrame,
    *,
    recipe: ModelRecipe | None = None,
    frozen_root: Path | None = None,
    progress: Callable[[str], None] = print,
) -> Path:
    """Refit the frozen selection on all available history and freeze a new version.

    Reuses the frozen feature set, candidate, seeds and training configuration
    from the active manifest. The recipe's ``evaluate`` (cross-validation) is
    never called. Returns the new immutable version directory after switching
    the ``active`` pointer (which archives the previous selection only when a
    *selection* changes — retrains share the selection, so their history lives
    in their own version directories; see the plan §7 archive semantics).
    """
    selected_recipe = recipe if recipe is not None else get_recipe(model_id)
    version, frozen_config = load_frozen_selection(model_id, frozen_root)
    if frozen_config.recipe != selected_recipe.recipe_name:
        raise FrozenSelectionError(
            f"Active frozen recipe {frozen_config.recipe!r} does not match "
            f"recipe {selected_recipe.recipe_name!r}."
        )
    columns = tuple(frozen_config.feature_columns)
    prices = panel["y"].to_numpy(dtype=float)
    # Refit through the latest observed row: previously trained history plus
    # every new row, from a fresh network per seed (the established recipe).
    latest = int(np.flatnonzero(np.isfinite(prices))[-1])
    new_bundles = []
    for seed in frozen_config.seeds:
        progress(f"retrain {model_id}: seed {seed} through cutoff {latest}")
        new_bundles.append(
            selected_recipe.fit_frozen(
                features, prices, columns, latest, seed, frozen_config.training_config
            )
        )
    validate_recipe_bundle(selected_recipe, new_bundles, frozen_config)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    new_version = model_root(model_id, frozen_root) / f"v{stamp}"
    if new_version.exists():
        raise FrozenSelectionError("A frozen version already exists for this stamp.")
    # The schema contract is unchanged by retraining; the data identity is new.
    save_ensemble(
        new_bundles,
        new_version,
        frozen_config.training_config,
        model_id=model_id,
        recipe=frozen_config.recipe,
        selected_candidate=frozen_config.selected_candidate,
        schema_digest=frozen_config.schema_digest,
        data_digest=prepared_data_digest(),
        training_cutoff=str(panel.index[latest].date()),
    )
    # Retrain shares the selection with the replaced version, so that version
    # stays in place under its own v{stamp}; only the pointer moves.
    switch_active(
        model_root(model_id, frozen_root), new_version.name, archive_previous=False
    )
    return new_version
