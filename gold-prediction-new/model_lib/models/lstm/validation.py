"""LSTM frozen-bundle validation used by serving and the frozen loader.

A frozen bundle is valid when every seed member predicts with exactly the
frozen feature columns, in the frozen order. Anything else must fail loudly
instead of silently producing a forecast from permuted inputs.
"""

from __future__ import annotations

from typing import Any

from model_lib.models.config import FrozenTrainingConfig


def validate_frozen_bundle(
    bundles: list[Any], frozen_config: FrozenTrainingConfig
) -> None:
    """Raise ``ValueError`` unless every member matches the frozen feature contract."""
    if not bundles:
        raise ValueError("Frozen bundle has no seed members.")
    expected = tuple(frozen_config.feature_columns)
    for bundle in bundles:
        if tuple(bundle.columns) != expected:
            raise ValueError(
                "Frozen bundle member feature order does not match the manifest."
            )
