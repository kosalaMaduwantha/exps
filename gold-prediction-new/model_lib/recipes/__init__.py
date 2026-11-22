"""Deprecated shim for ``model_lib.recipes`` — see ``model_lib.legacy``.

The implementation moved to ``model_lib.legacy.recipes``. This shim keeps the
historical import path working for the deprecated sibling notebooks only; new
code must import from ``model_lib.legacy`` directly. It will be removed in the
deferred cleanup (``docs/refactor_lstm_pipeline_plan.md`` §12 step 10).
"""

from __future__ import annotations

import importlib
import sys
import warnings

from model_lib.legacy.recipes import (  # noqa: F401
    record_diagnostic_recipe as record_diagnostic_recipe,
)

# Alias historical submodules so `model_lib.recipes.daily_xgboost_challenger`
# keeps resolving.
for _name in (
    "daily_prophet_experiment",
    "daily_xgboost_challenger",
    "legacy_monthly_prophet",
):
    sys.modules[f"{__name__}.{_name}"] = importlib.import_module(
        f"model_lib.legacy.recipes.{_name}"
    )

del _name

warnings.warn(
    "model_lib.recipes is deprecated: the diagnostic notebook recipes moved to "
    "model_lib.legacy.recipes.",
    DeprecationWarning,
    stacklevel=2,
)
