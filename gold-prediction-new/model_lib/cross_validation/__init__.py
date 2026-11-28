"""Deprecated shim for ``model_lib.cross_validation`` — see ``model_lib.legacy``.

The implementation moved to ``model_lib.legacy.cross_validation``. This shim
keeps the historical import path working during the serving transition only;
new code must import from ``model_lib.legacy`` directly. It will be removed in
the deferred cleanup (``docs/refactor_lstm_pipeline_plan.md`` §12 step 10).
"""

from __future__ import annotations

import importlib
import sys
import warnings

from model_lib.legacy.cross_validation.splitters import (  # noqa: F401
    forecast_origins as forecast_origins,
    make_folds as make_folds,
)
from model_lib.legacy.cross_validation.walk_forward import (  # noqa: F401
    run_cross_validation as run_cross_validation,
)

# Alias historical submodules so `model_lib.cross_validation.splitters` keeps resolving.
for _name in ("splitters", "walk_forward"):
    sys.modules[f"{__name__}.{_name}"] = importlib.import_module(
        f"model_lib.legacy.cross_validation.{_name}"
    )


warnings.warn(
    "model_lib.cross_validation is deprecated: the five-horizon training stack "
    "moved to model_lib.legacy.",
    DeprecationWarning,
    stacklevel=2,
)
