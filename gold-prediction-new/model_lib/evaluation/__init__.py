"""Deprecated shim for ``model_lib.evaluation`` — see ``model_lib.legacy``.

The implementation moved to ``model_lib.legacy.evaluation``. This shim keeps
the historical import path working during the serving transition only; new code
must import from ``model_lib.legacy`` directly. It will be removed in the
deferred cleanup (``docs/refactor_lstm_pipeline_plan.md`` §12 step 10).
"""

from __future__ import annotations

import importlib
import sys
import warnings

from model_lib.legacy.evaluation.metrics import (  # noqa: F401
    metrics as metrics,
    predictions_frame as predictions_frame,
)

# Alias historical submodules so `model_lib.evaluation.metrics` keeps resolving.
for _name in ("comparison", "diagnostics", "holdout", "metrics"):
    sys.modules[f"{__name__}.{_name}"] = importlib.import_module(
        f"model_lib.legacy.evaluation.{_name}"
    )


warnings.warn(
    "model_lib.evaluation is deprecated: the five-horizon training stack "
    "moved to model_lib.legacy.",
    DeprecationWarning,
    stacklevel=2,
)
