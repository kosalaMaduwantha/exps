"""Deprecated shim for ``model_lib.forecasting`` — see ``model_lib.legacy``.

The implementation moved to ``model_lib.legacy.forecasting``. This shim keeps
the historical import path working during the serving transition only (the API
still loads published legacy bundles through it); new code must import from
``model_lib.legacy`` directly. It will be removed in the deferred cleanup
(``docs/refactor_lstm_pipeline_plan.md`` §12 step 10).
"""

from __future__ import annotations

import importlib
import sys
import warnings

from model_lib.legacy.forecasting.predictor import predict_model as predict_model  # noqa: F401

# Alias historical submodules so `model_lib.forecasting.predictor` keeps resolving.
for _name in ("notebook", "predictor", "regressors"):
    sys.modules[f"{__name__}.{_name}"] = importlib.import_module(
        f"model_lib.legacy.forecasting.{_name}"
    )


warnings.warn(
    "model_lib.forecasting is deprecated: the five-horizon serving path "
    "moved to model_lib.legacy. New frozen-model serving uses gold_api.model_service.",
    DeprecationWarning,
    stacklevel=2,
)
