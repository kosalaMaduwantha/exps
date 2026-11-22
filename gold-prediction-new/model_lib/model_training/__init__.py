"""Deprecated shim for ``model_lib.model_training`` — see ``model_lib.legacy``.

The implementation moved to ``model_lib.legacy.model_training``. This shim keeps
the historical import path working for notebooks and the serving transition
only; new code must import from ``model_lib.models`` (active stack) or
``model_lib.legacy`` directly. It will be removed in the deferred cleanup
(``docs/refactor_lstm_pipeline_plan.md`` §12 step 10).
"""

from __future__ import annotations

import importlib
import sys
import warnings

from model_lib.legacy.model_training import (  # noqa: F401
    DEFAULT_TRIALS as DEFAULT_TRIALS,
    build_network as build_network,
    compare_results as compare_results,
    evaluate_holdout as evaluate_holdout,
    fit_model as fit_model,
    fit_prophet as fit_prophet,
    fit_recurrent as fit_recurrent,
    fit_xgboost as fit_xgboost,
    forecast_external_paths as forecast_external_paths,
    load_bundle as load_bundle,
    predict_model as predict_model,
    refit_and_forecast as refit_and_forecast,
    run_cross_validation as run_cross_validation,
    save_bundle as save_bundle,
    score_predictions as score_predictions,
    select_parameters as select_parameters,
    sequence_rows as sequence_rows,
    supervised_rows as supervised_rows,
    windows as windows,
)

# Alias every historical submodule so `model_lib.model_training.trainer` and
# friends keep resolving to the moved implementation objects.
for _name in ("prophet", "recurrent", "selection", "trainer", "xgboost"):
    sys.modules[f"{__name__}.{_name}"] = importlib.import_module(
        f"model_lib.legacy.model_training.{_name}"
    )

del _name

warnings.warn(
    "model_lib.model_training is deprecated: the five-horizon training stack "
    "moved to model_lib.legacy. Train new models through model_lib.models.",
    DeprecationWarning,
    stacklevel=2,
)
