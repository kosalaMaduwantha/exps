# Deprecated training stack (`model_lib.legacy`)

This subpackage holds the retired five-horizon training stack
(``model_lib.legacy.model_training``, ``recipes``, ``cross_validation``,
``evaluation``, ``forecasting``), moved verbatim from ``model_lib`` during the
LSTM-first refactor.

## Intent

- **No new models will be trained through this stack.** The supported path is
  the frozen-model pipeline: ``model_lib.models`` plus
  ``scripts/train_model.py`` / ``retrain_model.py`` / ``forecast_model.py``.
- **No new features and no refactors** beyond what serving compatibility
  requires. Bug fixes here are limited to keeping the currently published
  bundles loadable and the API/dashboards serving them unchanged.
- The historical notebooks 02–06 (moved to ``notebooks/legacy/``) remain the
  documentation of how these models were trained; their outputs are preserved,
  not relabeled as new validation.

## Temporary import shims

The historical import paths (``model_lib.model_training``,
``model_lib.cross_validation``, ``model_lib.evaluation``,
``model_lib.forecasting``, ``model_lib.recipes``) are thin shims that re-export
from here and emit a ``DeprecationWarning``. They exist so ``gold_api`` and
notebook 07 keep working during the transition; they are deleted in the
deferred cleanup (``docs/refactor_lstm_pipeline_plan.md`` §12 step 10).

Active library code (``model_lib.preprocessing``) imports from
``model_lib.legacy`` directly to avoid deprecation-warning spam on every import.
