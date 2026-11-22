# Model recipes: how a model joins the frozen pipelines

A recipe is one module registered in `model_lib/models/recipes.py`
(`REGISTRY`, a plain dict — no plugin machinery). It implements four contract
functions plus identity. Adding a model (e.g. XGBoost on the same 21-lead
cumulative-return recipe) touches nothing else.

## The contract (`ModelRecipe`)

| Member | Signature | Used by |
|---|---|---|
| `model_id` | `str` | registry lookup, artifact path, API routes |
| `recipe_name` | `str` | manifest identity + retrain compatibility check |
| `evaluate` | `(panel, features, folds, config, progress) -> EvaluationResult` | training pipeline **only** (Stage 1) |
| `fit_frozen` | `(features, prices, columns, cutoff, seed, config) -> bundle` | Stage 1 refit and Stage 2 retrain |
| `predict_log_returns` | `(bundle, features, origins, config) -> Array` | selection, parity, v2 inference |
| `forecast_future` | `(bundles, panel, features, config) -> DataFrame` | Stage 3 and v2 serving |
| `measure_importance` | `(bundles, ...) -> DataFrame` | diagnostic only, never a selection gate |
| `validate_bundle` | `(bundles, frozen_config) -> None` | serving/load hard gate |

## Rules

1. **Selection happens once.** `evaluate` runs only from
   `scripts/train_model.py`. Retrain (`model_lib.models.retraining`) reuses the
   frozen manifest and never imports the selection driver; this is enforced by
   `tests/test_models_retraining.py`.
2. **Frozen artifacts are immutable.** Save via
   `model_lib.models.frozen.save_ensemble`; switch the pointer with
   `switch_active` (training pipeline archives the previous selection; retrain
   does not).
3. **Inference reads the latest prepared features.** The frozen bundle freezes
   *how to predict*, never the data; a stale `data_digest` is informational,
   a `schema_digest` mismatch is fatal.
4. **Smoke mode publishes nothing.** `config.smoke=True` blocks every
   publication path.

## Steps to add a model

1. Create `model_lib/models/<model_id>/` implementing the contract against the
   shared `data.py`/`frozen.py` helpers.
2. Register a `ModelRecipe` in `model_lib/models/recipes.py`.
3. Port behavioral tests (boundaries, parity, frozen save/load).
4. `scripts/*_model.py --model <model_id>` and the v2 API/dashboard pick it up
   through the registry — no route or view changes.
