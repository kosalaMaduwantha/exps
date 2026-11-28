# Refactoring Plan: Multi-Model Training, Retrain & v2 Serving (rev 3)

Status: **approved for implementation** — this document is the working plan. Update it
as decisions change during implementation; keep the revision history at the bottom.

## 1. Background

The repository currently has three serving/training layers:

1. **Legacy four-model stack** — notebooks 02–06 train Prophet, XGBoost, GRU and LSTM
   models on the five-horizon grid `[5, 21, 63, 126, 252]` using
   `model_lib.model_training`, `model_lib.recipes`, `model_lib.cross_validation`,
   `model_lib.evaluation` and `model_lib.forecasting`. Notebook 07 publishes those
   bundles to `artifacts/serving/`, which `gold_api` serves to the Streamlit dashboard.
2. **Standalone LSTM experiment** — notebook 08 plus
   `model_lib/experiments/lstm_21_day.py` (1,201 lines) plus
   `scripts/run_lstm_21_day_external.py`. It already performs: chronological CV over
   five feature candidates × three seeds → selection of the best external-feature
   candidate → all-history refit → frozen ensemble (`network_seed_*.keras`,
   `preprocessing_seed_*.joblib`, `ensemble.json` manifest, frozen feature set and
   config) → `future_forecast.csv`. It predicts the **next 21 weekdays** (leads 1–21,
   cumulative log returns), a fundamentally different contract from the legacy
   five-horizon grid. It is not served by the API yet.
3. **Shared preprocessing** — notebook 01 plus `model_lib/preprocessing`. Used by
   everything; unchanged by this plan.

The 21-lead LSTM is the highest-performing model. This plan promotes it to the
primary supported path, isolates its training behind explicit pipelines, quarantines
the legacy stack, and adds a v2 serving stack that is **model-generic** so XGBoost
(or another model following the same recipe) can join later without structural change.

## 2. Goals

1. **Train & select pipeline** — cross-validate, select the best-performing
   configuration, and freeze config + model artifacts + feature set.
2. **Retrain pipeline** — when new data arrives, refit the *already selected*
   configuration. Selection is never rerun.
3. **Forecast pipeline** — future forecasting only from frozen artifacts.
4. **Legacy quarantine** — move the old training library to a legacy directory with
   explicit deprecation intent; no new models will be trained through it.
5. **v2 serving** — a second API entrypoint and second dashboard entrypoint that
   serve the new frozen models, switched via a feature flag + redeploy.
6. **Documentation standard** — every new/modified module and function carries a
   docstring; complex logic carries explanatory comments (see §9).

## 3. Non-goals

- No behavior changes to `model_lib/preprocessing` (notebook 01 remains the shared gate).
- No rewriting of legacy notebooks — they are moved, not maintained.
- No new statistical claims. All existing caveats (weekday grid, no vintages, no
  untouched-test claim, smoke mode is a wiring check only) are preserved verbatim.
- No API v1 contract/schema changes. v1 schemas and routes stay untouched.
- No automated data updates; preprocessing reruns remain manual (notebook 01).

## 4. Pipeline concepts — four distinct, model-generic pipelines

| Stage | Script | Cross-validation? | When to run |
|---|---|---|---|
| **0. Data refresh** | `python run_pipeline.py --stage preprocess` (existing CLI; notebook 01 equivalent) | — | New source data arrived: extend `data/intermediate/`, rebuild `data/processed/` (panel, features, folds, digest) |
| **1. Train & select** | `scripts/train_model.py --model lstm` | Yes — full CV, candidate selection | First training, new feature candidates, or recipe changes |
| **2. Retrain** | `scripts/retrain_model.py --model lstm` | **No** — reuses the frozen selection | New data arrived (after Stage 0), same recipe/features |
| **3. Forecast** | `scripts/forecast_model.py --model lstm` | No — frozen inference only | Scheduled / after retrain; `--publish` pushes a snapshot |

Key semantics:

- **New data always flows through Stage 0 first.** New observations are appended
  to the maintained CSVs under `data/intermediate/` (see
  `docs/intermediate_datasets.md`; the original `data/raw/` files stay untouched
  as reference), then the shared preprocessing rebuilds the panel/features with
  the same release-aware causal joins. The processed output carries a fresh `data_digest`; retrain and forecast
  always read the *latest* processed panel — they never consume a stale snapshot.
- **Retrain trains on the full updated history.** The retrain refit runs the frozen
  recipe over *all* eligible rows — previously trained history plus every new row —
  starting from a fresh network, exactly as notebook 08's refit does today. It does
  not retrain on old data alone, and it does not do incremental "new-rows-only"
  training: a fresh-network full-history refit is the established recipe here, and
  new-rows-only fitting would degrade the recurrent models (catastrophic forgetting)
  and bypass the purged epoch check. The net effect the user wants is preserved:
  after Stage 0 + Stage 2, the model has been trained on the new data.
- **Forecast always uses the latest prepared features.** The frozen bundle freezes
  *how to predict* (networks, preprocessing state, feature schema, target scaling),
  never *what the world looked like*. At inference time the forecast pipeline (and
  v2 serving) builds features from the newest processed panel, so updated external
  factors (rates, dollar, oil, risk, CPI, GPR) enter the prediction inputs. This is
  why digest validation is split into schema vs row identity (see §7/§8).
- **Selection is frozen once.** The frozen manifest stores the selected recipe
  (`model_id`, feature set, candidate identifier, seeds, training config,
  digests). Retrain loads it and refits on all history including new rows —
  no CV, no candidate comparison, no re-selection.
- **Archive on re-selection.** Every time the train pipeline publishes a new
  selection, the previously active frozen configuration — including its feature
  set config, manifest and model artifacts — is moved (not copied, not deleted)
  into the model's `archive/` directory before the `active` pointer is switched
  (see §7). Nothing is ever overwritten; every historical selection remains
  inspectable and restorable.
- **Epoch selection stays inside refit.** The cheap purged-tail epoch check is part
  of fitting, not selection, and reruns on every retrain.
- **Changing features/recipe requires an explicit Stage-1 run.** This keeps retrain
  deterministic and fast.
- **Retrain output is a new immutable version** plus an `active` pointer bump,
  and the new manifest records the fresh `data_digest` of the data it was trained
  on. Serving always reads `active`; the row-level digest drives an explicit
  staleness flag (not a hard block) while schema/config mismatches still fail
  hard — see §8.
- **Smoke mode** (`--smoke` / `GOLD_LSTM_SMOKE=1`) stays a wiring check only and
  **cannot** publish a frozen bundle or a forecast (existing guard is kept).

## 5. Target structure

```
model_lib/
  preprocessing/              # unchanged
  contracts.py                # unchanged
  artifacts/                  # unchanged (registry, serialization) — legacy serving path
  reporting/                  # unchanged (exports, plots)
  randomness.py settings.py __init__.py
  models/                     # ACTIVE stack: generic new-model pipelines
    __init__.py               # public exports + model registry
    config.py                 # FrozenTrainingConfig dataclass: model_id, recipe,
                              #   feature_columns, selected_candidate, seeds,
                              #   hyperparams, data_digest, freeze timestamp
    data.py                   # shared feature preparation, candidate sets, chronological
                              #   splits, cumulative log-return targets, sequence windows
                              #   (recipe-level; model recipes consume prepared arrays)
    frozen.py                 # generic frozen-bundle save/load under
                              #   artifacts/frozen/{model_id}/v{stamp}/ (+ active pointer),
                              #   archive-on-re-selection (§7), manifest schema,
                              #   digest staleness validation
    selection.py              # generic CV-selection driver: runs candidates × seeds ×
                              #   inner blocks for a recipe, ranks, freezes the result
    retraining.py             # retrain_from_frozen(manifest, panel, features)
                              #   → new frozen bundle; refuses when the manifest is
                              #   missing/invalid; never reopens selection
    recipes.py                # tiny registry: model_id → recipe module (plain dict,
                              #   no plugin machinery)
    lstm/                     # LSTM recipe (implementation of the recipe contract)
      training.py             #   network creation, purged epoch selection, all-history
                              #   refit, seed ensemble
      inference.py            #   seed-ensemble prediction and price reconstruction
    xgboost/                  # FUTURE slot — implements the same recipe contract
  legacy/                     # DEPRECATED stack, module-level DeprecationWarning
    __init__.py
    README.md                 # deprecation statement: no new models trained here
    model_training/           # moved as-is
    recipes/                  # moved as-is
    cross_validation/         # moved as-is
    evaluation/               # moved as-is
    forecasting/              # moved as-is (predictor, regressors, notebook)
  experiments/                # DELETED (decomposed into models/)

scripts/
  train_model.py              # Stage 1: CV → select → freeze → report
  retrain_model.py            # Stage 2: load frozen selection → refit → new frozen version
  forecast_model.py           # Stage 3: load frozen → validate freshness → forecast
                              #   (+ --publish snapshot for the dashboard)
  (run_lstm_21_day_external.py is retired — replaced by the three scripts)

notebooks/
  01_gold_common_preprocessing.ipynb    # unchanged
  07_publish_dashboard_artifacts.ipynb  # unchanged (legacy publication); gains a note
                                        #   that v2 snapshots come from forecast_model.py
  08_train_review.ipynb                 # thin: calls the train/retrain libraries for
                                        #   interactive review of results and reports
  09_forecast_review.ipynb              # thin: loads the frozen bundle, draws charts
  legacy/                               # moved: 02, 03, 04, 05, 06 (+ validation/)

tests/
  test_models_config.py test_models_data.py test_models_frozen.py
  test_models_archive.py                # re-selection archives the previous active version
  test_models_selection.py test_models_retraining.py
  test_models_lstm_recipe.py            # ported/split from test_lstm_21_day_external.py
  test_model_service.py                 # v2 service: eligibility, digest mismatch → 409
  test_gold_api_v2.py                   # fixture-based route checks (mirrors test_application.py)
  test_legacy_shims.py                  # old import paths warn and still import
gold_api/
  main.py                     # legacy app: UNTOUCHED, remains the rollback path
  main_v2.py                  # NEW entrypoint: gold_api.main_v2:app
  model_service.py            # generic FrozenModelService (NOT lstm-specific — XGBoost
                              #   will be served through the same class)
  model_routes.py             # generic v2 routes, mounted only in main_v2
gold_dashboard/
  app.py                      # legacy views: kept, deployable as-is
  app_v2.py                   # NEW entrypoint: streamlit run gold_dashboard/app_v2.py
  views/model_forecast.py     # generic forecast-path view (model selector included)
gold_contracts/
  schemas.py                  # generic v2 schemas added; v1 schemas untouched
artifacts/
  serving/                    # legacy serving store — untouched
  frozen/                     # NEW: active-stack bundles (layout in §7)
docs/
  application_architecture.md # updated ownership table
  notebook_library_mapping.md # updated
  serving_stacks.md           # NEW: flag, both entrypoints, rollout/rollback
  model_recipes.md            # NEW: how to add a model (the four recipe functions)
  refactor_lstm_pipeline_plan.md  # this file
```

## 6. Recipe contract (deliberately minimal)

A recipe is a module registered in `model_lib/models/recipes.py`
(`{"lstm": <module>, "xgboost": <module>, ...}` — a plain dict, no plugin machinery).
It implements four functions; mirrors the existing `ModelAdapter` Protocol style in
`contracts.py`, and nothing more:

1. `evaluate_candidates(panel, features, folds, config) -> SelectionResult`
   — CV evaluation across candidates/seeds/blocks (training pipeline only).
2. `fit_frozen(panel, features, frozen: FrozenTrainingConfig) -> FrozenBundle`
   — all-history refit of the frozen configuration (train + retrain pipelines).
3. `forecast(bundle, panel, features, origin) -> forecast table`
   — inference-only prediction at an observed origin (forecast pipeline + v2 serving).
4. `validate_bundle(bundle) -> None`
   — shape/digest/member checks used by serving and `frozen.py` on load.

Adding XGBoost later means implementing these four functions against the shared
`data.py`/`frozen.py`, registering the module in `recipes.py`, and adding its config
type — no changes to any other layer.

## 7. Frozen artifact layout (generic)

```
artifacts/frozen/
  {model_id}/
    v{YYYYMMDD-HHMM}/            # immutable version directory
      manifest.json              # model_id, recipe, feature_columns, selected_candidate,
                                 #   seeds, training config, schema_digest, data_digest,
                                 #   freeze timestamp, members (model-specific payload keys)
      <model files>              # e.g. network_seed_{s}.keras + preprocessing_seed_{s}.joblib
      diagnostics_*.csv          # selection/evaluation tables (as notebook 08 saves today)
      selection_report.md        # selection narrative (train pipeline only)
      future_forecast.csv        # latest forecast written by the forecast pipeline
    active                       # pointer (file) to the current immutable version
    archive/                     # superseded selections, moved here on re-selection
      v{stamp}/                  # the complete previous version directory, moved intact
                                 #   (manifest + feature set + model artifacts + diagnostics)
      archive_index.json         # append-only log of archive events
```

**Archive semantics (train pipeline re-selection):**

1. Before publishing a new selection, the train pipeline resolves the current
   `active` version (if any) and **moves** that version directory under
   `archive/` with its original `v{stamp}` name (a plain atomic directory move;
   if a name collision ever occurs, append a suffix rather than overwrite).
2. It appends one record to `archive/archive_index.json`: archive timestamp,
   archived version name, `superseded_by` (the new version), `selected_candidate`,
   `data_digest`, and the new selection's checkpoint score — enough to compare
   and reason about past selections without reopening the archives.
3. Only then is the `active` pointer switched to the new version.
4. Retrain versions are *not* archived this way (they share the same selection;
   their history lives in their own `v{stamp}` directories). Archive is reserved
   for superseded *selections*.
5. Restore path: to fall back to a previous selection, move its archived directory
   back to `artifacts/frozen/{model_id}/v{stamp}/` (or point `active` at the
   archived path) — a documented manual recovery step, recorded in
   `docs/serving_stacks.md`. Archived bundles are never touched by the pipelines.

The manifest schema is model-generic from day one; LSTM stores its three-seed member
list inside `members`, so an XGBoost manifest is the same shape with different
payload keys. Serving reads `artifacts/frozen/{model_id}/active` only.

**Two digests, two meanings (hard vs informational gate):**

- `schema_digest` — identity of the *prediction contract*: feature column list and
  order, preprocessing configuration, target scaling recipe. Validated **hard**
  by retrain, forecast and v2 serving; a mismatch means the prepared schema no
  longer matches the frozen model → hard failure (409 in serving; actionable
  error in scripts), never a silent prediction.
- `data_digest` — identity of the *data rows as of training* (the value
  `prepared_digest()` returns at freeze time). Kept for provenance and reported
  by the API as staleness (`data_updated_since_freeze: true` when the current
  prepared digest differs), but **never blocks prediction**: new observations and
  updated external factors are exactly what the forecast inputs must pick up.
  A stale `data_digest` simply signals "run Stage 2 (retrain) to fold the new
  data into the model".

## 8. v2 serving (feature flag + redeploy)

**Contract difference to respect:** legacy serves per-origin five-horizon spot/scenario
inference from `artifacts/serving/` bundles; v2 serves frozen models producing a
**lead-level path** (LSTM: 21 weekday leads, cumulative log returns). Different payload
shapes, so v2 gets its own schemas in `gold_contracts` (new `FrozenModelMetadata`,
lead-level `ForecastPoint`/`ForecastResponse`, `stack` fields). v1 schemas untouched.

**Feature flag:** `GOLD_SERVING_STACK` env var, values `legacy` (default) | `v2`.
Switching = set the env var + redeploy/restart the entrypoints. The API reports its
active stack in `/health` so the dashboard can verify alignment and refuse to start
against a mismatched stack.

### v2 API

- `GET /health` — includes `stack: "v2"`; `GET /ready` validates every active frozen
  bundle: `schema_digest` must match the prepared schema (hard gate), `data_digest`
  staleness is reported, never blocking.
- `GET /models` and `GET /models/{model_id}` — frozen manifest metadata (feature set,
  seeds, config, freeze date, training cutoff, `schema_digest`, `data_digest`,
  `data_updated_since_freeze: bool`).
- `GET /models/{model_id}/snapshots` (+ `/{snapshot_id}`) — published forecast
  snapshots, paginated like v1.
- `POST /models/{model_id}/forecast` — inference-only forecast from a requested
  observed origin (default: latest observed). Validates origin eligibility (lookback
  context, no long target gaps). Inputs are built from the **latest** processed
  panel/features, so new observations and updated external factors reach the
  prediction. **No refit is reachable from any v2 route.**
- Error contract mirrors v1 (`schema_version`, `code`, `message`; 404/409/422/503),
  with 409 meaning "frozen bundle schema/preprocessing no longer matches the
  prepared data" (schema/config drift → rerun Stage 1 or Stage 2 to refreeze).
  A stale `data_digest` is *not* an error; it is surfaced as
  `data_updated_since_freeze` on responses and in the dashboard provenance panel
  ("model has not seen N newest rows; run retrain").

### v2 dashboard

- `app_v2.py` reads `GOLD_SERVING_STACK` (or the API `/health` `stack` field).
- `views/model_forecast.py` renders the lead-level forecast path, checkpoint markers
  and provenance (freeze date, feature set, digests, and a visible
  `data_updated_since_freeze` staleness banner with a "run retrain" hint). Legacy
  views (`test_evaluation`, `spot_prediction`, `future_forecast`) are not imported
  by `app_v2`.

### Rollout / rollback

1. Deploy `main_v2` alongside legacy (separate port, e.g. 8001) for shadow validation.
2. Flip `GOLD_SERVING_STACK=v2` and switch the deployed entrypoints (API + dashboard).
3. Rollback = redeploy the legacy entrypoints with `GOLD_SERVING_STACK=legacy`.
   Legacy artifacts and notebook 07's published store are never touched.

## 9. Documentation standard (implementation requirement)

Applies to every new or moved-touched module and function:

- Every module begins with a docstring stating its single responsibility and its
  consumers (which pipeline(s) import it).
- Every public function/method carries a docstring with a one-sentence summary and,
  where non-obvious, `Args:`/`Returns:`/`Raises:` — matching the existing style in
  `model_lib` (see `gold_api/service.py` and `lstm_21_day.py` for the tone).
- Complex logic gets explanatory comments **at the decision point**, not narrating
  the obvious. Mandatory comment sites carried over from notebook 08:
  - why labels are cumulative log returns with NaN masking for missing targets
    (`data.py: build_cumulative_log_return_targets`),
  - why the three inner validation blocks must exceed the horizon
    (`config.py: FrozenTrainingConfig.__post_init__`),
  - why the purged chronological tail chooses epochs and why the final refit starts
    from a fresh network (`lstm/training.py: choose_training_epoch_count`,
    `refit_lstm_on_available_training_data`),
  - why outer scores never enter candidate ranking and how the 0.001 tie tolerance
    prefers fewer columns (`selection.py`),
  - why the digest check gates serving and retrain — and why it is split into a
    hard `schema_digest` gate and an informational `data_digest` staleness flag:
    new observations and external-factor updates must reach inference inputs
    without blocking, while schema drift must never predict silently
    (`frozen.py`, `model_service.py`),
  - why retrain refits on the full updated history from a fresh network instead
    of new-rows-only incremental fitting (`retraining.py`),
  - why the previous active version is moved to `archive/` (and why the archive
    move and index append happen *before* the `active` pointer switch — so a
    crash can never leave a selection unarchived or the pointer dangling)
    (`frozen.py: archive_active_version`),
  - why smoke mode cannot publish (`train_model.py`, `forecast_model.py`).
- No comments restating code; no commented-out code left behind.
- Docstrings/comments updated in the same change as the code they describe.

## 10. Legacy transition & deprecation markers

- Physical move into `model_lib/legacy/`; old import paths
  (`model_lib.model_training`, `model_lib.evaluation`, etc.) become **temporary
  re-export shims** that emit `DeprecationWarning`, so `gold_api/service.py`,
  notebook 07, and existing tests keep working until the cleanup step.
- `model_lib/legacy/__init__.py` emits `DeprecationWarning` on import; each
  subpackage docstring starts with:
  `Deprecated: five-horizon training stack (Prophet/XGBoost/GRU/LSTM). Do not extend;`
  `new development goes to model_lib.models.`
- `model_lib/legacy/README.md` states the intent: training new models via this stack
  is deprecated; the frozen-model pipelines in §4 are the supported path. No new
  features and no refactors beyond serving-compatibility.
- Notebooks 02–06 move to `notebooks/legacy/` (historical outputs preserved;
  README notes they are deprecated, not maintained).
- `model_lib/experiments/` is deleted after its contents are decomposed into
  `model_lib/models/`.

## 11. Verification

### Selection-preservation guarantee (mandatory, hard requirement)

The existing cross-validation selection was a time-costly operation. Its outcome —
the selected model configuration and feature set — must **never change or be
recomputed** as a result of this refactor, and downstream pipelines must **reuse**
it:

1. **Behavior-preserving decomposition.** The `lstm_21_day.py` decomposition must
   not alter any selection or refit algorithm. Validation: run the new module path
   in smoke mode against the legacy path and assert identical ranking, identical
   selected candidate, identical feature columns, and `assert_allclose`-identical
   metric tables — no retraining of the full experiment is required for this check.
2. **Existing frozen artifacts stay first-class.** The already published selection
   under `artifacts/lstm_21_day_external/` (manifest, feature set, three seed
   networks, preprocessing states) must be loadable by the new `frozen.py` loader
   — via a documented one-time migration step that **registers the existing bundle
   into `artifacts/frozen/lstm/v{stamp}/` and switches the `active` pointer,
   without any retraining or re-selection** — so Stage 2/3 and v2 serving reuse the
   costly selection immediately.
3. **Downstream reuse is enforced by test.** `retraining.py`, `forecast_model.py`
   and v2 serving may only consume the frozen manifest; tests assert the selection
   driver is never invoked outside Stage 1 (`retrain-must-not-reselect`).
4. **Parity is re-checked, not re-selected.** Any validation run that compares old
   vs new behavior uses the frozen artifacts and saved CSVs; the full CV experiment
   is never rerun to "verify" the refactor.

### Standard checks

- Unit tests stay TF-free (TensorFlow imports only inside training/inference paths,
  as today); port `test_lstm_21_day_external.py` split per new module.
- New tests: frozen-bundle `schema_digest` rejection (hard) and
  `data_digest` staleness flagging (soft), retrain-must-not-reselect (assert
  selection module is never called by `retraining.py`), retrain-uses-updated-data
  (labels extend past the previous freeze digest), shim deprecation warnings,
  v2 service and routes (fixture-based, mocked predictions), dashboard AppTest for
  `views/model_forecast.py`.
- Forecast parity check kept: reloading the frozen bundle must reproduce the
  in-memory forecast (existing `assert_allclose` guard).
- Gates before each step's completion: `python -m pytest -q`, `python -m mypy`,
  `ruff check` and `ruff format --check` (all new/moved code must be
  ruff-formatted); smoke run of all three scripts; `GOLD_VERIFY_SAVED_MODELS=1`
  pytest for the untouched legacy serving path.

## 11a. Code-quality requirements (restated, applies to all implementation)

These are not optional; every PR/step is gated on them:

- **Formatting:** all new and moved code passes `ruff format --check` and
  `ruff check` with the repository's existing configuration; line style matches
  the current `model_lib` conventions (typed signatures, `from __future__ import
  annotations`, frozen dataclasses).
- **Docstrings:** every module starts with a docstring stating its single
  responsibility and which pipelines import it; every public function/method has
  a docstring with a one-sentence summary and `Args:`/`Returns:`/`Raises:` where
  non-obvious (tone per existing `gold_api/service.py` / `lstm_21_day.py`).
- **Comments:** complex logic is explained *at the decision point* — never
  narrating the obvious. The mandatory comment sites are listed in §9 and must be
  present in the implemented code, not only in this plan.
- **No dead code:** no commented-out code, no leftover transitional shims beyond
  the ones this plan explicitly schedules, no unused imports.

## 12. Execution order (each step independently verifiable)

0. Wire the data-refresh path: confirm `run_pipeline.py --stage preprocess`
   rebuilds the full processed set (panel, features, folds, digest) from an
   extended `data/intermediate/`, and document the Stage 0 → Stage 2 → Stage 3 order
   (`docs/serving_stacks.md` gets the runbook). Existing preprocessing code is
   unchanged; this step is verification + runbook only.
1. Create `model_lib/models/` skeleton: `config.py`, `data.py`, `frozen.py`
   (including the two-digest manifest fields and the §11 one-time migration of the
   existing `artifacts/lstm_21_day_external/` selection into
   `artifacts/frozen/lstm/` — register + `active` pointer switch only, **no
   retraining**); move the
   LSTM recipe into `models/lstm/` (behavior-preserving decomposition of
   `lstm_21_day.py`); keep old `experiments.lstm_21_day` import working via a
   transitional re-export. Port/split tests, including the smoke parity check
   against the legacy path (§11 item 1). Run gates.
2. Add generic `selection.py` (driver extracted from the existing evaluation
   orchestration), `retraining.py`, `recipes.py`. Add the retrain tests: no-CV
   (selection module never called) and full-updated-history refit (labels extend
   past the previous freeze digest). Run gates.
3. Scripts: `train_model.py`, `retrain_model.py`, `forecast_model.py` (smoke flags;
   retrain/forecast refuse a missing/invalid frozen manifest or a `schema_digest`
   mismatch; both read only the latest processed panel; forecast `--publish`
   writes a snapshot via `publish_future_table`; train pipeline implements the
   §7 archive move + `archive_index.json` append before switching `active`).
   Add the archive test (previous active version lands intact under `archive/`,
   index record written, `active` switched). Retire
   `run_lstm_21_day_external.py`. Run gates + smoke runs.
4. Create `model_lib/legacy/`, move the five subpackages, install shims +
   `DeprecationWarning`s; `legacy/README.md`. Run gates + `GOLD_VERIFY_SAVED_MODELS=1`.
5. Move notebooks 02–06 → `notebooks/legacy/`; write thin notebooks 08/09.
6. v2 contracts in `gold_contracts` (generic schemas; no v1 changes).
7. `gold_api/model_service.py` + `model_routes.py` + `main_v2.py` (schema-digest
   hard gate, data-digest staleness surfacing, inference-only forecast from the
   latest processed panel); fixture tests.
8. `gold_dashboard/app_v2.py` + `views/model_forecast.py`; AppTest.
9. Docs: README, `application_architecture.md`, `notebook_library_mapping.md`, new
   `serving_stacks.md` + `model_recipes.md`; remove the transitional
   `experiments.lstm_21_day` re-export.
10. Deferred cleanup (tracked here): delete `model_lib.*` legacy import shims after
    notebook 07 / `gold_api` consumers are repointed to `model_lib.legacy.*`.

## 13. Revision history

- rev 1 — Initial plan: slim `model_lib.lstm` library, two pipelines, legacy move.
- rev 2 — Added v2 API/dashboard with `GOLD_SERVING_STACK` feature flag + redeploy;
  tightened `model_lib` separation and deprecation markers.
- rev 3 — Generalized to multi-model (`model_lib/models/` + recipe contract +
  `recipes.py` registry; serving renamed `model_service.py`); added the dedicated
  no-CV retrain pipeline (`retraining.py` + `scripts/retrain_model.py`); documented
  the module/function documentation standard.
- rev 4 — Added archive-on-re-selection: when the train pipeline publishes a new
  selection, the previously active frozen config/feature set/artifacts are moved
  to `artifacts/frozen/{model_id}/archive/` with an append-only
  `archive_index.json`; documented restore path.
- rev 5 — Added the data-refresh stage (Stage 0: extend `data/raw/` → rerun
  preprocessing → fresh digest) feeding retrain and forecast; retrain confirmed to
  refit on the full updated history; forecast/v2 serving always build inputs from
  the latest processed features so new external factors reach prediction; digest
  check split into a hard `schema_digest` gate and an informational
  `data_digest` staleness flag.
- rev 6 — Added the §11 selection-preservation guarantee: the existing costly CV
  selection (model config + feature set) must never change or be recomputed by the
  refactor; downstream pipelines must reuse it; documented one-time migration of
  the existing published bundle into `artifacts/frozen/lstm/` without retraining;
  added §11a code-quality gates (`ruff format --check`, docstrings, decision-point
  comments).
- rev 7 — Implementation completed and validated (§14 records the as-built
  structure and the deliberate deviations from the earlier sketches).

## 14. Implementation status (as built)

All steps of §12 are implemented; `python -m pytest -q` shows no new failures
(the two pre-existing baseline failures are environmental and unrelated),
`ruff check` passes on all packages, and `mypy` reports only the three
pre-existing errors in `model_lib/artifacts/serialization.py`.

As-built structure (deviations from earlier sketches are deliberate and listed
below):

- `model_lib/models/`: `config.py`, `data.py`, `selection.py` (generic driver +
  `RecipeHooks`), `frozen.py` (manifest/active/archive/migration),
  `publishing.py` (generic, recipe-parameterized), `retraining.py`,
  `recipes.py`, `snapshots.py` (v2 snapshot store), `lstm/`
  (`training.py`, `inference.py`, `validation.py`), plus a registry-bound LSTM
  `ModelRecipe`.
- `model_lib/legacy/`: the five moved subpackages with internal imports
  repointed; shims at the five historical import paths warn via
  `DeprecationWarning` and alias their submodules.
- `scripts/train_model.py` (`--smoke`), `scripts/retrain_model.py` (`--smoke`
  wiring check, no publication), `scripts/forecast_model.py` (`--publish` v2
  snapshot; also writes a `latest/` convenience copy).
- `gold_contracts/v2.py` (new file; v1 schemas untouched);
  `gold_api/model_service.py`, `model_routes.py`, `main_v2.py`;
  `gold_dashboard/app_v2.py`, `api_client_v2.py`, `charts_v2.py`,
  `views/model_forecast.py`.
- Notebooks: 02–06, 08 (historical) and `validation/` moved to
  `notebooks/legacy/`; thin `08_train_review.ipynb` / `09_forecast_review.ipynb`
  added.
- The existing published selection was migrated: `artifacts/frozen/lstm/v*/`
  holds the intact copy with the generic manifest, `active` points at it, and
  `scripts/forecast_model.py` reproduced the saved forecast to float parity.

Deliberate deviations from the sketches:

1. **Publishing is generic**: `model_lib/models/publishing.py` takes the recipe
   as a parameter (the LSTM-specific module was dissolved), so Stage-1
   publication is recipe-agnostic from day one.
2. **`model_lib/models/snapshots.py`** replaces the planned reuse of
   `publish_future_table`: that helper is bound to v1 five-horizon metadata,
   while v2 snapshots are lead-level; the new store keeps the same immutability
   philosophy (atomic no-overwrite writes, registry with an active pointer).
3. **`training_cutoff` was added to the manifest** so v2 metadata can expose it;
   migration fills it from the legacy `experiment.json` forecast origin.
4. **`model_lib/legacy/__init__.py` emits no warning**: active modules
   (`preprocessing`) import legacy paths directly to avoid deprecation-warning
   spam on every import; the five historical import-path shims warn instead.
   `model_lib/legacy/README.md` documents the policy.
5. **The historical notebook 08 also moved to `notebooks/legacy/`** — the active
   review notebooks are the thin `08_train_review.ipynb` /
   `09_forecast_review.ipynb`.
6. **`switch_active` takes `archive_previous`**: retrain versions stay in place
   (§7); only selection changes archive.
7. **`scripts/migrate_selection.py` was not created**: the migration ran once
   via `frozen.migrate_published_selection` (covered by tests); re-running it is
   a documented one-liner in `docs/serving_stacks.md`.
