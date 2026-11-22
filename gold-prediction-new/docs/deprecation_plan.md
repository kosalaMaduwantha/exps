# Deprecation and archive plan

Status: planning. Phase 1 (model-outcome comparison) is analyzed and ready to
execute. Later phases are listed as a backlog only.

## Policy

"Deprecate" means **retire from the active tree and archive**, not delete:

- Code, notebooks and documentation that are retired move to `archive/<area>/`
  and are no longer importable or generated.
- Generated outputs move to `artifacts/_archive_deprecated/<area>/`. The
  `artifacts/` directory is git-ignored, so these remain local; code/config/docs
  in `archive/` are committed.
- Each archived area gets a `README.md` stating why it was retired, where it
  came from, and how to restore it.
- Nothing is deleted until the archived copy is verified and the test suite
  passes.
- Runtime code must never import from `archive/`.

Proposed layout:

```
archive/
  README.md
  comparison/
    README.md
    code/
      comparison.py
      plots_comparison.py
      build_notebook_06.py
    notebooks/
      06_gold_model_comparison.ipynb
      SMOKE_06_gold_model_comparison.ipynb
artifacts/_archive_deprecated/
  comparison/                     (git-ignored)
```

---

# Phase 1 — model-outcome comparison

## 1. What is being retired

The comparison feature reads each model's saved `cv_predictions.csv` /
`holdout_predictions.csv`, intersects their common observed targets, computes
error metrics (plus persistence and trailing-drift baselines), writes summary
tables, and renders comparison plots. It never trains or serves.

It is a development reporting aid layered on the retired five-horizon notebook
stack. The current path (frozen LSTM + API/dashboard) does not use it.

## 2. Inventory

### Code to move

| File | Contents | Move to |
|---|---|---|
| `model_lib/legacy/evaluation/comparison.py` | `compare_results()` — globs `artifacts/*/{stage}_predictions.csv`, computes common-target metrics, writes `artifacts/comparison/*.csv` | `archive/comparison/code/comparison.py` |
| `model_lib/reporting/plots.py` (partial) | `plot_comparison_actual_and_forecasts`, `plot_comparison_by_fold`, `plot_comparison_scatter`, `plot_comparison_error_ranking`, and `_mean_by_target_date` (used only by these four) | `archive/comparison/code/plots_comparison.py` |
| `build_notebooks.py` (partial) | The `save('06_gold_model_comparison.ipynb', [...])` block (currently around lines 335–411) | `archive/comparison/code/build_notebook_06.py` |

### Code that must be edited (imports would otherwise break)

| File | Change | Why it is mandatory |
|---|---|---|
| `run_pipeline.py` | Remove `compare` from `--stage` choices and the `model_lib.evaluation.comparison` import | The CLI stage is the only production-style entry point |
| `model_lib/legacy/model_training/__init__.py` | Remove `from model_lib.legacy.evaluation.comparison import compare_results` | This package is imported by the `model_lib.model_training` shim and by `test_pipeline.py`; a moved module would raise `ModuleNotFoundError` on import |
| `model_lib/model_training/__init__.py` | Remove `compare_results` from the re-export list | Same shim chain |
| `model_lib/evaluation/__init__.py` | Remove `"comparison"` from the alias loop `("comparison", "diagnostics", "holdout", "metrics")` | The shim eagerly imports every aliased module at package import |
| `build_notebooks.py` | Delete the notebook-06 block; update the final "Created six notebooks" message | Otherwise `python build_notebooks.py` recreates a notebook that imports removed functions |
| `model_lib/reporting/plots.py` | Delete the four comparison functions and `_mean_by_target_date` after moving them | Avoid dead code and broken imports in the active module |

### Notebooks to move

| Source | Destination |
|---|---|
| `notebooks/legacy/06_gold_model_comparison.ipynb` | `archive/comparison/notebooks/06_gold_model_comparison.ipynb` |
| `notebooks/legacy/validation/SMOKE_06_gold_model_comparison.ipynb` | `archive/comparison/notebooks/SMOKE_06_gold_model_comparison.ipynb` |

Note: `notebooks/06_gold_model_comparison.ipynb` at the root does not currently
exist, but `build_notebooks.py` would recreate it until the generator block is
removed.

### Artifacts to move

| Source | Destination |
|---|---|
| `artifacts/comparison/` (13 files: 5 CSVs, 8 PNGs under `plots/`) | `artifacts/_archive_deprecated/comparison/` |

Already archived and left untouched:

- `artifacts/_archive_1_5_20/comparison/`
- `artifacts/_archive_1_5_21/comparison/`

`artifacts/comparison/future_forecasts.csv` is a legacy combined table. No code
reads it; it is referenced only by `README.md` and `VALIDATION.md`.

### Documentation to update

| File | Change |
|---|---|
| `README.md` | Remove notebook 06 from the run order; remove the `--stage compare` example; remove the `artifacts/comparison/future_forecasts.csv` bullet; add a short "Retired: model comparison → `archive/comparison/`" note |
| `docs/notebook_library_mapping.md` | Remove the six notebook-06 mapping rows (they describe removed code) |
| `VALIDATION.md` | Add a dated note that the comparison artifact was retired; do not rewrite the historical run record |
| `implementation_plan_application.md` | Leave as historical planning material |

### Tests

No current test imports `compare_results` or the comparison plots. Add
`tests/test_deprecations.py` with:

- `importlib.util.find_spec("model_lib.legacy.evaluation.comparison") is None`
- `from model_lib.evaluation import comparison` raises `ImportError`
- `model_lib.model_training` imports successfully and has no `compare_results`
- `run_pipeline.py --stage compare` exits non-zero (argparse rejects the choice)
- `archive/comparison/README.md` exists (archive completeness)

## 3. Dependency graph

```
run_pipeline.py --stage compare
  └─ model_lib.evaluation  (shim, eager alias loop)
       └─ model_lib.legacy.evaluation.comparison.compare_results

model_lib.model_training  (shim)
  └─ model_lib.legacy.model_training.__init__
       └─ model_lib.legacy.evaluation.comparison.compare_results

build_notebooks.py  (generated notebook 06 code)
  ├─ from model_lib.model_training import compare_results
  └─ from model_lib.reporting.plots import plot_comparison_*
       └─ writes artifacts/comparison/
```

There is **no** path from `model_lib.models`, `model_lib.preprocessing`,
`gold_api`, `gold_dashboard`, `scripts/train_model.py`,
`scripts/retrain_model.py` or `scripts/forecast_model.py` to `compare_results`.

## 4. Impact analysis

| Area | Impact | Notes |
|---|---|---|
| Runtime preprocessing | None | No import of comparison |
| Frozen training/retraining/forecasting | None | Uses `model_lib.models.*` summaries, not `compare_results` |
| API v1/v2 and dashboard | None | No import and no read of `artifacts/comparison` |
| `pytest` | **Breaks if imports are not edited** | `test_pipeline.py` imports `model_lib.model_training`, which imports the legacy package |
| Notebook generation | **Breaks if the generator block is not removed** | A regenerated notebook 06 would import removed symbols |
| `run_pipeline.py --stage preprocess` | None | Does not touch comparison |
| `run_pipeline.py --stage compare` | Removed | Document the replacement: use the archived notebook or `git` history |
| Existing artifacts | None | `artifacts/comparison` is not read by code |
| CI | None | `.gitlab-ci.yml` is Auto-DevOps with no repo-specific comparison job |

The only true coupling is the **import chain through the legacy packages**.
That is why removing the three `__init__` imports is a required part of the
move rather than an optional cleanup.

## 5. Execution steps

1. Create `archive/comparison/{code,notebooks}/` and `archive/comparison/README.md`.
2. Copy (not move) `model_lib/legacy/evaluation/comparison.py` and the four plot
   functions plus `_mean_by_target_date` into the archive; copy the notebook-06
   generator block into `archive/comparison/code/build_notebook_06.py`.
3. Edit the three `__init__.py` files and `run_pipeline.py` to remove imports and
   the `compare` stage.
4. Remove the four plotting functions and `_mean_by_target_date` from
   `model_lib/reporting/plots.py`.
5. Remove the notebook-06 block from `build_notebooks.py`; update the final
   print message.
6. Move the two notebooks and `artifacts/comparison/` to their archive paths.
7. Update `README.md`, `docs/notebook_library_mapping.md`, and add the note to
   `VALIDATION.md`.
8. Add `tests/test_deprecations.py`.
9. Run the verification checklist below.

## 6. Verification

```bash
# no active references remain
grep -rn "compare_results\|plot_comparison_\|artifacts/comparison" \
  --include=*.py --include=*.ipynb --include=*.md . \
  | grep -v "^./archive/" | grep -v "_archive_1_5"

# imports still work
python -c "import model_lib.preprocessing, model_lib.models, model_lib.model_training"
python -c "import model_lib.evaluation"
python -c "from model_lib.reporting import plots"

# CLI no longer accepts the stage
python run_pipeline.py --stage compare   # must fail with argparse error
python run_pipeline.py --stage preprocess

# generator must not recreate notebook 06
BUILD_NOTEBOOKS_ONLY=01 python build_notebooks.py
test ! -f notebooks/06_gold_model_comparison.ipynb

# tests
python -m pytest -q
```

Expected: the two known environment failures remain (Prophet not installed and
the Streamlit navigation test); no new failures.

Also confirm the archive is complete:

```bash
test -f archive/comparison/README.md
test -f archive/comparison/code/comparison.py
test -f archive/comparison/notebooks/06_gold_model_comparison.ipynb
test -d artifacts/_archive_deprecated/comparison
```

## 7. Rollback

1. Move `artifacts/_archive_deprecated/comparison` back to `artifacts/comparison`.
2. Move the archived notebooks back.
3. Restore the four plot functions and `_mean_by_target_date` into
   `model_lib/reporting/plots.py`.
4. Restore `comparison.py` and the three `__init__` imports.
5. Restore the `compare` stage in `run_pipeline.py` and the notebook-06 block in
   `build_notebooks.py`.
6. `git checkout -- README.md docs/notebook_library_mapping.md VALIDATION.md`.

Keeping the archived files complete makes rollback a pure file operation.

## 8. Decisions needed

1. Archive root: `archive/` (proposed) or `docs/archive/`?
2. `run_pipeline.py --stage compare`: remove entirely, or keep a stub that exits
   with "comparison moved to archive/comparison"?
3. Remove the four plotting functions from `model_lib/reporting/plots.py`
   (proposed), or leave them as dead code?
4. Move the legacy SMOKE notebook too (proposed), or leave it under
   `notebooks/legacy/validation/`?
5. Treat `VALIDATION.md` as a historical record (proposed: annotate only) or
   rewrite its comparison line?

---

# Backlog — later deprecation phases (not analyzed yet)

Candidate areas, in rough order of value:

1. **v1 serving stack**: `artifacts/serving/`, `gold_api/app_legacy.py`,
   `gold_api/service.py`, `model_lib/artifacts/serialization.py`,
   `model_lib/reporting/exports.py`, v1 dashboard views.
2. **Legacy per-model experiment outputs**: `artifacts/prophet`, `xgboost`,
   `gru`, `lstm`, `artifacts/notebook_backups`, and the notebooks that produce
   them.
3. **Five-horizon training stack**: `model_lib/legacy/*`, the
   `model_lib.model_training` / `model_lib.evaluation` / `model_lib.forecasting`
   shims, and their tests.
4. **21-lead experiment scripts**: `scripts/run_lstm_21_day_external.py`,
   `model_lib/experiments/lstm_21_day.py`, `artifacts/lstm_21_day*`.
5. **Archived outputs consolidation**: move `_archive_1_5_20`,
   `_archive_1_5_21` and `data/_archive_processed_1_5_21` under one documented
   archive location.

Each phase should follow the same pattern: inventory, dependency graph, impact,
move plan, verification, rollback.
