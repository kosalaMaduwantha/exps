# Incremental data updates: predict with new data, retrain when wanted

Status: brainstorm / feasibility review. No code changes are proposed here beyond
the optional items listed at the end.

## The scenario

1. Append newly observed rows to `data/intermediate/` (gold and the macro series)
   instead of rebuilding from the original workbooks.
2. Rebuild the panel and features, then forecast the next 21 business days from
   the new latest origin **without retraining**.
3. When enough new data has accumulated, optionally fold it into a new training
   run and publish a new frozen version.

## Verdict

| Goal | Achievable today? | Notes |
|---|---|---|
| Append rows to intermediate CSVs | Yes | Strict readers validate format; duplicates/weekends are rejected where documented. |
| Use new data for a fresh forecast with the existing model | **Yes** | The frozen/v2 stack treats a changed `data_digest` as a **staleness flag**, not a block. `scripts/forecast_model.py` predicts from the latest observed gold row. |
| Publish that forecast for the dashboard | Yes | `--publish` writes an immutable v2 snapshot. |
| Retrain on the extended history | Yes | `scripts/retrain_model.py` refits the frozen selection through the latest observed row and publishes a new version. |
| Zero-touch updates (no config edit) | No, not yet | `date_end` in `config.json` is a manual gate; forgetting it silently ignores appended rows. |
| Zero-downtime rebuild while the API is serving | Partly | Preprocessing writes `data/processed` in place; concurrent reads can briefly fail the freshness check. |

## What happens mechanically when data changes

1. Editing any of the nine files changes its hash. `load_prepared()` then raises
   `Intermediate data changed: <file>` until preprocessing is rerun. This is the
   intended guard: you cannot train or predict from a stale panel by accident.
2. `preprocess()` re-reads the nine files, validates them, and rebuilds
   `panel.csv`, `features.csv`, folds, audit and `source_manifest.csv`.
3. The panel still ends at `date_end` from `config.json`. **Rows appended after
   `date_end` are ignored by the panel even after preprocessing.**
4. `prepared_digest` changes. The active frozen bundle's stored digest no longer
   matches, so the API reports `data_updated_since_freeze = true`.
5. `scripts/forecast_model.py --model lstm` reads the new panel, picks the latest
   finite `panel.y` as the origin, and produces a 21-lead path. Retraining is not
   required.
6. `scripts/retrain_model.py --model lstm` refits the frozen feature set,
   hyperparameters and seeds on all observed history, stamps the new digest, and
   moves the `latest` pointer. That is the point where the model itself learns
   the new rows.

Important distinction between the two API stacks:

- `gold_api/app_latest.py` → `FrozenModelService` (current dashboard). A stale
  data digest is reported (`data_updated_since_freeze`), **not** a hard failure.
- `gold_api/app_legacy.py` → `ForecastService` (v1). It hard-fails when the
  prepared digest differs from the bundle's stored digest. The legacy service
  would therefore block prediction on new data until retraining or a deliberate
  override.

## Workflow A — append data and forecast (no retraining)

```bash
# 1. Back up the current inputs (data/ is git-ignored)
cp -a data/intermediate data/intermediate_backup_$(date +%F)

# 2. Append new rows by hand (see the per-file checklist below)

# 3. Set date_end to the last date you want the panel to cover
#    (normally the latest observed gold date, or today if gold is already in)
$EDITOR config.json

# 4. Rebuild the panel and features
python run_pipeline.py --stage preprocess

# 5. Forecast from the latest observed origin with the existing model
python scripts/forecast_model.py --model lstm --publish
```

Expected: the CLI prints the new origin and `data_updated_since_freeze: true`.
The dashboard will show the new path and the staleness notice.

## Workflow B — append data and retrain

Do steps 1–4 above, then:

```bash
python scripts/retrain_model.py --model lstm
python scripts/forecast_model.py --model lstm --publish
```

- The new version's `data_digest` matches the rebuilt data, so
  `data_updated_since_freeze` becomes `false`.
- The previous retrain version stays on disk but is no longer active.
- Use `scripts/train_model.py --model lstm` instead only if you want a fresh
  cross-validation and feature/hyperparameter selection; that is the expensive
  path and is not needed for routine data updates.

## Per-file append checklist

| File | Append rule | Gotchas |
|---|---|---|
| `gold.csv` | One row per new workbook row; `source_row` unique and increasing | If a date already exists, **edit the existing row** instead of appending a duplicate. Conflicting duplicate prices quarantine *all* copies for that date. Weekend rows are quarantined, not used as targets. `date_a_raw`/`date_b_raw` must be non-blank whenever the parsed date is present. |
| `brent.csv`, `wti.csv`, `brent_spot.csv`, `yield10.csv` | Trading days only, unique dates | Weekend rows are rejected. Appending a duplicate date is an error — edit the existing row if a close was revised. |
| `dxy.csv` | One row per month, month-start label (`YYYY-MM-01`), contiguous months | Include the in-progress month; the loader drops the month containing `date_end`. Revising a candle means editing the row, not appending. |
| `fedfunds.csv` | One row per month, month-start label, contiguous months | Monthly revisions mean editing the row. |
| `cpi.csv` | One row per month, month-start label, contiguous months | A blank value is allowed for a missing release (2025-10 currently). Add the row as soon as the month exists and fill the value when published, or leave it blank. |
| `gpr.csv` | Calendar-daily; **include weekends and holidays** | Do not prune weekends; the 7-day rolling means depend on them. Dates must be sorted ascending. |

After any update, rerun `python run_pipeline.py --stage preprocess` before
training or predicting. Running `load_prepared()` with edited files but without
preprocessing raises the freshness error by design.

## What `date_end` really controls

- The weekday calendar ends at `date_end`; appended rows beyond it are invisible.
- A price observed on day `d` is assumed available on `d + 1` business day. If
  `date_end` is today and today's close was just appended, the newest origin may
  still be yesterday.
- DXY drops the month containing `date_end`; setting `date_end` a few days into
  the next month is what makes the previous monthly candle usable.
- If `date_end` is ahead of the last gold observation, the panel has trailing
  missing targets, which is fine: the forecast origin is the last observed price.
- Changing `date_end` changes the config snapshot, so preprocessing must be
  rerun; this is expected.

## Gaps and risks (ranked)

1. **Silent ignore when `date_end` is not bumped.** The files change and
   preprocessing succeeds, but the panel keeps its old end date. The manifest's
   `max_date` reveals it, but nothing fails. A clear guard (error or warning)
   when an intermediate file extends beyond `date_end` would remove this trap.
2. **Gold duplicate edits destroy a date.** Appending a corrected row for an
   existing gold date creates a conflicting duplicate, and the cleaning rules
   quarantine both copies. The operating rule is "edit, don't append" for any
   date already present.
3. **Live-service rebuild is not atomic.** `preprocess()` writes panel/features/
   manifest in place. A request that lands mid-rebuild can see a mixed state and
   return a transient "stale/unavailable" error. Options: stop the API during
   rebuild, or publish `data/processed` atomically (write to a temp directory,
   then swap).
4. **Legacy v1 API blocks on new data.** If any consumer still talks to
   `app_legacy`, new-data inference is blocked until retraining. Confirm which
   app is deployed; the current dashboard uses the v2 client.
5. **Reproducibility of a published forecast.** The snapshot stores the data
   digest but not the CSV contents. `data/` is git-ignored, so keep dated
   snapshots/backups of `data/intermediate` if you need to reproduce an old
   prediction exactly.
6. **Staleness of macro inputs.** If CPI/DXY/Fed are not updated, their age
   columns grow until the configured maximum (65/75/80 days), then the features
   become missing. The model has missingness indicators, but forecasts degrade.
7. **Revised source history.** Macro series are often revised. Because duplicates
   are rejected (or, for gold, quarantined), revisions must overwrite the
   existing row. Consider keeping a revision note or a parallel audit rather than
   silently editing values.

## Optional changes that would make this smoother

These are proposals, not implemented:

1. **`date_end` guard**: after reading the intermediate files, compare
   `date_end` with each file's latest observation. Warn or fail with the exact
   file/date when data exists beyond the configured end.
2. **`date_end: "latest"` or a small CLI helper**: let `preprocess` derive the end
   date from the last gold observation, or add
   `python scripts/append_data.py --date-end 2026-11-02` to update the config and
   rebuild in one step.
3. **Atomic processed publish**: write the processed set to
   `data/processed.tmp`, validate, then swap the directory. This makes live
   refreshes safe.
4. **Update validator**: a command that checks new rows before preprocessing
   (unique dates, no weekend market rows, month-start labels, gold `source_row`
   continuity, `date_a_raw`/`date_b_raw` consistency) and prints exactly which
   rows would be rejected.
5. **Freshness report**: reuse the manifest's `min_date`/`max_date`/`rows` to
   print per-series lag relative to `date_end`, so stale macro inputs are visible
   before a forecast.
6. **Snapshot the intermediate inputs** per forecast/publish (dated copy plus
   checksums) so old predictions remain reproducible.
7. **Decide the v1 API's fate**, or add an explicit "allow stale data" override
   to it if anyone still uses it.

## Validation plan for the workflow

- Append one synthetic gold row, bump `date_end`, rerun preprocessing: the
  forecast origin moves to the new row; the digest changes; v2 `predict` works
  and reports stale.
- Append a duplicate date to a market file: preprocessing fails with a clear
  error.
- Append a weekend row to `yield10.csv`: rejected.
- Append a new CPI month without a value: accepted; `cpi_yoy`/`cpi_mom` reflect
  the missing month without inventing data.
- Add data beyond `date_end` without changing the config: currently ignored
  (this is the case the optional guard should catch).
- Retrain after an append: new version stamps the new digest;
  `data_updated_since_freeze` becomes false.
- Run a request loop while rebuilding: observe whether the in-place write causes
  transient failures (motivates the atomic-publish change).

## Open questions

- Which API is actually deployed: `app_latest` (frozen/v2) or `app_legacy` (v1)?
- Update cadence: daily gold, monthly DXY/Fed/CPI, daily GPR?
- Should `date_end` be manual, derived from the latest gold row, or set by a
  command?
- Is forecasting from a frozen model with `data_updated_since_freeze = true`
  acceptable for day-to-day use, with retraining on a fixed schedule (weekly,
  monthly, or after N new rows)?
- Do you need exact reproduction of past forecasts (then input snapshots are
  required), or is the digest record sufficient?
- Should revisions to historical values be allowed silently, or tracked in a
  revision log?
