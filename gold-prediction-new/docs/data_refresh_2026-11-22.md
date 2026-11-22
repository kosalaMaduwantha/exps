# Data refresh — 22 November 2026

Status: applied. New origin **2026-11-20**, retrained LSTM, published v2 snapshot.

## Cutoffs

| File | Before | After | Rows added |
|---|---|---|---|
| `gold.csv` | 2026-10-26 | **2026-11-20** | 19 |
| `yield10.csv` | 2026-10-28 | **2026-11-20** | 16 |
| `dxy.csv` | 2026-10-01 (partial 102.10) | **2026-10-01 (close 101.88)** | 0 (revised) |
| `fedfunds.csv` | 2026-09-01 | **2026-10-01 (3.88)** | 1 |
| `cpi.csv` | 2026-09-01 | **2026-10-01 (337.476)** | 1 |
| `brent.csv` | 2026-10-28 | **2026-11-20** | 17 + 8 backfilled |
| `wti.csv` | 2026-10-28 | **2026-11-20** | 17 + 8 backfilled |
| `brent_spot.csv` | 2026-10-20 | **2026-11-17** | 20 |
| `gpr.csv` | 2026-10-26 | **2026-11-16** | 21 + 29 revised |

`config.json` → `date_end: 2026-11-20`.

## Sources and compatibility

| Series | Source | Overlap check |
|---|---|---|
| Gold | Yahoo `GC=F` (COMEX Dec-26), adjusted by the last observed spot basis | basis on 2026-10-26 = **+22.60 USD**; 103 common dates |
| Yield10 | US Treasury daily 10-year par yield | 207 common, max diff **4.8 bp**, 202 differing |
| Fed funds | NY Fed EFFR daily → complete-month averages | exact on Aug/Sep; Oct 3.88 |
| CPI | BLS public API `CUSR0000SA0` | exact on 32 common months; Oct 337.476 |
| Brent spot | EIA `RBRTEd.xls` (the original source) | exact on all 9,112 common rows |
| Brent / WTI | Yahoo `BZ=F` / `CL=F` front-month | max diff 0.30 / 0.15 at the boundary |
| DXY | Yahoo `DX-Y.NYB` month-end closes | Aug 99.43, Sep 101.45 exact; corrected Jul and Oct |
| GPR | Official Caldara–Iacoviello daily workbook | 29 revised days, 21 new days |

## Decisions recorded

1. **Gold is futures-adjusted, not true Kitco spot.** `GC=F` is the Dec-26 COMEX
   contract. The append subtracts the 22.60 USD basis observed on the last common
   day (2026-10-26), so the series continues on the Kitco scale. The futures/spot
   basis varies by roughly ±0.6%; replace these rows if a Kitco export becomes
   available.
2. **Yield10 is a documented splice.** The investing.com series and the official
   Treasury 10-year yield differ by up to 4.8 bp. Appended values are Treasury raw
   values.
3. **Brent/WTI are front-month proxies.** The 2026-10-19…10-27 gap was backfilled
   and 10-29…11-20 appended from Yahoo futures. Existing rows were kept, so a
   ≤0.30% convention difference remains at 2026-10-28.
4. **DXY corrected two partial months.** July 99.91 → 99.80 and October
   102.10 → 101.88 (true month-end closes). November is not appended because it
   is incomplete.
5. **GPR revisions were accepted.** The 29 overlapping days whose values changed
   in the official file were updated; the index is revised routinely.
6. **Retraining was performed**, because the refresh includes a large market move
   and leaves otherwise a permanently stale frozen bundle.

## Outputs

- `preprocess`: panel 3,077 rows, 2,665 observed targets (was 3,058 / 2,646).
- Forecast origin **2026-11-20**, origin price **3,492.8**, 21 leads through
  **2026-12-21**.
- Retrained frozen version: `artifacts/frozen/lstm/v20261122-151441`,
  training cutoff 2026-11-20.
- Active v2 snapshot: `v20261122-151441-20261120`;
  `artifacts/serving_v2/registry.json` points to it.
- `data_updated_since_freeze = false`.
- Notebooks 01 and 09 re-executed with the new data.

## Caveats

- Scikit-learn in this environment is 1.9.1 while the previous bundle was saved
  with 1.8.0. The retrained bundle is saved with the current environment; loading
  the older version still emits a warning.
- `cpi_yoy` at the new origin still comes from 2026-09 because the 2025-10 CPI
  value is genuinely missing, so the 12-month change for 2026-10 is undefined.
  `cpi_mom` uses the new October level.
- `date_end` is manual. The next refresh must bump it again; a guard in
  `preprocess` would prevent silently ignoring appended rows.
- The intermediate CSVs remain git-ignored. The pre-refresh snapshot is at
  `data/intermediate_backup_2026-11-22_151207/`.

## Reproduce / re-run

```bash
python scripts/refresh_intermediate.py            # preview
python scripts/refresh_intermediate.py --apply    # write + rebuild
python scripts/retrain_model.py --model lstm
python scripts/forecast_model.py --model lstm --publish
```

The refresh script fetches public endpoints only; it is a maintenance tool and
is not part of the runtime preprocessing path.

## Rollback

1. Restore `data/intermediate` and `config.json` from the backup directory.
2. Re-run `python run_pipeline.py --stage preprocess`.
3. Re-publish the previous bundle if needed: the old version remains at
   `artifacts/frozen/lstm/v20261119-191631`; move `artifacts/frozen/lstm/active`
   back to it and restore the previous snapshot in `artifacts/serving_v2/registry.json`.
