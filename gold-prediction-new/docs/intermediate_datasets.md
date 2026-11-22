# Intermediate datasets

`data/intermediate/` holds the nine CSV files that preprocessing now reads at
runtime. The original workbooks and CSVs in `data/raw/` are retained as reference
material only; no runtime code parses them. The files are maintained by hand and
are **not committed to git** (`data/` is ignored). Their schemas are enforced by
`model_lib/preprocessing/intermediate.py`, and their SHA-256 hashes are recorded
in `data/processed/source_manifest.csv`.

For a one-time extraction from the original sources, run
`python scripts/migrate_to_intermediate.py`. That script is not part of the
runtime pipeline; it also proves parity against the pre-refactor processed data.
The legacy Prophet experiment recipe
(`model_lib/legacy/recipes/daily_prophet_experiment.py`) still reads `data/raw`
for historical reproduction; it is not used by the runtime pipeline.

## Automated refresh

`python scripts/refresh_intermediate.py` previews an update from public sources;
`--apply` writes the new rows, updates `date_end`, and rebuilds. It reads the
Treasury 10-year yield, BLS CPI, NY Fed effective funds rate, EIA Brent spot,
Yahoo `GC=F`/`BZ=F`/`CL=F`/`DX-Y.NYB`, and the official GPR workbook. It appends
only; the one exception is the partial DXY month, which is corrected to the
month-end close. See [`data_refresh_2026-11-22.md`](data_refresh_2026-11-22.md)
for source-compatibility details and the gold futures/spot basis decision.

## Conventions

- Encoding UTF-8, no BOM (the reader also accepts a BOM), LF line endings.
- Dates are ISO `YYYY-MM-DD` with no time component.
- Numbers are plain decimals (`1269.2`, `-37.63`, `4.019`). No currency symbols,
  thousands separators or percent signs.
- A blank value means a missing observation. Blank dates are allowed only in
  `gold.csv`, where they are quarantined by the cleaning audit.
- The header must match exactly, including column order.
- Observation dates must be unique in every file except `gold.csv`, which keeps
  duplicate and conflicting workbook rows for review.
- Market series (`brent`, `wti`, `brent_spot`, `yield10`) contain trading-day
  observations only. Weekend quotes from the source exports are excluded because
  they duplicate the last trading close.
- `gpr.csv` is calendar-daily and **must include weekend rows**; the seven-day
  rolling averages depend on them.

## Files

### `gold.csv`

| Column | Meaning |
|---|---|
| `source_row` | 1-based workbook row number (data starts at row 4). Unique and strictly increasing. |
| `date_a` | Parsed first date column, ISO, blank when unparseable or missing. |
| `date_b` | Parsed second date column, ISO, blank when unparseable or missing. |
| `date_a_raw` | Original first date cell as text, preserved for audit review. |
| `date_b_raw` | Original second date cell as text, preserved for audit review. |
| `price` | Kitco USD price from workbook column 10 (zero-based); blank when missing. |

Rows keep their original workbook order. Do not sort by date, drop duplicate
dates, or remove out-of-bounds prices: the cleaning audit quarantines them and
records `source_row`, `raw_date_a`, `raw_date_b`, resolved `ds`, `y` and `reason`.

Example:

```csv
source_row,date_a,date_b,date_a_raw,date_b_raw,price
4,2015-02-05,2015-02-05,2015-02-05 00:00:00,2015-02-05 00:00:00,1269.2
43,2015-05-14,2015-05-14,14.05.2015,2015-05-14 00:00:00,1221.5
733,2017-10-31,2017-10-31,31.10..2017,2017-10-31 00:00:00,1273.2
```

### `yield10.csv`

US 10-year Treasury yield, percent. `date,value`.

```csv
date,value
2015-02-05,1.77
2026-10-28,5.019
```

### `dxy.csv`

Monthly US Dollar Index. `date,value`. `date` is the source's **month-start
label** (`2026-10-01`), not the month-end observation date. The loader attaches
the value at month-end plus one calendar day and drops the month containing
`date_end` because it may be incomplete.

```csv
date,value
2026-08-01,99.43
2026-09-01,101.45
2026-10-01,102.1
```

### `fedfunds.csv`

Effective federal funds rate, percent. `date,value`. `date` is the monthly
observation label (`YYYY-MM-01`). The original `FEDFUNDS.csv` and
`US-interest-rates-use.csv` agreed at extraction; only one reconciled file is
used now.

```csv
date,value
2026-08-01,4.33
2026-09-01,4.33
```

### `cpi.csv`

CPI-U, seasonally adjusted (`CUSR0000SA0`), index level. `date,value`.
`date` is the first day of the reference month. Months must be contiguous
between the first and last row; a missing month is an error. A present month
with a blank value is a legitimate missing release (for example 2025-10) and is
carried as missing rather than imputed.

```csv
date,value
2026-08-01,334.131
2026-09-01,336.298
```

### `brent.csv` and `wti.csv`

Daily futures closes, USD per barrel. `date,value`. WTI may be negative; the
pipeline uses absolute changes for it.

### `brent_spot.csv`

EIA Europe Brent Spot Price FOB, USD per barrel. `date,value`.

### `gpr.csv`

Calendar-daily geopolitical risk index. `date,gpr,gpr_acts,gpr_threats`.
Weekend and holiday rows are required.

```csv
date,gpr,gpr_acts,gpr_threats
2026-10-24,128.4,95.2,33.2
2026-10-25,127.9,94.8,33.1
2026-10-26,129.1,95.5,33.6
```

## Required history

Preprocessing validates that each file starts early enough for the configured
`date_start` in `config.json`:

| Dataset | Minimum history before `date_start` |
|---|---|
| `gold.csv` | none (must start on or before `date_start`) |
| `brent`, `wti`, `brent_spot`, `yield10` | 30 calendar days |
| `gpr.csv` | 10 calendar days |
| `dxy.csv`, `fedfunds.csv` | 2 months |
| `cpi.csv` | 13 months |

Truncating history does not raise a feature error silently; it fails at read
time with the required start date.

## Update procedure

1. Append rows to the relevant CSV files, keeping ISO dates, plain numbers and
   blank fields for missing values. Keep `gold.csv` in workbook order.
2. Update `date_end` in `config.json` only when the intended target coverage
   changes. `date_start` should stay at the beginning of the modelled period.
3. Rerun `notebooks/01_gold_common_preprocessing.ipynb` (or
   `python run_pipeline.py --stage preprocess`).
4. Training, refitting and publication remain separate notebook steps.

`load_prepared()` hashes every required intermediate file against the manifest.
If a file changed, it raises `Intermediate data changed: <file>` and refuses to
serve or train until notebook 01 is rerun. A processed directory created before
the intermediate refactor is rejected with a "rerun notebook 01" message.

## Data identity and legacy artifacts

`prepared_digest` hashes `panel.csv`, `features.csv`, `config_snapshot.json` and
`source_manifest.csv`. Moving the manifest from raw-file hashes to
intermediate-file hashes changes that digest even when the modelling data is
unchanged. `model_lib/data_identity_aliases.json` maps the legacy
digest (`c10a9633…`) to the rebuilt digest so already-published model artifacts
remain valid without retraining. The migration script writes that mapping only
after verifying parity.

Parity was verified against the pre-refactor outputs. Two classes of differences
are expected and were accepted:

- floating-point noise in libm-derived features (`log`, `sin`, `cos`) because the
  baseline snapshot was produced in a different environment;
- a documented yield correction: the old availability join resolved weekend
  quotes with an order-dependent sort, so four `yield10` cells and some
  `yield10_age_days` values now use the last trading-day close. The migration
  report lists every affected cell.

Any other difference fails the migration and must be treated as an extraction
error.
