# Intermediate dataset preprocessing refactor plan

## Goal

Build the existing weekday panel and engineered features from consistent, manually maintained CSV datasets in `data/intermediate/`. Preserve all current panel columns, candidate features, availability assumptions, gold reconciliation, and downstream contracts. The initial datasets will be created from the current sources by the user; preprocessing will subsequently read the intermediate files directly.

## Intermediate datasets

Use ISO dates (`YYYY-MM-DD`), plain numeric values, and blank fields for missing values. Include the historical observations required for rolling features and CPI changes, not just the newest values.

| File | Required columns | Existing source columns | Purpose |
|---|---|---|---|
| `gold.csv` | `source_row, date_a, date_b, price` | Workbook row number; first and second date columns; Kitco price at zero-based column 10 | Preserve both dates and row identity for reconciliation and cleaning audit. |
| `yield10.csv` | `date, value` | `Date, Price` from the 10-year yield CSV | Yield changes and spread. |
| `dxy.csv` | `date, value` | `Date, Price` from the monthly US Dollar Index CSV | DXY return and age. Retain the original observation date. |
| `fedfunds.csv` | `date, value` | `observation_date, FEDFUNDS` | Federal funds changes and yield spread. Use one reconciled dataset. |
| `cpi.csv` | `date, value` | `Year, Period, Value` from the CPI workbook | CPI index level. Convert each monthly period to the first day of that month; retain the seasonally adjusted CUSR0000SA0 series. |
| `brent.csv` | `date, value` | `Date, Close` from `brent_historical.csv` | Existing Brent panel and feature candidates. |
| `wti.csv` | `date, value` | `Date, Close` from `wti_historical.csv` | Existing WTI features. |
| `brent_spot.csv` | `date, value` | Date and price columns from `Europe_Brent_Spot_Price_FOB.csv` | Brent spot features. |
| `gpr.csv` | `date, gpr, gpr_acts, gpr_threats` | `Date, GPRD, GPRD_ACT, GPRD_THREAT` | Geopolitical risk levels and seven-day averages. |

The first five datasets supply the 13 features discussed. For gold, retain rows needing review, including duplicates and conflicting dates, and their original workbook row numbers so the existing rules can quarantine them and produce an audit. Do not substitute other series or quotation conventions without assessing model compatibility.

## Implementation

1. Document the nine CSV schemas, source mappings, units, date conventions, missing values, examples, and update procedure. Preserve historical source files as reference material.
2. Replace source-specific workbook and CSV parsing in the panel builder with intermediate CSV readers. Validate required columns, dates, numeric values and duplicate handling with clear errors. Preserve the existing gold quarantine and audit behavior using `source_row`, `date_a`, `date_b`, and `price`.
3. Preserve observation dates, release lags, staleness limits, monthly DXY completion rule, CPI month reindexing, GPR rolling averages, and feature calculations. Keep the panel, feature columns and notebook outputs compatible with existing consumers.
4. Track hashes of required intermediate files in the processed source manifest. Update freshness checks so changing an intermediate file requires preprocessing again. Preserve the prepared-data digest mechanism and document that rebuilding changes data identity and may mark existing model artifacts stale.
5. Update notebook 01 and operational instructions to explain how to append data, adjust `date_end`, and rebuild. The runtime pipeline must not depend on the original source formats.

## Verification

- Compare panel values, engineered features, availability inventory and gold cleaning results against the current pipeline using intermediate files extracted from the same source data.
- Test missing columns, invalid dates and values, duplicate observations, conflicting gold dates and prices, missing months, stale series and incomplete DXY months.
- Verify that updating an intermediate dataset triggers the freshness check, preprocessing restores it, and existing model and dashboard consumers can load the rebuilt outputs.

## Assumptions

- Preserve all current features, including oil and geopolitical data, not only the 13 initially listed.
- The user prepares and maintains the initial intermediate CSVs. `source_row` identifies the original gold workbook row.
- The existing source files remain available as reference material.
