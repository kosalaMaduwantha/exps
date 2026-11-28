"""Gold preprocessing / validation. Extracted default daily algorithms; see function contracts.

Model-fitting workflows are invoked only by notebooks, never by serving.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from model_lib.contracts import Config
from model_lib.preprocessing.intermediate import parse_gold_date as parse_gold_date


def clean_gold(gold: pd.DataFrame, cfg: Config) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Clean validated gold rows and return the target plus a row-level audit.

    ``gold`` comes from ``intermediate.read_gold``: already parsed ISO dates,
    plain numeric prices and the original workbook text in ``date_a_raw`` /
    ``date_b_raw``. Rows keep their original workbook order and ``source_row``.

    Date reconciliation rules
    -------------------------
    - If both date columns are valid and agree, the later column wins.
    - If the columns disagree, the row is treated as unresolved.
    - If only one column supplies an in-range date, that value is used and the
      resolution is recorded in ``date_resolution``.

    Target rules
    ------------
    - Weekend rows and out-of-bounds prices are quarantined, not deleted.
    - Conflicting duplicate prices for one date keep none of the copies.
    - Exact duplicates keep the first source row.
    """
    raw = gold.copy()

    start = pd.Timestamp(cfg["date_start"])
    end = pd.Timestamp(cfg["date_end"])
    good_a = raw.date_a.between(start, end)
    good_b = raw.date_b.between(start, end)

    # Prefer the second date column; recover from the first only when needed.
    raw["ds"] = raw.date_b.where(good_b, raw.date_a.where(good_a))
    mismatch = good_a & good_b & raw.date_a.ne(raw.date_b)
    raw.loc[mismatch, "ds"] = pd.NaT
    raw["date_resolution"] = "second_date_column"
    raw.loc[~good_b & good_a, "date_resolution"] = "recovered_from_first_date_column"
    raw.loc[raw.ds.isna(), "date_resolution"] = "unresolved"

    # Target values: reject obvious invalid prices and weekend rows.
    raw["y"] = raw.price
    low, high = cfg["target_bounds"]
    raw["reason"] = ""
    raw.loc[raw.ds.isna(), "reason"] = "unresolved_date"
    raw.loc[raw.ds.notna() & ~raw.y.between(low, high), "reason"] = (
        "missing_or_out_of_bounds_target"
    )
    # Weekend rows are not trading dates, so they are quarantined for review.
    raw.loc[raw.ds.notna() & (raw.ds.dt.dayofweek >= 5), "reason"] = (
        "weekend_requires_review"
    )

    # Quarantine conflicting duplicate prices; keep the first exact duplicate.
    eligible = raw.reason.eq("")
    distinct = raw.loc[eligible].groupby("ds").y.nunique()
    conflicts = distinct.index[distinct > 1]
    raw.loc[eligible & raw.ds.isin(conflicts), "reason"] = (
        "conflicting_duplicate_requires_review"
    )
    eligible = raw.reason.eq("")
    # Duplicates keep the first workbook row; that is documented, not statistical.
    duplicate = raw.loc[eligible].duplicated("ds", keep="first")
    raw.loc[duplicate.index[duplicate], "reason"] = "exact_target_duplicate"

    clean = raw.loc[raw.reason.eq(""), ["ds", "y"]].sort_values("ds").set_index("ds")

    # Robust trailing diagnostics flag possible errors, but do not delete real
    # shocks. The window uses only past rows (``shift(1)``) before the flag.
    changes = clean.y.diff()
    median = changes.rolling(60, min_periods=20).median().shift(1)
    mad = (
        changes.rolling(60, min_periods=20)
        .apply(lambda x: np.median(np.abs(x - np.median(x))), raw=True)
        .shift(1)
    )
    clean["large_change_flag"] = (changes - median).abs() > 8 * 1.4826 * mad.replace(
        0, np.nan
    )

    audit = raw[
        [
            "source_row",
            "date_a_raw",
            "date_b_raw",
            "date_a",
            "date_b",
            "ds",
            "y",
            "reason",
            "date_resolution",
        ]
    ].copy()
    audit.columns = [
        "source_row",
        "raw_date_a",
        "raw_date_b",
        "date_a",
        "date_b",
        "ds",
        "y",
        "reason",
        "date_resolution",
    ]
    return clean, audit


def validate_panel(panel: pd.DataFrame, x: pd.DataFrame) -> None:
    """Assert the panel/candidate contract before any model sees the data."""
    assert panel.index.is_unique and panel.index.is_monotonic_increasing
    assert (panel.index.dayofweek < 5).all()
    assert x.index.equals(panel.index)
    assert not np.isinf(x.to_numpy()).any()
    assert panel.loc[panel.target_observed.eq(1), "y"].notna().all()
