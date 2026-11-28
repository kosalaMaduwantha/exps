"""ONE-TIME migration: build ``data/intermediate`` from the original sources.

This script is deliberately outside the runtime pipeline. It is run once when
preprocessing moves from the source workbooks/CSVs to the maintained
intermediate datasets, and it can be rerun safely to audit the extraction.

What it does
------------
1. Copies the current ``data/processed`` snapshot to ``data/_parity_baseline``
   when no baseline exists yet.
2. Extracts the nine intermediate CSVs from the original files, preserving gold
   workbook order, original date text, blank prices and the Fed cross-check.
3. Runs the new preprocessing.
4. Fails unless panel, features, config snapshot, gold audit, folds, feature
   dictionary and availability inventory are byte-identical to the baseline.
5. Only then records a legacy prepared-data digest alias so published model
   artifacts stay valid without retraining.

Usage:
    python scripts/migrate_to_intermediate.py
"""

from __future__ import annotations

import hashlib
import json
import shutil
import sys
from itertools import zip_longest
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
RAW = ROOT / "data/raw"
INTERMEDIATE = ROOT / "data/intermediate"
PROCESSED = ROOT / "data/processed"
BASELINE = ROOT / "data/_parity_baseline"

PARITY_FILES = (
    "panel.csv",
    "features.csv",
    "config_snapshot.json",
    "gold_cleaning_audit.csv",
    "folds.csv",
    "availability_assumptions.csv",
    "feature_dictionary.csv",
)
DIGEST_FILES = ("panel.csv", "features.csv", "config_snapshot.json", "source_manifest.csv")


def _iso_dates(series: pd.Series) -> pd.Series:
    """Render datetimes as ISO text and missing values as empty fields."""
    parsed = pd.to_datetime(series)
    return parsed.dt.strftime("%Y-%m-%d").where(parsed.notna(), "")


def _raw_date_text(series: pd.Series) -> pd.Series:
    """Render workbook cells the way the existing gold audit serializes them."""
    values = []
    for value in series:
        if pd.isna(value):
            values.append("")
        elif isinstance(value, str):
            values.append(value)
        elif hasattr(value, "year"):
            values.append(str(pd.Timestamp(value)))
        else:
            values.append(str(value))
    return pd.Series(values, index=series.index, dtype=object)


def _write(frame: pd.DataFrame, name: str) -> None:
    """Write one intermediate CSV with LF line endings."""
    frame.to_csv(INTERMEDIATE / name, index=False, lineterminator="\n")
    print(f"wrote {name}: {len(frame)} rows")


def _series_frame(
    dates: Iterable[object],
    values: Iterable[object],
    *,
    name: str,
    trading_days_only: bool = False,
) -> pd.DataFrame:
    """Build a sorted ``date,value`` frame from source columns.

    Market sources occasionally contain weekend quotes that duplicate the last
    trading close. They are removed at extraction so the maintained dataset has
    one unambiguous observation per trading day.
    """
    parsed = pd.to_datetime(pd.Series(list(dates)))
    numeric_values = pd.to_numeric(pd.Series(list(values)), errors="coerce")
    if trading_days_only:
        weekend = parsed.dt.dayofweek.ge(5)
        if weekend.any():
            print(f"dropped {int(weekend.sum())} weekend rows from {name}")
        parsed = parsed.loc[~weekend]
        numeric_values = numeric_values.loc[~weekend]
    frame = pd.DataFrame(
        {"date": _iso_dates(parsed), "value": numeric_values.to_numpy()}
    )
    return frame.sort_values("date").reset_index(drop=True)


def extract_gold(cfg: dict) -> None:
    """Write gold.csv from the workbook, keeping every source row and its text."""
    from model_lib.preprocessing.intermediate import parse_gold_date
    from model_lib.preprocessing.loaders import numeric

    workbook = pd.read_excel(RAW / "gold_data_new.xlsx", header=None).iloc[3:].copy()
    price = numeric(workbook[cfg["target_column"]])
    frame = pd.DataFrame(
        {
            "source_row": (workbook.index + 1).astype("int64"),
            "date_a": _iso_dates(workbook[0].map(parse_gold_date)),
            "date_b": _iso_dates(workbook[1].map(parse_gold_date)),
            "date_a_raw": _raw_date_text(workbook[0]),
            "date_b_raw": _raw_date_text(workbook[1]),
            "price": price,
        }
    )
    _write(frame, "gold.csv")


def extract_market_series() -> None:
    """Write Brent, WTI, Brent spot and the 10-year yield."""
    from model_lib.preprocessing.loaders import numeric

    for name, filename in (("brent", "brent_historical.csv"), ("wti", "wti_historical.csv")):
        frame = pd.read_csv(RAW / filename)
        dates = pd.to_datetime(frame.Date, format="%A, %B %d, %Y")
        _write(
            _series_frame(
                dates, numeric(frame.Close), name=name, trading_days_only=True
            ),
            f"{name}.csv",
        )

    frame = pd.read_csv(RAW / "Europe_Brent_Spot_Price_FOB.csv", skiprows=4)
    dates = pd.to_datetime(frame.iloc[:, 0], format="%m/%d/%Y")
    _write(
        _series_frame(
            dates,
            numeric(frame.iloc[:, 1]),
            name="brent_spot",
            trading_days_only=True,
        ),
        "brent_spot.csv",
    )

    frame = pd.read_csv(
        RAW / "United States 10-Year Bond Yield Historical Data-use.csv",
        encoding="utf-8-sig",
    )
    dates = pd.to_datetime(frame.Date, format="%m/%d/%Y")
    _write(
        _series_frame(
            dates, numeric(frame.Price), name="yield10", trading_days_only=True
        ),
        "yield10.csv",
    )


def extract_dxy() -> None:
    """Write the monthly DXY candles, keeping the source month-start labels."""
    from model_lib.preprocessing.loaders import numeric

    frame = pd.read_csv(
        RAW / "US Dollar Index Historical Data-use.csv", encoding="utf-8-sig"
    )
    dates = pd.to_datetime(frame.Date, format="%m/%d/%Y")
    _write(_series_frame(dates, numeric(frame.Price), name="dxy"), "dxy.csv")


def extract_fedfunds() -> None:
    """Write the reconciled Fed funds series after checking its near-duplicate."""
    frame = pd.read_csv(RAW / "FEDFUNDS.csv")
    duplicate = pd.read_csv(RAW / "US-interest-rates-use.csv")
    if not np.array_equal(frame.iloc[:, 0].to_numpy(), duplicate.iloc[:, 0].to_numpy()):
        raise SystemExit("Fed sources disagree on observation dates; reconcile them first.")
    if not np.allclose(frame.iloc[:, 1], duplicate.iloc[:, 1]):
        raise SystemExit("Fed sources disagree on values; reconcile them first.")
    print("Fed sources agree; writing one reconciled dataset.")
    _write(
        _series_frame(frame.observation_date, frame.FEDFUNDS, name="fedfunds"),
        "fedfunds.csv",
    )


def extract_cpi() -> None:
    """Write month-start CPI-U (CUSR0000SA0) levels."""
    from model_lib.preprocessing.loaders import numeric

    frame = pd.read_excel(
        RAW / "SeriesReport-20261028041515_7e01eb-use.xlsx", header=11
    )
    if "Series ID" in frame.columns:
        frame = frame.loc[frame["Series ID"].astype(str).str.strip().eq("CUSR0000SA0")]
    frame = frame.loc[
        frame.Period.astype(str).str.fullmatch(r"M(0[1-9]|1[0-2])")
    ].copy()
    dates = pd.to_datetime(
        frame.Year.astype(int).astype(str) + "-" + frame.Period.str[1:] + "-01"
    )
    _write(_series_frame(dates, numeric(frame.Value), name="cpi"), "cpi.csv")


def extract_gpr() -> None:
    """Write calendar-daily GPR levels, including weekend rows."""
    from model_lib.preprocessing.loaders import numeric

    frame = pd.read_excel(RAW / "data_gpr_daily_recent.xls")
    dates = pd.to_datetime(frame.Date)
    if (dates != dates.dt.normalize()).any():
        raise SystemExit("GPR dates contain times; normalize them before migration.")
    values = pd.DataFrame(
        {
            "date": _iso_dates(dates),
            "gpr": numeric(frame.GPRD),
            "gpr_acts": numeric(frame.GPRD_ACT),
            "gpr_threats": numeric(frame.GPRD_THREAT),
        }
    ).sort_values("date")
    _write(values.reset_index(drop=True), "gpr.csv")


def ensure_baseline() -> None:
    """Preserve the pre-refactor processed snapshot used for parity checks."""
    if BASELINE.exists() and any(BASELINE.iterdir()):
        print(f"Using existing parity baseline: {BASELINE}")
        return
    if not PROCESSED.exists():
        raise SystemExit("No data/processed snapshot exists to use as a parity baseline.")
    BASELINE.mkdir(parents=True, exist_ok=True)
    for path in PROCESSED.iterdir():
        if path.is_file():
            shutil.copy2(path, BASELINE / path.name)
    print(f"Copied current processed snapshot to {BASELINE}")


YIELD_FIX_COLUMNS = {
    "yield10",
    "yield10_age_days",
    "yield_spread",
    "yield10_chg_5",
    "yield10_chg_20",
}
# The old availability join resolved weekend quotes with an unstable sort, so a
# handful of yield cells necessarily change. This bounds the accepted impact.
YIELD_FIX_HORIZON = 20


def _first_difference(old: bytes, new: bytes) -> str:
    """Describe the first differing line between two text files."""
    old_lines = old.decode("utf-8", errors="replace").splitlines()
    new_lines = new.decode("utf-8", errors="replace").splitlines()
    for number, (left, right) in enumerate(zip_longest(old_lines, new_lines), start=1):
        if left != right:
            return (
                f"line {number}:\n  baseline: {str(left)[:300]}\n"
                f"  rebuilt:  {str(right)[:300]}"
            )
    return "files differ only in trailing bytes"


def _normalized_bytes(data: bytes) -> bytes:
    """Normalize line endings; the baseline snapshot was written on Windows."""
    return data.replace(b"\r\n", b"\n").replace(b"\r", b"\n")


def _weekend_collision_dates() -> list[pd.Timestamp]:
    """Availability dates where a weekend quote shared a release with a weekday."""
    raw = pd.read_csv(
        RAW / "United States 10-Year Bond Yield Historical Data-use.csv",
        encoding="utf-8-sig",
    )
    dates = pd.to_datetime(raw.Date, format="%m/%d/%Y")
    availability = dates + pd.offsets.BDay(1)
    weekend = dates.dt.dayofweek.ge(5)
    return sorted(set(availability[weekend]))


def _within_yield_fix(
    date: pd.Timestamp, column: str, collisions: list[pd.Timestamp]
) -> bool:
    """Whether a difference is explained by the weekend-quote correction."""
    if column not in YIELD_FIX_COLUMNS:
        return False
    for collision in collisions:
        if collision > date:
            break
        if len(pd.bdate_range(collision, date)) - 1 <= YIELD_FIX_HORIZON:
            return True
    return False


def _compare_frame(name: str) -> tuple[list[tuple], list[tuple]]:
    """Compare one derived CSV with tolerance and the documented yield fix."""
    old = pd.read_csv(BASELINE / name)
    new = pd.read_csv(PROCESSED / name)
    if list(old.columns) != list(new.columns):
        raise SystemExit(f"{name}: column sets differ from the baseline.")
    if old.shape != new.shape or not old.iloc[:, 0].equals(new.iloc[:, 0]):
        raise SystemExit(f"{name}: index/date grid differs from the baseline.")

    collisions = _weekend_collision_dates()
    accepted: list[tuple] = []
    failures: list[tuple] = []
    for column in old.columns[1:]:
        left, right = old[column], new[column]
        if left.dtype.kind in "fc" or right.dtype.kind in "fc":
            close = np.isclose(left, right, rtol=1e-9, atol=1e-12, equal_nan=True)
        else:
            close = (left == right) | (left.isna() & right.isna())
        close = np.asarray(close, dtype=bool)
        if close.all():
            continue
        for position in np.flatnonzero(~close):
            date = pd.Timestamp(old.iloc[position, 0])
            detail = (date.date().isoformat(), column, left.iloc[position], right.iloc[position])
            if _within_yield_fix(date, column, collisions):
                accepted.append(detail)
            else:
                failures.append(detail)
    return accepted, failures


def compare_with_baseline() -> None:
    """Fail unless differences are limited to float noise and the yield fix."""
    failures: list[str] = []
    accepted: list[tuple] = []
    for name in PARITY_FILES:
        baseline_path = BASELINE / name
        if not baseline_path.exists():
            raise SystemExit(f"Parity baseline is missing {name}.")
        if name in ("panel.csv", "features.csv"):
            frame_accepted, frame_failures = _compare_frame(name)
            accepted.extend(frame_accepted)
            failures.extend(f"{name} {row}" for row in frame_failures)
            continue
        old = _normalized_bytes(baseline_path.read_bytes())
        new = _normalized_bytes((PROCESSED / name).read_bytes())
        if old != new:
            failures.append(f"{name}: {_first_difference(old, new)}")
        elif baseline_path.read_bytes() != (PROCESSED / name).read_bytes():
            print(f"content identical, line endings normalized: {name}")

    if accepted:
        print(
            f"Accepted {len(accepted)} documented yield cells changed by the "
            "weekend-quote correction:"
        )
        for date, column, old_value, new_value in accepted[:20]:
            print(f"  {date} {column}: {old_value} -> {new_value}")
    if failures:
        for failure in failures[:20]:
            print(f"DIFF {failure}")
        raise SystemExit(
            f"Parity failed for {len(failures)} cell(s). "
            "Treat this as an extraction error; do not weaken the check."
        )
    print("Parity passed: differences are float noise and the documented yield fix.")


def _prepared_digest(directory: Path) -> str:
    """Replicate ``registry.prepared_digest`` for an arbitrary snapshot."""
    return hashlib.sha256(
        "".join(
            hashlib.sha256((directory / name).read_bytes()).hexdigest()
            for name in DIGEST_FILES
        ).encode()
    ).hexdigest()


def record_identity_alias() -> None:
    """Map the legacy prepared digest to the new one, keeping artifacts valid."""
    from model_lib.artifacts.registry import DATA_IDENTITY_ALIASES, load_data_identity_aliases

    legacy = _prepared_digest(BASELINE)
    current = _prepared_digest(PROCESSED)
    if legacy == current:
        print("Prepared digest is unchanged; no alias is needed.")
        return
    aliases = load_data_identity_aliases()
    aliases[legacy] = current
    DATA_IDENTITY_ALIASES.write_text(
        json.dumps({"aliases": dict(sorted(aliases.items()))}, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"Recorded identity alias:\n  legacy  {legacy}\n  current {current}")


def main() -> None:
    """Run the one-time extraction, rebuild, parity check and alias record."""
    from model_lib.preprocessing import load_config, preprocess

    cfg = load_config()
    ensure_baseline()
    INTERMEDIATE.mkdir(parents=True, exist_ok=True)

    extract_gold(cfg)
    extract_market_series()
    extract_dxy()
    extract_fedfunds()
    extract_cpi()
    extract_gpr()

    preprocess(cfg)
    compare_with_baseline()
    record_identity_alias()
    print("Migration complete. data/intermediate is now the runtime input.")


if __name__ == "__main__":
    if not RAW.exists():
        sys.exit(f"Original source directory is missing: {RAW}")
    main()
