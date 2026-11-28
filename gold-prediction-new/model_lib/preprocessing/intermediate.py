"""Strict readers for the manually maintained intermediate CSV datasets.

``data/intermediate`` holds the runtime inputs for preprocessing. Each file is
read as text first so malformed dates and values fail with a file/line message
instead of being silently coerced. Only ``gold.price`` accepts blanks, because
those rows are quarantined by the cleaning audit; dates may be blank only in the
gold file. See ``docs/intermediate_datasets.md`` for the schemas, units and the
update procedure.
"""

from __future__ import annotations

import hashlib
import re
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from model_lib.contracts import Config

MANIFEST_VERSION = "2"
INTERMEDIATE_DIRNAME = "data/intermediate"

GOLD_COLUMNS = (
    "source_row",
    "date_a",
    "date_b",
    "date_a_raw",
    "date_b_raw",
    "price",
)
SERIES_COLUMNS = ("date", "value")
GPR_COLUMNS = ("date", "gpr", "gpr_acts", "gpr_threats")

FILE_SCHEMAS: dict[str, tuple[str, ...]] = {
    "gold.csv": GOLD_COLUMNS,
    "yield10.csv": SERIES_COLUMNS,
    "dxy.csv": SERIES_COLUMNS,
    "fedfunds.csv": SERIES_COLUMNS,
    "cpi.csv": SERIES_COLUMNS,
    "brent.csv": SERIES_COLUMNS,
    "wti.csv": SERIES_COLUMNS,
    "brent_spot.csv": SERIES_COLUMNS,
    "gpr.csv": GPR_COLUMNS,
}
REQUIRED_FILES: tuple[str, ...] = tuple(FILE_SCHEMAS)
MONTHLY_FILES: tuple[str, ...] = ("cpi.csv", "dxy.csv", "fedfunds.csv")
# Market series contain trading-day observations only; GPR is calendar-daily.
MARKET_FILES: tuple[str, ...] = (
    "brent.csv",
    "wti.csv",
    "brent_spot.csv",
    "yield10.csv",
)

# Observations needed before ``date_start`` so trailing features are complete.
HISTORY_REQUIREMENTS: dict[str, dict[str, int]] = {
    "gold.csv": {"days": 0, "months": 0},
    "brent.csv": {"days": 30, "months": 0},
    "wti.csv": {"days": 30, "months": 0},
    "brent_spot.csv": {"days": 30, "months": 0},
    "yield10.csv": {"days": 30, "months": 0},
    "gpr.csv": {"days": 10, "months": 0},
    "cpi.csv": {"days": 0, "months": 13},
    "dxy.csv": {"days": 0, "months": 2},
    "fedfunds.csv": {"days": 0, "months": 2},
}

_ISO_DATE = re.compile(r"\d{4}-\d{2}-\d{2}")
_NUMBER = re.compile(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?")


class IntermediateDataError(ValueError):
    """A required intermediate dataset is missing, stale or malformed."""


def parse_gold_date(value: Any) -> Any:
    """Parse known gold-file formats explicitly; never guess malformed dates.

    Supported inputs are pandas/numpy datetimes, Excel serial numbers,
    ``DD.MM.YYYY``, ``DD/MM/YYYY``, ISO 8601, and ``YYYYMMDD``. Values that do
    not match any known format return ``NaT`` so the cleaning audit can
    quarantine them for manual review.

    The runtime pipeline reads already parsed ISO dates from ``gold.csv``. This
    parser remains in use by the one-time migration script and for validating
    the documented date formats.
    """
    if pd.isna(value):
        return pd.NaT
    # Datetime-like objects (including Excel readers) are used directly.
    if isinstance(value, (pd.Timestamp, np.datetime64, datetime)) or hasattr(
        value, "year"
    ):
        return pd.Timestamp(value).normalize()
    # Integers/floats are Excel serial dates, not all-purpose day offsets.
    if isinstance(value, (int, float)):
        if 20000 <= value <= 60000:
            return pd.Timestamp("1899-12-30") + pd.Timedelta(days=float(value))
        return pd.NaT
    # Strings: normalize whitespace, non-breaking spaces, and repeated dots.
    value = str(value).strip().replace("\xa0", "")
    value = re.sub(r"\.{2,}", ".", value)
    for fmt in ("%d.%m.%Y", "%d/%m/%Y", "%Y-%m-%d", "%Y%m%d"):
        parsed = pd.to_datetime(value, format=fmt, errors="coerce")
        if pd.notna(parsed):
            return parsed.normalize()
    return pd.NaT


def _fail(path: Path, message: str) -> None:
    """Raise one dataset error prefixed with its file name."""
    raise IntermediateDataError(f"{path.name}: {message}")


def _read_text(path: Path) -> pd.DataFrame:
    """Read a CSV as text so no value is silently coerced or dropped."""
    if not path.exists():
        raise IntermediateDataError(
            f"Missing required intermediate dataset: {path}. "
            "See docs/intermediate_datasets.md."
        )
    try:
        frame = pd.read_csv(
            path, dtype=str, keep_default_na=False, encoding="utf-8-sig"
        )
    except (OSError, UnicodeDecodeError, pd.errors.ParserError) as exc:
        raise IntermediateDataError(f"{path.name}: unreadable CSV ({exc}).") from exc
    if frame.columns.duplicated().any():
        duplicated = sorted(set(frame.columns[frame.columns.duplicated()]))
        _fail(path, f"duplicate column names {duplicated}.")
    return frame


def _check_columns(
    path: Path, frame: pd.DataFrame, expected: tuple[str, ...]
) -> None:
    """Require the exact documented header, including order."""
    actual = tuple(frame.columns)
    if actual == expected:
        return
    missing = [column for column in expected if column not in actual]
    extra = [column for column in actual if column not in expected]
    problems = []
    if missing:
        problems.append(f"missing columns {missing}")
    if extra:
        problems.append(f"unexpected columns {extra}")
    if not problems:
        problems.append(f"column order must be {list(expected)}")
    _fail(path, f"invalid header; {'; '.join(problems)}.")


def _line_numbers(series: pd.Series, mask: pd.Series) -> str:
    """Render the first few CSV line numbers (header is line 1)."""
    lines = (series.index[mask] + 2).tolist()
    shown = ", ".join(str(line) for line in lines[:5])
    return shown if len(lines) <= 5 else f"{shown}, ..."


def _parse_dates(
    series: pd.Series, path: Path, column: str, *, allow_blank: bool
) -> pd.Series:
    """Parse strict ISO dates, or NaT for blank gold dates."""
    stripped = series.str.strip()
    blanks = stripped.eq("")
    if not allow_blank and blanks.any():
        _fail(
            path,
            f"blank {column} value at line(s) {_line_numbers(series, blanks)}.",
        )
    malformed = ~stripped.str.fullmatch(_ISO_DATE) & ~blanks
    if malformed.any():
        samples = series[malformed].head(3).tolist()
        _fail(
            path,
            f"{column} must be YYYY-MM-DD at line(s) "
            f"{_line_numbers(series, malformed)}; found {samples}.",
        )
    parsed = pd.to_datetime(stripped.where(~blanks), format="%Y-%m-%d", errors="coerce")
    invalid = parsed.isna() & ~blanks
    if invalid.any():
        _fail(
            path,
            f"{column} contains impossible dates at line(s) "
            f"{_line_numbers(series, invalid)}.",
        )
    return parsed


def _parse_numbers(
    series: pd.Series,
    path: Path,
    column: str,
    *,
    allow_blank: bool,
    allow_negative: bool = True,
) -> pd.Series:
    """Parse plain decimal numbers; reject separators, symbols and text."""
    stripped = series.str.strip()
    blanks = stripped.eq("")
    if not allow_blank and blanks.any():
        _fail(
            path,
            f"blank {column} value at line(s) {_line_numbers(series, blanks)}.",
        )
    malformed = ~stripped.str.fullmatch(_NUMBER) & ~blanks
    if malformed.any():
        samples = series[malformed].head(3).tolist()
        _fail(
            path,
            f"{column} must be a plain number at line(s) "
            f"{_line_numbers(series, malformed)}; found {samples}.",
        )
    # ``Series.astype(float)``/``pd.to_numeric`` use a fast parser that can land
    # one ULP away from correct rounding. Parse with ``float`` so a stored value
    # round-trips exactly, which keeps rebuilt panels identical to the old ones.
    values = pd.Series(
        [float(value) if value else np.nan for value in stripped],
        index=series.index,
        dtype="float64",
    )
    if not allow_negative and (values.dropna() < 0).any():
        _fail(path, f"{column} must be non-negative.")
    return values


def _check_unique_dates(path: Path, dates: pd.Series) -> None:
    """Reject ambiguous duplicate observation dates."""
    duplicated = dates.duplicated(keep=False)
    if duplicated.any():
        examples = sorted({date.date().isoformat() for date in dates[duplicated]})
        _fail(path, f"duplicate observation dates: {examples[:5]}.")


def _check_monthly(path: Path, dates: pd.Series, *, contiguous: bool) -> None:
    """Require month-start labels and, when documented, no missing months."""
    not_month_start = dates.dt.day.ne(1)
    if not_month_start.any():
        _fail(
            path,
            "dates must be month-start labels (YYYY-MM-01) at line(s) "
            f"{_line_numbers(dates, not_month_start)}.",
        )
    if not contiguous:
        return
    expected = pd.date_range(dates.min(), dates.max(), freq="MS")
    missing = expected.difference(pd.DatetimeIndex(dates))
    if len(missing):
        listed = ", ".join(month.strftime("%Y-%m") for month in missing[:6])
        _fail(path, f"missing month(s): {listed}.")


def _check_history(path: Path, name: str, dates: pd.Series, cfg: Config) -> None:
    """Fail when a series starts too late for the configured feature history."""
    requirement = HISTORY_REQUIREMENTS[name]
    claimed = dates.dropna()
    if claimed.empty:
        _fail(path, "no observation dates.")
    start = pd.Timestamp(cfg["date_start"])
    required = (
        start
        - pd.Timedelta(requirement["days"], "D")
        - pd.DateOffset(months=requirement["months"])
    )
    earliest = claimed.min()
    if earliest > required:
        _fail(
            path,
            f"first observation {earliest.date()} is after {required.date()}; "
            f"history is required for features that begin on {start.date()}.",
        )


def read_gold(path: Path) -> pd.DataFrame:
    """Read ``gold.csv`` and keep every source row, duplicates included."""
    frame = _read_text(path)
    _check_columns(path, frame, GOLD_COLUMNS)

    source_row = _parse_numbers(
        frame.source_row, path, "source_row", allow_blank=False
    )
    if source_row.isna().any() or (source_row % 1 != 0).any():
        _fail(path, "source_row must contain whole workbook row numbers.")
    source_row = source_row.astype("int64")
    if source_row.duplicated().any():
        duplicated = source_row[source_row.duplicated(keep=False)].unique()
        _fail(path, f"duplicate source_row values: {duplicated[:5].tolist()}.")
    if not source_row.is_monotonic_increasing:
        _fail(path, "source_row must be strictly increasing to preserve row order.")

    date_a = _parse_dates(frame.date_a, path, "date_a", allow_blank=True)
    date_b = _parse_dates(frame.date_b, path, "date_b", allow_blank=True)
    price = _parse_numbers(frame.price, path, "price", allow_blank=True)

    # A parsed date without its original text would make the audit untraceable.
    for column, parsed in (("date_a", date_a), ("date_b", date_b)):
        raw = frame[column + "_raw"].str.strip()
        untraceable = parsed.notna() & raw.eq("")
        if untraceable.any():
            _fail(
                path,
                f"{column} has a parsed date but blank {column}_raw at line(s) "
                f"{_line_numbers(parsed, untraceable)}.",
            )

    return pd.DataFrame(
        {
            "source_row": source_row,
            "date_a": date_a,
            "date_b": date_b,
            "date_a_raw": frame.date_a_raw,
            "date_b_raw": frame.date_b_raw,
            "price": price,
        }
    )


def read_series(path: Path, name: str, cfg: Config) -> pd.DataFrame:
    """Read one ``date,value`` dataset with strict dates and numbers."""
    frame = _read_text(path)
    _check_columns(path, frame, SERIES_COLUMNS)
    dates = _parse_dates(frame.date, path, "date", allow_blank=False)
    # A blank value is a missing observation (for example the 2025-10 CPI gap);
    # malformed text is still rejected. The availability join drops blanks.
    values = _parse_numbers(frame.value, path, "value", allow_blank=True)
    if values.notna().sum() == 0:
        _fail(path, "value column has no observations.")
    _check_unique_dates(path, dates)
    if name in MARKET_FILES:
        weekend = dates.dt.dayofweek.ge(5)
        if weekend.any():
            examples = dates[weekend].dt.date.head(3).tolist()
            _fail(
                path,
                "market series must contain trading-day observations only; "
                f"found weekend rows {examples}.",
            )
    if name in MONTHLY_FILES:
        _check_monthly(path, dates, contiguous=True)
    _check_history(path, name, dates, cfg)
    ordered = pd.DataFrame({"date": dates, "value": values}).sort_values("date")
    return ordered.reset_index(drop=True)


def read_gpr(path: Path, cfg: Config) -> pd.DataFrame:
    """Read the calendar-daily GPR levels, including weekend rows."""
    frame = _read_text(path)
    _check_columns(path, frame, GPR_COLUMNS)
    dates = _parse_dates(frame.date, path, "date", allow_blank=False)
    _check_unique_dates(path, dates)
    if (dates != dates.dt.normalize()).any():
        _fail(path, "date must not contain a time component.")
    if not dates.is_monotonic_increasing:
        _fail(path, "date must be sorted ascending.")
    _check_history(path, "gpr.csv", dates, cfg)
    values = {
        column: _parse_numbers(frame[column], path, column, allow_blank=True)
        for column in GPR_COLUMNS[1:]
    }
    if any(values[column].notna().sum() == 0 for column in GPR_COLUMNS[1:]):
        _fail(path, "every GPR column must contain observations.")
    return pd.DataFrame({"date": dates, **values})


def read_intermediate(directory: Path, cfg: Config) -> dict[str, pd.DataFrame]:
    """Read and validate all nine intermediate datasets in documented order."""
    data: dict[str, pd.DataFrame] = {"gold.csv": read_gold(directory / "gold.csv")}
    for name in REQUIRED_FILES:
        if name == "gold.csv":
            continue
        path = directory / name
        if name == "gpr.csv":
            data[name] = read_gpr(path, cfg)
        else:
            data[name] = read_series(path, name, cfg)
    return data


def _manifest_date_range(
    name: str, frame: pd.DataFrame, audit: pd.DataFrame | None
) -> tuple[str, str]:
    """Render the observed date span for the manifest, blank when empty."""
    if name == "gold.csv" and audit is not None:
        # Use resolved target dates; raw gold dates can be malformed or absurd.
        dates = pd.to_datetime(audit["ds"]).dropna()
    elif name == "gold.csv":
        dates = pd.concat([frame.date_a, frame.date_b]).dropna()
    else:
        dates = frame.date.dropna()
    if dates.empty:
        return "", ""
    return (
        pd.Timestamp(dates.min()).date().isoformat(),
        pd.Timestamp(dates.max()).date().isoformat(),
    )


def check_gold_coverage(audit: pd.DataFrame, cfg: Config) -> None:
    """Require at least one resolved gold target on or before ``date_start``."""
    resolved = pd.to_datetime(audit["ds"]).dropna()
    if resolved.empty:
        raise IntermediateDataError("gold.csv: no in-range target dates.")
    start = pd.Timestamp(cfg["date_start"])
    if resolved.min() > start:
        raise IntermediateDataError(
            f"gold.csv: first resolved target {resolved.min().date()} is after the "
            f"configured start {start.date()}."
        )


def complete_month_mask(dates: pd.Series, date_end: object) -> pd.Series:
    """Keep month labels before the month containing ``date_end``.

    The month in progress at the configured end date may be an incomplete
    candle, so DXY drops it exactly as the previous pipeline did.
    """
    periods = pd.DatetimeIndex(dates).to_period("M")
    return pd.Series(periods < pd.Timestamp(date_end).to_period("M"), index=dates.index)


def build_manifest(
    directory: Path,
    data: dict[str, pd.DataFrame],
    audit: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Hash every required intermediate file and record its coverage."""
    rows = []
    for name in REQUIRED_FILES:
        path = directory / name
        if not path.exists():
            raise IntermediateDataError(f"Missing required intermediate dataset: {path}.")
        minimum, maximum = _manifest_date_range(name, data[name], audit)
        rows.append(
            {
                "manifest_version": MANIFEST_VERSION,
                "file": name,
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "rows": len(data[name]),
                "min_date": minimum,
                "max_date": maximum,
            }
        )
    return pd.DataFrame(rows)


def verify_manifest(directory: Path, manifest: pd.DataFrame) -> None:
    """Require a current manifest and unchanged intermediate file contents."""
    required_columns = {
        "manifest_version",
        "file",
        "sha256",
        "rows",
        "min_date",
        "max_date",
    }
    if not required_columns.issubset(manifest.columns):
        raise IntermediateDataError(
            "Prepared data predates the intermediate dataset refactor: "
            "rerun notebook 01 or run python scripts/preprocess_data.py from the repository root."
        )
    versions = set(manifest.manifest_version.astype(str))
    if versions != {MANIFEST_VERSION}:
        raise IntermediateDataError(
            "Prepared data uses an unknown manifest version: rerun notebook 01 or run python scripts/preprocess_data.py from the repository root."
        )
    listed = tuple(manifest.file.astype(str))
    if listed != REQUIRED_FILES:
        raise IntermediateDataError(
            "Source manifest does not list the required intermediate datasets: "
            "rerun notebook 01 or run python scripts/preprocess_data.py from the repository root."
        )
    for row in manifest.itertuples(index=False):
        path = directory / row.file
        if not path.exists():
            raise IntermediateDataError(
                f"Intermediate dataset is missing: {row.file}. "
                "Restore it and rerun notebook 01 or run python scripts/preprocess_data.py from the repository root."
            )
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != row.sha256:
            raise IntermediateDataError(
                f"Intermediate data changed: {row.file}. "
                "Rerun notebook 01 or run python scripts/preprocess_data.py from the repository root, then rebuild model artifacts."
            )
