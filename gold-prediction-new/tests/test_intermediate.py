"""Regression tests for the intermediate dataset readers and data identity."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from model_lib.artifacts.registry import (
    is_current_data_identity,
    load_data_identity_aliases,
    prepared_digest,
)
from model_lib.preprocessing.availability import available_series
from model_lib.preprocessing.intermediate import (
    GOLD_COLUMNS,
    REQUIRED_FILES,
    IntermediateDataError,
    check_gold_coverage,
    complete_month_mask,
    parse_gold_date,
    read_gold,
    read_gpr,
    read_series,
    verify_manifest,
)
from model_lib.preprocessing.validation import clean_gold


def write_csv(path: Path, columns, rows) -> Path:
    """Write a small CSV fixture with the exact documented header."""
    pd.DataFrame(rows, columns=columns).to_csv(path, index=False)
    return path


def cfg(start="2024-01-01", end="2024-03-31"):
    """Minimal config for reader tests."""
    return {"date_start": start, "date_end": end, "target_bounds": [500, 10000]}


def test_header_must_match_exactly(tmp_path):
    path = write_csv(tmp_path / "brent.csv", ("date", "value"), [("2023-12-01", "70")])
    frame = pd.read_csv(path, dtype=str)
    frame = frame.rename(columns={"value": "price"})
    frame.to_csv(path, index=False)
    with pytest.raises(IntermediateDataError, match="brent.csv: invalid header"):
        read_series(path, "brent.csv", cfg())


def test_dates_must_be_strict_iso(tmp_path):
    for bad in ("2024-1-02", "2024-02-30", "02/01/2024"):
        path = write_csv(tmp_path / "brent.csv", ("date", "value"), [(bad, "70")])
        with pytest.raises(IntermediateDataError, match="YYYY-MM-DD|impossible"):
            read_series(path, "brent.csv", cfg())


def test_numbers_must_be_plain(tmp_path):
    for bad in ("1,234.5", "$70", "70%"):
        path = write_csv(tmp_path / "brent.csv", ("date", "value"), [("2023-12-01", bad)])
        with pytest.raises(IntermediateDataError, match="plain number"):
            read_series(path, "brent.csv", cfg())


def test_duplicate_dates_are_rejected(tmp_path):
    path = write_csv(
        tmp_path / "wti.csv",
        ("date", "value"),
        [("2023-12-01", "70"), ("2023-12-01", "71")],
    )
    with pytest.raises(IntermediateDataError, match="duplicate observation dates"):
        read_series(path, "wti.csv", cfg())


def test_market_series_reject_weekend_rows(tmp_path):
    path = write_csv(
        tmp_path / "yield10.csv", ("date", "value"), [("2023-12-02", "4.1")]
    )
    with pytest.raises(IntermediateDataError, match="trading-day observations"):
        read_series(path, "yield10.csv", cfg())


def test_gpr_allows_weekends_and_requires_history(tmp_path):
    path = write_csv(
        tmp_path / "gpr.csv",
        ("date", "gpr", "gpr_acts", "gpr_threats"),
        [("2024-01-06", "100", "60", "40"), ("2024-01-07", "101", "61", "40")],
    )
    with pytest.raises(IntermediateDataError, match="history is required"):
        read_gpr(path, cfg())


def test_cpi_requires_contiguous_months_but_allows_blank_values(tmp_path):
    rows = [("2022-01-01", "300"), ("2022-02-01", "301"), ("2022-04-01", "303")]
    path = write_csv(tmp_path / "cpi.csv", ("date", "value"), rows)
    with pytest.raises(IntermediateDataError, match="missing month"):
        read_series(path, "cpi.csv", cfg())

    rows = [(f"{year}-{month:02d}-01", "300") for year in (2022,) for month in range(1, 13)]
    rows.append(("2023-01-01", ""))
    rows.extend((f"2023-{month:02d}-01", "301") for month in range(2, 13))
    path = write_csv(tmp_path / "cpi.csv", ("date", "value"), rows)
    frame = read_series(path, "cpi.csv", cfg())
    assert frame.value.isna().sum() == 1


def test_gold_coverage_requires_a_target_at_the_configured_start():
    late = pd.DataFrame({"ds": pd.to_datetime(["2024-01-02"])})
    with pytest.raises(IntermediateDataError, match="configured start"):
        check_gold_coverage(late, cfg())
    check_gold_coverage(pd.DataFrame({"ds": pd.to_datetime(["2023-12-01"])}), cfg())


def test_dxy_completion_rule_drops_the_end_month():
    dates = pd.Series(pd.to_datetime(["2026-08-01", "2026-09-01", "2026-10-01"]))
    mask = complete_month_mask(dates, "2026-10-26")
    assert mask.tolist() == [True, True, False]


def test_gold_requires_raw_text_for_parsed_dates(tmp_path):
    path = write_csv(
        tmp_path / "gold.csv",
        GOLD_COLUMNS,
        [(4, "2024-01-02", "2024-01-02", "", "", "2000")],
    )
    with pytest.raises(IntermediateDataError, match="parsed date but blank date_a_raw"):
        read_gold(path)


def gold_frame():
    """A small gold frame covering every quarantine reason."""
    dates = [
        "2024-01-06",  # Saturday
        "2024-01-08",
        "2024-01-08",
        "2024-01-09",
        "2024-01-09",
        "2024-01-10",
        "2024-01-11",
        None,
    ]
    prices = [2000, 2000, 2001, 2000, 2000, 100, np.nan, 2000]
    return pd.DataFrame(
        {
            "source_row": range(4, 4 + len(dates)),
            "date_a": pd.to_datetime(dates),
            "date_b": pd.to_datetime(dates),
            "date_a_raw": [date or "" for date in dates],
            "date_b_raw": [date or "" for date in dates],
            "price": prices,
        }
    )


def test_clean_gold_preserves_every_reason_and_source_row():
    clean, audit = clean_gold(gold_frame(), cfg())
    reasons = audit.set_index("source_row").reason.to_dict()
    assert reasons[4] == "weekend_requires_review"
    assert reasons[5] == "conflicting_duplicate_requires_review"
    assert reasons[6] == "conflicting_duplicate_requires_review"
    assert reasons[7] == ""
    assert reasons[8] == "exact_target_duplicate"
    assert reasons[9] == "missing_or_out_of_bounds_target"
    assert reasons[10] == "missing_or_out_of_bounds_target"
    assert reasons[11] == "unresolved_date"
    assert list(audit.columns) == [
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
    assert list(clean.index) == [pd.Timestamp("2024-01-09")]


def test_gold_date_resolution_rules():
    frame = gold_frame()
    frame.loc[0, "date_b"] = pd.NaT
    frame.loc[1, "date_a"] = pd.NaT
    _clean, audit = clean_gold(frame, cfg())
    resolutions = audit.set_index("source_row").date_resolution.to_dict()
    assert resolutions[4] == "recovered_from_first_date_column"
    assert resolutions[5] == "second_date_column"


def test_availability_prefers_the_last_trading_observation():
    calendar = pd.bdate_range("2024-01-08", periods=2)
    values, age = available_series(
        [10.0, 11.0],
        ["2024-01-05", "2024-01-06"],
        ["2024-01-08", "2024-01-08"],
        calendar,
        30,
    )
    assert values.iloc[0] == 10.0
    assert age.iloc[0] == 3


def manifest_for(tmp_path: Path, contents: dict[str, bytes]) -> pd.DataFrame:
    rows = []
    for name in REQUIRED_FILES:
        payload = contents.get(name, b"x")
        (tmp_path / name).write_bytes(payload)
        rows.append(
            {
                "manifest_version": "2",
                "file": name,
                "sha256": hashlib.sha256(payload).hexdigest(),
                "rows": 1,
                "min_date": "",
                "max_date": "",
            }
        )
    return pd.DataFrame(rows)


def test_manifest_detects_legacy_schema_missing_file_and_changes(tmp_path):
    manifest = manifest_for(tmp_path, {})
    verify_manifest(tmp_path, manifest)

    legacy = manifest.drop(columns=["manifest_version"])
    with pytest.raises(IntermediateDataError, match="predates"):
        verify_manifest(tmp_path, legacy)

    (tmp_path / "gold.csv").unlink()
    with pytest.raises(IntermediateDataError, match="missing"):
        verify_manifest(tmp_path, manifest)

    manifest = manifest_for(tmp_path, {})
    (tmp_path / "cpi.csv").write_bytes(b"changed")
    with pytest.raises(IntermediateDataError, match="Intermediate data changed"):
        verify_manifest(tmp_path, manifest)


def test_identity_alias_accepts_only_the_mapped_digest(tmp_path):
    processed = tmp_path / "data/processed"
    processed.mkdir(parents=True)
    for name in ("panel.csv", "features.csv", "config_snapshot.json", "source_manifest.csv"):
        (processed / name).write_text(name)

    current = prepared_digest(tmp_path)
    aliases = {"legacy-digest": current}
    assert is_current_data_identity(tmp_path, current, aliases)
    assert is_current_data_identity(tmp_path, "legacy-digest", aliases)
    assert not is_current_data_identity(tmp_path, "other-digest", aliases)
    assert not is_current_data_identity(tmp_path, "legacy-digest", {"legacy-digest": "x"})


def test_identity_alias_file_is_valid_json():
    aliases = load_data_identity_aliases()
    assert isinstance(aliases, dict)
    for key, value in aliases.items():
        assert len(key) == 64 and len(value) == 64
        int(key, 16)
        int(value, 16)


def test_gold_date_parser_still_supports_documented_formats():
    assert parse_gold_date("31.10..2017") == pd.Timestamp("2017-10-31")
    assert pd.isna(parse_gold_date("22.08.20232"))
    assert pd.isna(parse_gold_date("01/00/1900"))
