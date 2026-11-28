"""Append the latest observations to ``data/intermediate`` from public sources.

Default is a dry run: it fetches, validates overlap compatibility, and prints
what would change. Pass ``--apply`` to write the files, update ``config.json``
and rebuild ``data/processed``.

Source choices and compatibility notes are recorded in
``docs/data_refresh_2026-11-22.md``. Existing rows are preserved as text; only
new rows are appended, plus explicit revisions for the partial DXY month and
revised GPR days.

Usage:
    python scripts/refresh_intermediate.py            # preview
    python scripts/refresh_intermediate.py --apply    # write + rebuild
"""

from __future__ import annotations

import argparse
import io
import json
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
INTERMEDIATE = ROOT / "data/intermediate"
CONFIG = ROOT / "config.json"

TREASURY_URL = (
    "https://home.treasury.gov/resource-center/data-chart-center/interest-rates/"
    "daily-treasury-rates.csv/2026/all?type=daily_treasury_yield_curve"
    "&field_tdr_date_value=2026&page&_format=csv"
)
EIA_BRENT_URL = "https://www.eia.gov/dnav/pet/hist_xls/RBRTEd.xls"
BLS_CPI_URL = "https://api.bls.gov/publicAPI/v1/timeseries/data/"
EFFR_URL = "https://markets.newyorkfed.org/api/rates/unsecured/effr/last/120.json"
YAHOO = {
    "gold.csv": "GC=F",
    "brent.csv": "BZ=F",
    "wti.csv": "CL=F",
    "dxy.csv": "DX-Y.NYB",
}
GPR_URL = "https://www.matteoiacoviello.com/gpr_files/data_gpr_daily_recent.xls"
GPR_COLUMNS = {"GPRD": "gpr", "GPRD_ACT": "gpr_acts", "GPRD_THREAT": "gpr_threats"}


def http_get(url: str, timeout: int = 60) -> bytes:
    """Fetch a URL with curl, retrying once on a transient failure."""
    for attempt in (1, 2):
        result = subprocess.run(
            [
                "curl", "-sL", "--max-time", str(timeout),
                "-A", "Mozilla/5.0", url,
            ],
            capture_output=True,
        )
        if result.returncode == 0 and result.stdout:
            return result.stdout
        if attempt == 2:
            raise RuntimeError(f"Fetch failed ({result.returncode}): {url}")
    raise AssertionError("unreachable")


def fetch_treasury_10y() -> pd.Series:
    """Read the official daily 10-year Treasury constant-maturity par yield."""
    frame = pd.read_csv(io.BytesIO(http_get(TREASURY_URL, timeout=90)))
    frame["Date"] = pd.to_datetime(frame["Date"], format="%m/%d/%Y")
    frame["10 Yr"] = pd.to_numeric(frame["10 Yr"], errors="coerce")
    return frame.dropna(subset=["10 Yr"]).set_index("Date")["10 Yr"].sort_index()


def fetch_effr_monthly() -> pd.Series:
    """Average the NY Fed daily effective fed funds rate into complete months."""
    payload = json.loads(http_get(EFFR_URL))
    frame = pd.DataFrame(payload["refRates"])
    frame["effectiveDate"] = pd.to_datetime(frame["effectiveDate"])
    frame["percentRate"] = pd.to_numeric(frame["percentRate"], errors="coerce")
    frame = frame.dropna().set_index("effectiveDate")["percentRate"].sort_index()
    monthly = frame.resample("MS").mean().round(2)
    return monthly[monthly.index.to_period("M") < pd.Timestamp.today().to_period("M")]


def fetch_bls_cpi() -> pd.Series:
    """Read monthly CPI-U (CUSR0000SA0) from the BLS public API."""
    payload = {
        "seriesid": ["CUSR0000SA0"],
        "startyear": str(pd.Timestamp.today().year - 2),
        "endyear": str(pd.Timestamp.today().year),
    }
    request = subprocess.run(
        [
            "curl", "-sL", "--max-time", "60", "-X", "POST",
            "-H", "Content-Type: application/json",
            "-d", json.dumps(payload), BLS_CPI_URL,
        ],
        capture_output=True,
    )
    if request.returncode != 0 or not request.stdout:
        raise RuntimeError("BLS CPI fetch failed.")
    data = json.loads(request.stdout)["Results"]["series"][0]["data"]
    rows = {}
    for item in data:
        period = str(item["period"])
        if not period.startswith("M") or period == "M13":
            continue
        try:
            value = float(item["value"])
        except (TypeError, ValueError):
            continue
        rows[pd.Timestamp(f"{item['year']}-{period[1:]}-01")] = value
    return pd.Series(rows).sort_index()


def fetch_eia_brent_spot() -> pd.Series:
    """Read the EIA Europe Brent Spot Price FOB workbook (the original source)."""
    frame = pd.read_excel(
        io.BytesIO(http_get(EIA_BRENT_URL, timeout=120)),
        sheet_name="Data 1",
        header=None,
        skiprows=3,
    )
    frame = frame.iloc[:, :2]
    frame.columns = ["date", "value"]
    frame["date"] = pd.to_datetime(frame["date"])
    frame["value"] = pd.to_numeric(frame["value"], errors="coerce")
    return frame.dropna().set_index("date")["value"].sort_index()


def fetch_yahoo(symbol: str, rng: str = "6mo") -> pd.Series:
    """Read a Yahoo chart's daily closes as a date-indexed Series."""
    payload = json.loads(http_get(
        "https://query1.finance.yahoo.com/v8/finance/chart/"
        f"{symbol}?interval=1d&range={rng}"
    ))
    result = payload["chart"]["result"][0]
    timestamps = pd.to_datetime(result["timestamp"], unit="s", utc=True)
    dates = timestamps.tz_convert("America/New_York").normalize().tz_localize(None)
    frame = pd.DataFrame(
        {"date": dates, "close": result["indicators"]["quote"][0]["close"]}
    )
    frame = frame.dropna().drop_duplicates("date")
    return frame.set_index("date")["close"].sort_index()


def fetch_gpr() -> pd.DataFrame:
    """Read the official daily GPR workbook."""
    frame = pd.read_excel(io.BytesIO(http_get(GPR_URL, timeout=120)))
    date_column = "date" if "date" in frame.columns else "Date"
    frame["date"] = pd.to_datetime(frame[date_column])
    data = frame[["date", *GPR_COLUMNS]].rename(columns=GPR_COLUMNS)
    data = data.set_index("date").sort_index()
    return data[~data.index.duplicated(keep="last")]


def read_rows(name: str) -> tuple[list[str], dict[pd.Timestamp, str]]:
    """Read an intermediate CSV as raw lines keyed by ISO date, plus the header."""
    lines = (INTERMEDIATE / name).read_text(encoding="utf-8").splitlines()
    header, body = lines[0], lines[1:]
    rows = {}
    for line in body:
        iso = line.split(",", 1)[0]
        rows[pd.Timestamp(iso)] = line
    return [header], rows


def write_rows(name: str, header: list[str], rows: dict[pd.Timestamp, str]) -> None:
    """Write header plus date-sorted lines, preserving untouched rows exactly."""
    ordered = [rows[key] for key in sorted(rows)]
    (INTERMEDIATE / name).write_text(
        "\n".join([header[0], *ordered]) + "\n", encoding="utf-8"
    )


def span_rows(name: str) -> tuple[pd.Timestamp, pd.Timestamp]:
    """Return the first and last observation date in an intermediate file."""
    if name == "gold.csv":
        lines = (INTERMEDIATE / name).read_text(encoding="utf-8").splitlines()[1:]
        return pd.Timestamp(lines[0].split(",")[2]), pd.Timestamp(lines[-1].split(",")[2])
    dates = pd.read_csv(INTERMEDIATE / name, usecols=["date"], parse_dates=["date"])["date"]
    return dates.min(), dates.max()


def describe_overlap(name: str, source: pd.Series) -> tuple[int, float, int]:
    """Compare a source against existing rows on their common dates."""
    existing = pd.read_csv(
        INTERMEDIATE / name, usecols=["date", "value"], parse_dates=["date"]
    ).set_index("date")["value"]
    common = source.index.intersection(existing.index)
    diff = (source.loc[common] - existing.loc[common]).abs()
    return len(common), float(diff.max()) if len(common) else float("nan"), int((diff > 1e-9).sum())


def append_series(
    name: str,
    source: pd.Series,
    *,
    decimals: int,
    fill_gap: bool = False,
) -> list[pd.Timestamp]:
    """Append source dates newer than the file's last row (optionally fill a gap)."""
    header, rows = read_rows(name)
    existing = sorted(rows)
    last = existing[-1]
    start = existing[-2] if fill_gap and len(existing) > 1 else last
    new_dates = [date for date in source.index if date > start and date not in rows]
    for date in new_dates:
        value = float(source.loc[date])
        rows[date] = f"{date.date().isoformat()},{value:.{decimals}f}"
    write_rows(name, header, rows)
    return new_dates


def append_gold(basis: float) -> list[pd.Timestamp]:
    """Append COMEX closes in the Kitco spot scale using the last observed basis."""
    path = INTERMEDIATE / "gold.csv"
    lines = path.read_text(encoding="utf-8").splitlines()
    last_fields = lines[-1].split(",")
    last_row = int(last_fields[0])
    last_date = pd.Timestamp(last_fields[2])
    closes = fetch_yahoo(YAHOO["gold.csv"])
    new_dates = [date for date in closes.index if date > last_date]
    for offset, date in enumerate(new_dates, start=1):
        price = round(float(closes.loc[date]) - basis, 1)
        lines.append(
            f"{last_row + offset},{date.date().isoformat()},{date.date().isoformat()},"
            f"{date.strftime('%d.%m.%Y')},{date.date().isoformat()} 00:00:00,{price:.1f}"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return new_dates


def update_dxy() -> tuple[float, list[str]]:
    """Correct the in-progress month label to the true month-end close."""
    header, rows = read_rows("dxy.csv")
    closes = fetch_yahoo(YAHOO["dxy.csv"])
    month_end = closes.groupby(closes.index.to_period("M")).last()
    notes = []
    for date in sorted(rows):
        period = date.to_period("M")
        if period not in month_end.index:
            continue
        # A label is complete once the month has ended in the source.
        if closes.index.max().to_period("M") <= period:
            continue
        value = float(month_end.loc[period])
        old = float(rows[date].split(",")[1])
        if abs(value - old) > 0.01:
            rows[date] = f"{date.date().isoformat()},{value:.2f}"
            notes.append(f"{date.date()} {old:.2f} -> {value:.2f}")
    write_rows("dxy.csv", header, rows)
    return float(month_end.iloc[-1]), notes


def update_gpr() -> tuple[int, int]:
    """Append new GPR days and refresh revised overlapping days."""
    header, rows = read_rows("gpr.csv")
    source = fetch_gpr()
    revised = 0
    for date in sorted(rows):
        if date not in source.index:
            continue
        values = source.loc[date]
        old = rows[date].split(",")[1:]
        new = [
            repr(float(values["gpr"])),
            repr(float(values["gpr_acts"])),
            repr(float(values["gpr_threats"])),
        ]
        if any(abs(float(a) - float(b)) > 1e-6 for a, b in zip(old, new)):
            rows[date] = f"{date.date().isoformat()}," + ",".join(new)
            revised += 1
    appended = 0
    for date in source.index:
        if date > max(rows):
            values = source.loc[date]
            rows[date] = (
                f"{date.date().isoformat()},"
                + ",".join(
                    repr(float(values[column]))
                    for column in ("gpr", "gpr_acts", "gpr_threats")
                )
            )
            appended += 1
    write_rows("gpr.csv", header, rows)
    return revised, appended


def backup() -> Path:
    """Copy the current intermediate directory and config before writing."""
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d_%H%M%S")
    destination = ROOT / "data" / f"intermediate_backup_{stamp}"
    shutil.copytree(INTERMEDIATE, destination)
    shutil.copy2(CONFIG, destination / "config.json")
    return destination


def main() -> None:
    """Preview or apply the refresh, then optionally rebuild processed data."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apply", action="store_true", help="Write files and rebuild.")
    parser.add_argument(
        "--no-rebuild", action="store_true", help="With --apply, do not run preprocessing."
    )
    args = parser.parse_args()

    print("Cutoffs and source availability")
    for name in ("gold.csv", "yield10.csv", "dxy.csv", "fedfunds.csv", "cpi.csv",
                 "brent.csv", "wti.csv", "brent_spot.csv", "gpr.csv"):
        first, last = span_rows(name)
        print(f"  {name:14} {first.date()} .. {last.date()}")

    print("\nCompatibility on overlapping dates")
    sources = {
        "yield10.csv": fetch_treasury_10y(),
        "fedfunds.csv": fetch_effr_monthly(),
        "cpi.csv": fetch_bls_cpi(),
        "brent_spot.csv": fetch_eia_brent_spot(),
    }
    for name, series in sources.items():
        count, maximum, differing = describe_overlap(name, series)
        print(
            f"  {name:14} common={count:5d} max_abs_diff={maximum:.6f} "
            f"differing={differing}"
        )
    yahoo = {name: fetch_yahoo(symbol) for name, symbol in YAHOO.items()}
    for name in ("brent.csv", "wti.csv"):
        count, maximum, differing = describe_overlap(name, yahoo[name])
        print(
            f"  {name:14} common={count:5d} max_abs_diff={maximum:.6f} "
            f"differing={differing}"
        )

    gold_existing = pd.read_csv(
        INTERMEDIATE / "gold.csv", parse_dates=["date_b"]
    ).dropna(subset=["date_b"]).set_index("date_b")["price"]
    gc = yahoo["gold.csv"]
    common = gc.index.intersection(gold_existing.index)
    basis = float(gc.loc[common.max()] - gold_existing.loc[common.max()])
    print(
        f"  gold.csv       overlap={len(common)} basis_on_{common.max().date()}="
        f"{basis:+.2f} USD (spot vs Dec-26 COMEX)"
    )

    gpr = fetch_gpr()
    existing_gpr = pd.DatetimeIndex(list(read_rows("gpr.csv")[1]))
    print(
        f"  gpr.csv        source={gpr.index.min().date()} .. {gpr.index.max().date()} "
        f"new={len(gpr.index.difference(existing_gpr))}"
    )

    print("\nPlanned changes")
    for name, series, decimals, fill in (
        ("yield10.csv", sources["yield10.csv"], 3, False),
        ("fedfunds.csv", sources["fedfunds.csv"], 2, False),
        ("cpi.csv", sources["cpi.csv"], 3, False),
        ("brent_spot.csv", sources["brent_spot.csv"], 2, False),
        ("brent.csv", yahoo["brent.csv"], 2, True),
        ("wti.csv", yahoo["wti.csv"], 2, True),
    ):
        _, last = span_rows(name)
        new = [date for date in series.index if date > last]
        print(f"  {name:14} append {len(new):3d} rows ({new[0].date() if new else '-'} .. {new[-1].date() if new else '-'})")
    gold_last = span_rows("gold.csv")[1]
    gold_new = [date for date in gc.index if date > gold_last]
    print(f"  gold.csv       append {len(gold_new):3d} rows ({gold_new[0].date()} .. {gold_new[-1].date()})")
    print("  dxy.csv        revise the last completed month label if needed")
    print("  gpr.csv        append new days and revise overlapping values")
    print(f"  config.json    date_end -> {gold_new[-1].date()}")

    if not args.apply:
        print("\nDry run only. Re-run with --apply to write and rebuild.")
        return

    destination = backup()
    print(f"\nBacked up to {destination}")

    append_series("yield10.csv", sources["yield10.csv"], decimals=3)
    append_series("fedfunds.csv", sources["fedfunds.csv"], decimals=2)
    append_series("cpi.csv", sources["cpi.csv"], decimals=3)
    append_series("brent_spot.csv", sources["brent_spot.csv"], decimals=2)
    append_series("brent.csv", yahoo["brent.csv"], decimals=2, fill_gap=True)
    append_series("wti.csv", yahoo["wti.csv"], decimals=2, fill_gap=True)
    append_gold(basis)
    _, dxy_notes = update_dxy()
    revised, appended = update_gpr()
    print(f"GPR revised {revised} days, appended {appended} days")
    for note in dxy_notes:
        print(f"DXY corrected {note}")

    with CONFIG.open(encoding="utf-8") as handle:
        config = json.load(handle)
    config["date_end"] = gold_new[-1].date().isoformat()
    CONFIG.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    print(f"config.json date_end -> {config['date_end']}")

    if not args.no_rebuild:
        from model_lib.preprocessing import preprocess

        panel, _, _, _ = preprocess()
        print(f"Rebuilt panel: {panel.shape[0]} rows, {panel.y.notna().sum()} targets")


if __name__ == "__main__":
    main()
