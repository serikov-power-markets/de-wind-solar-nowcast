"""Raw data to 15-minute tables (UTC).

ENTSO-E (DE-LU): actual wind onshore, wind offshore and solar generation (A75), and the TSO forecasts for wind and
solar: day-ahead (A69/A01), intraday (A69/A40) and current (A69/A18).
DWD: 10-minute station observations, mean wind speed FF_10 (m/s) and global radiation GS_10 (J/cm2 per 10 min),
averaged over all reporting stations into one German series, then onto the 15-minute grid.

    python -m nowcast.data
"""
from __future__ import annotations

import io
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
DERIVED = ROOT / "data" / "derived"
TYPES = {"B16": "solar", "B18": "wind_offshore", "B19": "wind_onshore"}
STEP = {"PT15M": 15, "PT30M": 30, "PT60M": 60}


def _tag(e):
    return e.tag.split("}", 1)[-1]


def _child(e, name):
    for c in e:
        if _tag(c) == name:
            return c
    return None


def parse_entsoe(xml: bytes) -> pd.DataFrame:
    """Long table: time (UTC), type, value (MW). Curve type A03 repeats the last value over missing positions."""
    root = ET.fromstring(xml)
    if _tag(root) == "Acknowledgement_MarketDocument":
        return pd.DataFrame(columns=["time", "type", "value"])
    rows = []
    for ts in (c for c in root if _tag(c) == "TimeSeries"):
        psr = next((e.text for e in ts.iter() if _tag(e) == "psrType"), None)
        if psr not in TYPES:
            continue
        # A75 marks consumption of a type with an outBiddingZone; keep generation only
        if any(_tag(e) == "outBiddingZone_Domain.mRID" for e in ts):
            continue
        curve = next((e.text for e in ts.iter() if _tag(e) == "curveType"), "A01")
        for period in (c for c in ts if _tag(c) == "Period"):
            ti = _child(period, "timeInterval")
            start = pd.Timestamp(_child(ti, "start").text)
            end = pd.Timestamp(_child(ti, "end").text)
            minutes = STEP[_child(period, "resolution").text]
            n = int((end - start) / pd.Timedelta(minutes=minutes))
            vals = np.full(n, np.nan)
            for pt in (c for c in period if _tag(c) == "Point"):
                pos = int(_child(pt, "position").text)
                vals[pos - 1] = float(_child(pt, "quantity").text)
            if curve == "A03":
                vals = pd.Series(vals).ffill().to_numpy()
            idx = pd.date_range(start, periods=n, freq=f"{minutes}min")
            rows.append(pd.DataFrame({"time": idx, "type": TYPES[psr], "value": vals}))
    return pd.concat(rows) if rows else pd.DataFrame(columns=["time", "type", "value"])


def entsoe_table(folder: Path, name: str) -> pd.DataFrame:
    parts = [parse_entsoe(f.read_bytes()) for f in sorted(folder.glob("*.xml"))]
    long = pd.concat(parts)
    wide = long.pivot_table(index="time", columns="type", values="value", aggfunc="mean")
    wide = wide.resample("15min").mean().ffill(limit=3)     # an hourly value holds for its four quarter-hours
    return wide.add_prefix(f"{name}_")


def parse_dwd(zbytes: bytes, column: str) -> pd.Series:
    z = zipfile.ZipFile(io.BytesIO(zbytes))
    name = next(n for n in z.namelist() if n.startswith("produkt"))
    df = pd.read_csv(io.BytesIO(z.read(name)), sep=";", skipinitialspace=True, usecols=["MESS_DATUM", column],
                     dtype={"MESS_DATUM": str}, na_values=[-999])
    t = pd.to_datetime(df["MESS_DATUM"], format="%Y%m%d%H%M", utc=True)
    return pd.Series(df[column].to_numpy(dtype=float), index=t)


def dwd_mean(folder: Path, column: str, start="2022-12-01", end="2026-01-01") -> pd.DataFrame:
    """Mean and count over stations on the 10-minute grid."""
    grid = pd.date_range(start, end, freq="10min", tz="UTC", inclusive="left")
    total = np.zeros(len(grid))
    count = np.zeros(len(grid))
    for f in sorted(folder.glob("*.zip")):
        s = parse_dwd(f.read_bytes(), column)
        s = s[~s.index.duplicated()].reindex(grid)
        ok = s.notna().to_numpy()
        total[ok] += s.to_numpy()[ok]
        count[ok] += 1
    return pd.DataFrame({"mean": np.where(count > 0, total / np.maximum(count, 1), np.nan), "stations": count}, index=grid)


def to_quarter_hour(ten: pd.Series) -> pd.Series:
    """10-minute values (each the mean of the 10 minutes before its stamp) to quarter-hour means ending at the label.
    Every 5-minute slot takes the value of the 10-minute interval that contains it, then three slots are averaged."""
    grid = pd.date_range(ten.index[0] - pd.Timedelta(minutes=5), ten.index[-1], freq="5min")
    five = ten.reindex(grid).bfill(limit=1)
    return five.resample("15min", label="right", closed="right").mean()


def build() -> pd.DataFrame:
    DERIVED.mkdir(parents=True, exist_ok=True)
    e = RAW / "entsoe_gen"
    tables = [entsoe_table(e / "actual", "actual"), entsoe_table(e / "forecast_da", "da"),
              entsoe_table(e / "forecast_id", "id"), entsoe_table(e / "forecast_current", "cur")]
    df = pd.concat(tables, axis=1)
    wind = dwd_mean(RAW / "dwd_wind", "FF_10")
    sun = dwd_mean(RAW / "dwd_solar", "GS_10")
    df["dwd_wind"] = to_quarter_hour(wind["mean"]).reindex(df.index)
    df["dwd_wind_stations"] = to_quarter_hour(wind["stations"]).reindex(df.index)
    # J/cm2 per 10 minutes to W/m2
    df["dwd_ghi"] = (to_quarter_hour(sun["mean"]) * 1e4 / 600).reindex(df.index)
    df["dwd_ghi_stations"] = to_quarter_hour(sun["stations"]).reindex(df.index)
    df = df.loc["2023-01-01":"2025-12-31 23:45"]
    df.to_pickle(DERIVED / "quarter_hours.pkl")
    return df


if __name__ == "__main__":
    d = build()
    print(d.describe().T.round(1).to_string())
    print(d.isna().mean().round(4).to_string())
