"""Quarter-hourly day-ahead price, ID-AEP and reBAP (UTC, labelled by quarter-hour start), read from cached raw files.

data/raw/prices/rebap/YYYY-MM.csv and idaep/YYYY-MM.csv: netztransparenz.de WebAPI exports (UTC, German decimals).
data/raw/prices/smard_price/*.json: SMARD hourly day-ahead price DE-LU (filter 4169). SMARD gives hourly values;
each applies to its four quarter-hours (the day-ahead auction was hourly until the end of September 2025;
afterwards the hourly figure stands in for the quarter-hour prices).
"""
from __future__ import annotations

import io
import json
from pathlib import Path

import pandas as pd

RAW = Path(__file__).resolve().parents[1] / "data" / "raw" / "prices"


def _number(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s.astype(str).str.strip().str.replace(".", "", regex=False).str.replace(",", ".", regex=False),
                         errors="coerce")


def parse_rebap(text: str) -> pd.DataFrame:
    df = pd.read_csv(io.StringIO(text), sep=";", dtype=str)
    assert (df["Zeitzone"].str.upper() == "UTC").all()
    idx = pd.to_datetime(df["Datum"] + " " + df["von"], format="%d.%m.%Y %H:%M", utc=True)
    short = next(c for c in df.columns if "unterdeckt" in c.lower())
    long_ = next(c for c in df.columns if "berdeckt" in c.lower() and c != short)
    return pd.DataFrame({"short": _number(df[short]).to_numpy(), "long": _number(df[long_]).to_numpy()}, index=idx)


def parse_idaep(text: str) -> pd.Series:
    df = pd.read_csv(io.StringIO(text), sep=";", dtype=str)
    c = list(df.columns)
    idx = pd.to_datetime(df[c[0]] + " " + df[c[1]], format="%Y-%m-%d %H:%M", utc=True)
    return pd.Series(_number(df[c[-1]]).to_numpy(), index=idx, name="id")


def load(raw: Path = RAW) -> pd.DataFrame:
    def months(name, parse):
        s = pd.concat([parse(f.read_text(encoding="utf-8")) for f in sorted((raw / name).glob("*.csv"))])
        return s[~s.index.duplicated()].sort_index()

    rows = []
    for f in sorted((raw / "smard_price").glob("*.json")):
        rows += [(t, v) for t, v in json.loads(f.read_text(encoding="utf-8"))["series"] if v is not None]
    h = pd.Series({pd.Timestamp(t, unit="ms", tz="UTC"): v for t, v in rows}).sort_index()
    out = pd.concat([months("rebap", parse_rebap), months("idaep", parse_idaep)], axis=1)
    out["da"] = h.reindex(out.index.floor("h")).to_numpy()
    return out
