"""Download ENTSO-E 15-minute wind and solar generation and the TSO forecasts for DE-LU, 2023-2025.

    A75 / A16: actual generation per production type
    A69 / A01: day-ahead wind and solar forecast
    A69 / A40: intraday wind and solar forecast
    A69 / A18: current (latest) wind and solar forecast

Raw responses are cached per month in data/raw/entsoe_gen. The API key is read from ENTSOE_API_KEY
or, if unset, from ~/.entsoe_token.

    python scripts/download_entsoe.py
"""
from __future__ import annotations

import os
import time
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import urlopen

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "data" / "raw" / "entsoe_gen"
API = "https://web-api.tp.entsoe.eu/api"
ZONE = "10Y1001A1001A82H"     # DE-LU bidding zone
QUERIES = {"actual": {"documentType": "A75", "processType": "A16", "in_Domain": ZONE},
           "forecast_da": {"documentType": "A69", "processType": "A01", "in_Domain": ZONE},
           "forecast_id": {"documentType": "A69", "processType": "A40", "in_Domain": ZONE},
           "forecast_current": {"documentType": "A69", "processType": "A18", "in_Domain": ZONE}}
TYPES = {"B16": "solar", "B18": "wind_offshore", "B19": "wind_onshore"}


def token() -> str:
    return os.environ.get("ENTSOE_API_KEY") or (Path.home() / ".entsoe_token").read_text(encoding="utf-8").strip()


def fetch(params: dict, path: Path):
    if path.exists():
        return
    for attempt in range(5):
        try:
            with urlopen(f"{API}?{urlencode(params)}", timeout=180) as r:
                body = r.read()
            break
        except HTTPError as e:
            body = e.read()
            if e.code in (429, 503):
                time.sleep(15 * (attempt + 1))
                continue
            break
        except URLError:
            time.sleep(15 * (attempt + 1))
    else:
        print("failed", path.name, flush=True)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(body)
    time.sleep(0.5)


def main():
    key = token()
    months = pd.date_range("2023-01-01", "2026-01-01", freq="MS")
    for name, q in QUERIES.items():
        for a, b in zip(months[:-1], months[1:]):
            types = TYPES if name == "actual" else {None: None}
            for code in types:
                params = dict(q, securityToken=key, periodStart=a.strftime("%Y%m%d%H%M"), periodEnd=b.strftime("%Y%m%d%H%M"))
                if code:
                    params["psrType"] = code
                tag = f"_{code}" if code else ""
                fetch(params, CACHE / name / f"{a:%Y%m}{tag}.xml")
        print(name, "done", flush=True)


if __name__ == "__main__":
    main()
