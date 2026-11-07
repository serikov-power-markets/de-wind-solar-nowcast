"""Download DWD 10-minute wind and solar station observations (historical files ending in 2025).

Files go to data/raw/dwd_wind and data/raw/dwd_solar; finished files are skipped.

    python scripts/download_dwd.py
"""
from __future__ import annotations

import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen, urlretrieve

ROOT = Path(__file__).resolve().parents[1]
BASE = "https://opendata.dwd.de/climate_environment/CDC/observations_germany/climate/10_minutes"
VARS = {"wind": "dwd_wind", "solar": "dwd_solar"}


def listing(url: str) -> list[str]:
    with urlopen(url, timeout=120) as r:
        html = r.read().decode("latin-1")
    return re.findall(r'href="([^"]+\.(?:zip|txt|pdf))"', html)


def get(url: str, path: Path):
    if path.exists() and path.stat().st_size > 0:
        return
    for attempt in range(4):
        try:
            urlretrieve(url, path)
            return
        except Exception:
            time.sleep(5 * (attempt + 1))
    print("failed", url, flush=True)


def main():
    for var, folder in VARS.items():
        out = ROOT / "data" / "raw" / folder
        out.mkdir(parents=True, exist_ok=True)
        files = [f for f in listing(f"{BASE}/{var}/historical/")
                 if f.endswith("_hist.zip") and re.search(r"_(\d{8})_2025\d{4}_hist", f)]
        extra = [f for f in listing(f"{BASE}/{var}/historical/") if f.endswith(".txt") or f.endswith(".pdf")]
        jobs = [(f"{BASE}/{var}/historical/{f}", out / f) for f in files + extra]
        print(var, "files", len(files), flush=True)
        with ThreadPoolExecutor(4) as ex:
            for i, _ in enumerate(ex.map(lambda j: get(*j), jobs)):
                if i % 50 == 0:
                    print(var, i, "/", len(jobs), flush=True)
        print(var, "done", flush=True)


if __name__ == "__main__":
    main()
