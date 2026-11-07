"""Intraday correction of the TSO day-ahead forecast for German wind and solar, 15 minutes to 6 hours ahead.

At issue time t the forecaster knows generation and DWD observations up to the quarter-hour ending at t (published
with one quarter-hour delay, so the last value used is the one ending at t - 15 min) and the day-ahead forecast for the
whole day. The model predicts the day-ahead error at t + h; the nowcast is the day-ahead forecast plus that error.
Training: targets in 2023-2024. Test: targets in 2025.

    python -m nowcast.model
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DERIVED = ROOT / "data" / "derived"
OUT = ROOT / "results"
TARGETS = ("wind_onshore", "wind_offshore", "solar")
HORIZONS = {1: "15 min", 2: "30 min", 4: "1 h", 8: "2 h", 16: "4 h", 24: "6 h"}
LAG = 1                       # quarter-hours of publication delay
TEST_FROM = "2025-01-01"
SEED = 3
LAT, LON = 51.0, 10.0         # centre of Germany, for the sun's elevation


def sun_elevation(t: pd.DatetimeIndex) -> np.ndarray:
    """Approximate solar elevation (radians) at LAT, LON for UTC times."""
    doy = t.day_of_year.to_numpy()
    hours = t.hour.to_numpy() + t.minute.to_numpy() / 60
    decl = np.deg2rad(23.44) * np.sin(2 * np.pi * (284 + doy) / 365)
    hour_angle = np.deg2rad(15 * (hours + LON / 15 - 12))
    lat = np.deg2rad(LAT)
    return np.arcsin(np.sin(lat) * np.sin(decl) + np.cos(lat) * np.cos(decl) * np.cos(hour_angle))


def frame(df: pd.DataFrame, k: str, h: int) -> pd.DataFrame:
    """One row per issue time i: features from data up to i - LAG, target at i + h."""
    a, da = df[f"actual_{k}"], df[f"da_{k}"]
    err = a - da
    known = lambda s, back=0: s.shift(LAG + back)        # value of the quarter-hour ending LAG + back steps before i
    ahead = lambda s: s.shift(-h)
    target_time = df.index + pd.Timedelta(minutes=15 * h)
    elev = sun_elevation(target_time)
    elev_now = sun_elevation(df.index)
    clear_now = 1000 * np.clip(np.sin(elev_now), 0, None) ** 1.2
    x = pd.DataFrame({
        "err_0": known(err), "err_1": known(err, 1), "err_2": known(err, 2), "err_4": known(err, 4),
        "err_mean_1h": known(err.rolling(4).mean()), "err_mean_3h": known(err.rolling(12).mean()),
        "actual_0": known(a), "actual_change_1h": known(a) - known(a, 4),
        "da_target": ahead(da), "da_change": ahead(da) - known(da),
        "dwd_wind": known(df["dwd_wind"]), "dwd_wind_change_1h": known(df["dwd_wind"]) - known(df["dwd_wind"], 4),
        "dwd_ghi": known(df["dwd_ghi"]), "dwd_ghi_change_1h": known(df["dwd_ghi"]) - known(df["dwd_ghi"], 4),
        "clear_sky_index": known(df["dwd_ghi"]) / np.maximum(pd.Series(clear_now, index=df.index).shift(LAG), 50),
        "sun_target": np.sin(elev), "sun_now": np.sin(elev_now),
        "hour_sin": np.sin(2 * np.pi * target_time.hour / 24), "hour_cos": np.cos(2 * np.pi * target_time.hour / 24),
        "doy_sin": np.sin(2 * np.pi * target_time.day_of_year / 365.25), "doy_cos": np.cos(2 * np.pi * target_time.day_of_year / 365.25),
    }, index=df.index)
    x["y"] = ahead(err)
    x["actual_target"] = ahead(a)
    x["id_target"] = ahead(df[f"id_{k}"])
    x["cur_target"] = ahead(df[f"cur_{k}"])
    x["target_time"] = target_time
    return x


FEATURES = ["err_0", "err_1", "err_2", "err_4", "err_mean_1h", "err_mean_3h", "actual_0", "actual_change_1h", "da_target",
            "da_change", "dwd_wind", "dwd_wind_change_1h", "dwd_ghi", "dwd_ghi_change_1h", "clear_sky_index", "sun_target",
            "sun_now", "hour_sin", "hour_cos", "doy_sin", "doy_cos"]


def evaluate(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows, preds = [], []
    for k in TARGETS:
        for h, label in HORIZONS.items():
            x = frame(df, k, h).dropna(subset=["y", "err_0", "da_target", "actual_target"])
            train = x[x["target_time"] < pd.Timestamp(TEST_FROM, tz="UTC")]
            test = x[x["target_time"] >= pd.Timestamp(TEST_FROM, tz="UTC")]
            ridge = make_pipeline(StandardScaler(), Ridge(alpha=1.0)).fit(train[FEATURES].fillna(0), train["y"])
            gbm = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05, l2_regularization=1.0,
                                                random_state=SEED).fit(train[FEATURES], train["y"])
            truth = test["actual_target"]
            methods = {
                "TSO day-ahead": test["da_target"],
                "day-ahead + persisted error": test["da_target"] + test["err_0"],
                "persistence of generation": test["actual_0"],
                "ridge correction": test["da_target"] + ridge.predict(test[FEATURES].fillna(0)),
                "boosting correction": test["da_target"] + gbm.predict(test[FEATURES]),
                "TSO intraday (reference)": test["id_target"],
                "TSO current (reference)": test["cur_target"],
            }
            base = np.abs(truth - methods["TSO day-ahead"]).mean()
            day = test["sun_target"] > 0.05 if k == "solar" else pd.Series(True, index=test.index)
            for name, p in methods.items():
                ok = p.notna()
                mae = np.abs(truth[ok] - p[ok]).mean()
                rows.append({"target": k, "horizon": label, "steps": h, "method": name, "mae_mw": mae,
                             "rmse_mw": float(np.sqrt(((truth[ok] - p[ok]) ** 2).mean())),
                             "skill_vs_day_ahead": 1 - mae / base, "coverage": float(ok.mean()),
                             "mae_mw_daylight": np.abs(truth[ok & day] - p[ok & day]).mean()})
            preds.append(pd.DataFrame({"target": k, "steps": h, "time": test["target_time"].to_numpy(), "actual": truth.to_numpy(),
                                       "day_ahead": test["da_target"].to_numpy(), "boosting": methods["boosting correction"].to_numpy()}))
            print(k, label, {r["method"]: round(r["mae_mw"], 1) for r in rows[-len(methods):]}, flush=True)
    return pd.DataFrame(rows), pd.concat(preds)


def main() -> dict:
    OUT.mkdir(exist_ok=True)
    df = pd.read_pickle(DERIVED / "quarter_hours.pkl")
    res, preds = evaluate(df)
    res.to_csv(OUT / "mae_by_horizon.csv", index=False, float_format="%.4f")
    preds.to_pickle(DERIVED / "test_predictions.pkl")
    info = {"quarter_hours": len(df), "train_until": TEST_FROM, "lag_quarter_hours": LAG, "horizons": list(HORIZONS.values()),
            "missing_share": df.isna().mean().round(4).to_dict()}
    (OUT / "info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    return info


if __name__ == "__main__":
    main()
