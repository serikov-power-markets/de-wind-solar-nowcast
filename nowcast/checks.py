"""Two checks.

1. Block bootstrap (whole weeks) of the change in mean daily cost, daily standard deviation and CVaR 95% of the
   trading rules against no trade, at the base gap.
2. Timing of v0.1. ENTSO-E rows are labelled by their start, so nowcast.model with h steps and LAG = 1 uses data that
   end h quarter-hours before the delivery start, which includes the quarter-hour ending at the issue time. With the
   stated publication delay of one quarter-hour the gap is h + 1. This reruns the boosting model with that gap.

    python -m nowcast.checks
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from . import model, prices, trading


def bootstrap(daily: pd.DataFrame, n=4000, block=7, seed=1) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    x = daily.to_numpy()
    cols = list(daily.columns)
    base = cols.index("no trade")
    stats = {"mean": lambda v: v.mean(), "std": lambda v: v.std(ddof=1), "cvar95": trading.cvar}
    k = int(np.ceil(len(x) / block))
    draws = [((rng.integers(0, len(x), k)[:, None] + np.arange(block)).ravel() % len(x))[: len(x)] for _ in range(n)]
    rows = {}
    for j, c in enumerate(cols):
        if j == base:
            continue
        for s, f in stats.items():
            point = f(x[:, j]) / f(x[:, base]) - 1
            boot = [f(x[i, j]) / f(x[i, base]) - 1 for i in draws]
            lo, hi = np.percentile(boot, [5, 95])
            rows[(c, s)] = {"change_pct": 100 * point, "p05": 100 * lo, "p95": 100 * hi}
    return pd.DataFrame(rows).T


def timing(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for k in model.TARGETS:
        for h, label in model.HORIZONS.items():
            for gap in (h, h + 1):
                x = model.frame(df, k, gap).dropna(subset=["y", "err_0", "da_target", "actual_target"])
                train = x[x["target_time"] < pd.Timestamp(model.TEST_FROM, tz="UTC")]
                test = x[x["target_time"] >= pd.Timestamp(model.TEST_FROM, tz="UTC")]
                gbm = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05, l2_regularization=1.0,
                                                    random_state=model.SEED).fit(train[model.FEATURES], train["y"])
                pred = test["da_target"] + gbm.predict(test[model.FEATURES])
                mae = float(np.abs(test["actual_target"] - pred).mean())
                base = float(np.abs(test["actual_target"] - test["da_target"]).mean())
                rows.append({"target": k, "horizon": label, "gap": gap,
                             "version": "v0.1 (no delay)" if gap == h else "with 15 min delay",
                             "mae_mw": mae, "error_cut_pct": 100 * (1 - mae / base)})
                print(rows[-1], flush=True)
    return pd.DataFrame(rows)


def main() -> None:
    daily = pd.read_csv(trading.OUT / "daily_pnl_keur.csv", index_col=0)
    b = bootstrap(daily)
    b.to_csv(trading.OUT / "bootstrap.csv", float_format="%.3f")
    print(b.round(2).to_string(), flush=True)
    t = timing(pd.read_pickle(model.DERIVED / "quarter_hours.pkl"))
    t.to_csv(trading.OUT / "v01_timing_check.csv", index=False, float_format="%.3f")


if __name__ == "__main__":
    main()
