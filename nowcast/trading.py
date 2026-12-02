"""Intraday trade or imbalance? A decision study for a wind and solar portfolio in Germany, 2025.

The portfolio has the profile of the national fleet scaled to SHARE. It has sold the TSO day-ahead forecast F in the
day-ahead auction. Before delivery it may trade q (positive = sell) at the intraday index ID-AEP; what remains,
A - F - q, is settled at reBAP. Cost is measured against selling the actual output A at the day-ahead price:

    cost = (p_DA - reBAP) (A - F - q) + (p_DA - p_ID) q + c |q|          (EUR, energies in MWh)

Information: the order for a delivery quarter-hour uses generation and DWD data ending `gap` quarter-hours before the
delivery start (gap = order lead time + publication delay). Models are trained on 2023-2024, everything is
evaluated on 2025. The price-taker assumption holds: q never moves ID-AEP or reBAP.

    python -m nowcast.trading
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from . import model, prices

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "trading"
SHARE = 0.01                    # portfolio = 1% of national wind and solar feed-in
GAPS = (1, 2, 4, 8, 16)         # quarter-hours between the end of the last data and the delivery start
BASE_GAP = 8                    # 1 h publication delay + 1 h order lead
BASE_COST = 2.0                 # EUR per MWh traded: half spread and fees (assumption)
BASE_CAP = 50.0                 # MW per delivery quarter-hour (assumption on liquidity)
COSTS = (0.0, 1.0, 2.0, 5.0, 10.0)
CAPS = (10.0, 25.0, 50.0, np.inf)
RATIOS = (0.0, 0.25, 0.5, 0.75, 1.0)    # never above 1 or below 0: no deliberate open position
DEADBAND = 5.0                  # MW
# four weeks fixed before any result was computed: second full week of each quarter
WEEKS = ("2025-01-13", "2025-04-14", "2025-07-14", "2025-10-13")


def forecasts(df: pd.DataFrame, gaps=GAPS) -> pd.DataFrame:
    """Portfolio actual A, day-ahead F and expected deviation per gap (MW), indexed by delivery quarter-hour of 2025."""
    base = {k: SHARE * df[[f"actual_{k}", f"da_{k}"]] for k in model.TARGETS}
    out = pd.DataFrame({"A": sum(b.iloc[:, 0] for b in base.values()), "F": sum(b.iloc[:, 1] for b in base.values())})
    out = out[out.index >= pd.Timestamp(model.TEST_FROM, tz="UTC")]
    for gap in gaps:
        e_model, e_pers = 0.0, 0.0
        for k in model.TARGETS:
            x = model.frame(df, k, gap)
            fit = x.dropna(subset=["y", "err_0", "da_target"])
            train = fit[fit["target_time"] < pd.Timestamp(model.TEST_FROM, tz="UTC")]
            test = x[x["target_time"] >= pd.Timestamp(model.TEST_FROM, tz="UTC")].set_index("target_time")
            gbm = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05, l2_regularization=1.0,
                                                random_state=model.SEED).fit(train[model.FEATURES], train["y"])
            usable = test["err_0"].notna() & test["da_target"].notna()
            pred = pd.Series(gbm.predict(test[model.FEATURES]), index=test.index).where(usable)
            e_model = e_model + SHARE * pred
            e_pers = e_pers + SHARE * test["err_0"]
            print("fitted", k, "gap", gap, flush=True)
        out[f"e_model_{gap}"] = e_model.reindex(out.index)
        out[f"e_pers_{gap}"] = e_pers.reindex(out.index)
    return out


def settle(A, F, q, da, idp, short, long, cost):
    """Cost in EUR per quarter-hour (inputs in MW and EUR/MWh)."""
    open_ = A - F - q
    reb = np.where(open_ < 0, short, long)
    return 0.25 * ((da - reb) * open_ + (da - idp) * q + cost * np.abs(q))


def order(expected, ratio=1.0, cap=np.inf, deadband=0.0):
    """Order in MW from the expected deviation; no order where the forecast is missing."""
    e = np.nan_to_num(np.asarray(expected, dtype=float))
    q = np.where(np.abs(e) <= deadband, 0.0, ratio * e)
    return np.clip(q, -cap, cap)


def cvar(x, alpha=0.95) -> float:
    x = np.sort(np.asarray(x))
    n = max(1, int(np.ceil(round((1 - alpha) * len(x), 9))))
    return float(x[-n:].mean())


def hac_t(d, lags=7) -> float:
    d = np.asarray(d, dtype=float)
    u = d - d.mean()
    v = u @ u / len(d)
    for lag in range(1, lags + 1):
        v += 2 * (1 - lag / (lags + 1)) * (u[lag:] @ u[:-lag]) / len(d)
    return float(d.mean() / np.sqrt(v / len(d))) if v > 0 else 0.0


class Study:
    def __init__(self, data: pd.DataFrame):
        self.d = data.dropna(subset=["A", "F", "da", "id", "short", "long"])
        self.zero = np.zeros(len(self.d))

    def run(self, q, cost=BASE_COST) -> pd.Series:
        d = self.d
        c = settle(d.A.to_numpy(), d.F.to_numpy(), q, d.da.to_numpy(), d["id"].to_numpy(), d["short"].to_numpy(),
                   d["long"].to_numpy(), cost)
        return pd.Series(c, index=d.index)

    def daily(self, q, cost=BASE_COST) -> pd.Series:
        return self.run(q, cost).resample("D").sum(min_count=1).dropna()

    def summary(self, q, cost=BASE_COST, since=None) -> dict:
        d = self.d
        mask = np.ones(len(d), bool) if since is None else d.index >= pd.Timestamp(since, tz="UTC")
        c, none = self.run(q, cost)[mask], self.run(self.zero, cost)[mask]
        q, d = np.asarray(q)[mask], d[mask]
        day, day0 = c.resample("D").sum(min_count=1).dropna(), none.resample("D").sum(min_count=1).dropna()
        gen = 0.25 * d.A.sum()
        return {"cost_eur_per_mwh": c.sum() / gen, "total_keur": c.sum() / 1e3,
                "saving_vs_no_trade_eur_per_mwh": (none.sum() - c.sum()) / gen,
                "t_saving": hac_t(day0 - day),
                "daily_std_keur": day.std() / 1e3, "daily_cvar95_keur": cvar(day) / 1e3,
                "worst_day_keur": day.max() / 1e3,
                "open_imbalance_pct": 100 * np.abs(d.A - d.F - q).sum() / d.A.sum(),
                "traded_pct": 100 * np.abs(q).sum() / d.A.sum(), "days": len(day)}

    def rules(self, gap=BASE_GAP, cap=BASE_CAP) -> dict:
        d = self.d
        return {"no trade": self.zero,
                "persisted error, full": order(d[f"e_pers_{gap}"], cap=cap),
                "nowcast, half": order(d[f"e_model_{gap}"], 0.5, cap),
                "nowcast, full": order(d[f"e_model_{gap}"], 1.0, cap),
                "nowcast, full, 5 MW dead band": order(d[f"e_model_{gap}"], 1.0, cap, DEADBAND),
                "perfect information (bound)": order(d.A - d.F, 1.0, cap)}

    def walk_forward(self, gap=BASE_GAP, cap=BASE_CAP, cost=BASE_COST, weight=0.0, first="2025-04-01"):
        """Hedge ratio chosen each month on all earlier days of 2025: min mean daily cost + weight * CVaR95."""
        days = {r: self.daily(order(self.d[f"e_model_{gap}"], r, cap), cost) for r in RATIOS}
        q = np.zeros(len(self.d))
        chosen = {}
        for m in pd.date_range(first, "2025-12-01", freq="MS", tz="UTC"):
            # the last two days of the previous month are left out: their quality-assured prices are not yet known
            score = {r: s[s.index < m - pd.Timedelta(days=2)] for r, s in days.items()}
            score = {r: s.mean() + weight * cvar(s) for r, s in score.items()}
            best = min(score, key=score.get)
            mask = (self.d.index >= m) & (self.d.index < m + pd.offsets.MonthBegin(1))
            q[mask] = order(self.d[f"e_model_{gap}"][mask], best, cap)
            chosen[f"{m:%Y-%m}"] = best
        return q, chosen


def tables(study: Study) -> dict:
    d = study.d
    rules = study.rules()
    out = {"rules": pd.DataFrame({n: study.summary(q) for n, q in rules.items()}).T}
    wf, ratios = {}, {}
    for name, w in (("ratio on past mean cost", 0.0), ("ratio on past mean + CVaR", 1.0)):
        q, ratios[name] = study.walk_forward(weight=w)
        wf[name] = study.summary(q, since="2025-04-01")
    for name, q in rules.items():
        wf[name] = study.summary(q, since="2025-04-01")
    out["walk_forward_apr_dec"] = pd.DataFrame(wf).T
    out["walk_forward_ratios"] = pd.DataFrame(ratios)
    out["by_gap"] = pd.DataFrame({
        (g, n): study.summary(study.rules(gap=g)[n]) for g in GAPS
        for n in ("persisted error, full", "nowcast, half", "nowcast, full")}).T.rename_axis(["gap", "rule"])
    out["by_cost"] = pd.DataFrame({c: study.summary(rules["nowcast, full"], cost=c) for c in COSTS}).T.rename_axis("cost")
    out["by_cap"] = pd.DataFrame({c: study.summary(study.rules(cap=c)["nowcast, full"]) for c in CAPS}).T.rename_axis("cap_mw")
    weeks = {}
    for w in WEEKS:
        a = pd.Timestamp(w, tz="UTC")
        sel = (d.index >= a) & (d.index < a + pd.Timedelta(days=7))
        for n, q in rules.items():
            weeks[(w, n)] = study.run(q)[sel].sum() / 1e3
    out["four_weeks_keur"] = pd.Series(weeks).unstack()[list(rules)]
    daily = pd.DataFrame({n: study.daily(q) for n, q in rules.items()}) / 1e3
    out["daily_pnl_keur"] = daily
    out["monthly_keur"] = daily.resample("MS").sum()
    # robustness of the main savings: leave out the days that matter most, clip the price spreads
    clipped = d.copy()
    for col in ("short", "long", "id"):
        sp = d[col] - d.da
        clipped[col] = d.da + sp.clip(sp.quantile(0.01), sp.quantile(0.99))
    cs = Study(clipped)
    rob = {}
    for rule in ("nowcast, half", "nowcast, full"):
        saving = daily["no trade"] - daily[rule]
        ranked = saving.abs().sort_values(ascending=False).index
        variants = {"all days": saving}
        for n in (5, 20):
            variants[f"without the {n} largest days"] = saving.drop(ranked[:n])
        variants["spreads clipped at 1st/99th percentile"] = (cs.daily(cs.zero) - cs.daily(cs.rules()[rule])) / 1e3
        for name, s in variants.items():
            rob[(rule, name)] = {"saving_keur": s.sum(), "t": hac_t(s), "days": len(s)}
    out["robustness"] = pd.DataFrame(rob).T
    # where the money comes from: saving split by the sign and size of reBAP minus ID-AEP
    gain = study.run(study.zero) - study.run(rules["nowcast, full"])
    state = pd.cut(d["short"] - d["id"], [-np.inf, -50, 0, 50, np.inf],
                   labels=["reBAP more than 50 below ID", "reBAP 0 to 50 below ID", "reBAP 0 to 50 above ID",
                           "reBAP more than 50 above ID"])
    out["by_price_state"] = pd.DataFrame({"saving_keur": gain.groupby(state, observed=False).sum() / 1e3,
                                          "share_of_quarters": state.value_counts(normalize=True)})
    err = d.A - d.F
    out["nowcast_mae_mw"] = pd.DataFrame(
        {g: {"day-ahead": err.abs().mean(), "persisted": (err - d[f"e_pers_{g}"]).abs().mean(),
             "model": (err - d[f"e_model_{g}"]).abs().mean()} for g in GAPS}).T.rename_axis("gap")
    return out


def plot(out: dict) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    (ROOT / "figures").mkdir(exist_ok=True)
    daily = out["daily_pnl_keur"]
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for n in ("persisted error, full", "nowcast, half", "nowcast, full", "perfect information (bound)"):
        ax.plot((daily["no trade"] - daily[n]).cumsum(), label=n)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_ylabel("cumulative saving against no trade, thousand EUR")
    ax.legend(frameon=False)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(ROOT / "figures" / "trading_cumulative_saving.png", dpi=150)
    g = out["by_gap"]
    none = out["rules"].loc["no trade"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, col, lab in ((axes[0], "cost_eur_per_mwh", "cost, EUR per MWh"),
                         (axes[1], "daily_cvar95_keur", "daily CVaR 95%, thousand EUR")):
        for n in g.index.get_level_values("rule").unique():
            s = g.xs(n, level="rule")
            ax.plot([i * 15 for i in s.index], s[col], marker="o", label=n)
        ax.axhline(none[col], color="black", ls="--", label="no trade")
        ax.set_xlabel("minutes from end of last data to delivery")
        ax.set_ylabel(lab)
    axes[0].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(ROOT / "figures" / "trading_by_gap.png", dpi=150)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    cache = model.DERIVED / "trading_forecasts.pkl"
    if cache.exists():
        fc = pd.read_pickle(cache)
    else:
        fc = forecasts(pd.read_pickle(model.DERIVED / "quarter_hours.pkl"))
        fc.to_pickle(cache)
    study = Study(fc.join(prices.load()))
    out = tables(study)
    d = study.d
    out["sample"] = pd.DataFrame({"quarter_hours_used": [len(d)], "quarter_hours_2025": [len(fc)],
                                  "generation_gwh": [0.25 * d.A.sum() / 1e3], "peak_mw": [d.A.max()],
                                  "share_two_prices": [(d["short"] != d["long"]).mean()]})
    for name, t in out.items():
        t.to_csv(OUT / f"{name}.csv", float_format="%.4f")
        if name != "daily_pnl_keur":
            print(f"\n== {name}\n{t.round(3).to_string()}", flush=True)
    plot(out)


if __name__ == "__main__":
    main()
