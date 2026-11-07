"""Figure: mean absolute error by horizon and method, 2025 test year."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
STYLE = {"TSO day-ahead": ("#4A5568", "--"), "day-ahead + persisted error": ("#A0AEC0", "-"),
         "ridge correction": ("#C8590F", "-"), "boosting correction": ("#1F5FA8", "-")}
TITLES = {"wind_onshore": "Wind onshore", "wind_offshore": "Wind offshore", "solar": "Solar"}


def main():
    r = pd.read_csv(ROOT / "results" / "mae_by_horizon.csv")
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    for ax, (k, title) in zip(axes, TITLES.items()):
        d = r[r["target"] == k]
        for m, (c, ls) in STYLE.items():
            s = d[d["method"] == m].sort_values("steps")
            ax.plot(s["steps"] * 15 / 60, s["mae_mw"], color=c, ls=ls, marker="o", ms=4, lw=2, label=m)
        ax.set_title(title)
        ax.set_xlabel("Horizon, hours")
        ax.set_xscale("log")
        ax.set_xticks([0.25, 0.5, 1, 2, 4, 6])
        ax.set_xticklabels(["0.25", "0.5", "1", "2", "4", "6"])
        ax.set_ylim(0, None)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Mean absolute error, MW (2025)")
    axes[0].legend(frameon=False, fontsize=9)
    fig.tight_layout()
    (ROOT / "figures").mkdir(exist_ok=True)
    fig.savefig(ROOT / "figures" / "mae_by_horizon.png", dpi=150)


if __name__ == "__main__":
    main()
