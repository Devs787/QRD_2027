"""India vs US comparison tables and figures, from the FROZEN runs (read-only).

    python scripts/make_market_comparison.py
    python scripts/make_market_comparison.py --runs results/top20 --pairs-suffix _top20 \
        --out results/report/india_vs_us_top20 --fig paper/figures/compare_top20 --label "20 stocks"

Source: results/holdout/<market>/ = the complete walk-forward (development windows + the
2 hold-out windows, which reproduce results/<market>/ exactly on the development dates).
Writes results/report/india_vs_us_v2/{metrics.csv, pairs_by_window.csv, pair_frequency.csv,
periods.csv} and paper/figures/compare/{equity_india_vs_us.png, metrics_india_vs_us.png}.

Same metric code for both markets (racspt.metrics.performance_metrics), plus:
  cumulative return = prod(1 + r) - 1 (compounded daily net returns)
  Calmar            = CAGR / max drawdown
  transaction cost  = sum over trades of 2 * c_leg * weight, divided by K (portfolio terms)
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from racspt.config import load_config  # noqa: E402
from racspt.data import load_market  # noqa: E402
from racspt.metrics import performance_metrics  # noqa: E402

MARKETS = {"india": "India (NSE, NIFTY 100)", "us": "US (NYSE/NASDAQ, S&P 100)"}
STRATS = ["A0_zscore", "A1_ml_point", "A2_cp_split", "A3_cp_aci", "P_random",
          "A4_cp_aci_sized", "A5_racspt"]
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]
TEXT, TEXT2, AXIS, GRID, BAND = "#191919", "#666666", "#c2c2c2", "#ececec", "#f1f1f1"
plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9, "text.color": TEXT,
    "axes.labelcolor": TEXT2, "xtick.color": TEXT2, "ytick.color": TEXT2,
    "axes.edgecolor": AXIS, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "legend.frameon": False, "lines.linewidth": 2.0, "figure.dpi": 110,
})


def metrics(r: pd.Series, tr: pd.DataFrame, c_leg: float, K: int) -> dict:
    m = performance_metrics(r, tr)
    cum = float(np.prod(1 + r.fillna(0.0)) - 1)
    cost = float((2 * c_leg * tr["weight"]).sum() / K) if len(tr) else 0.0
    return {"cumulative_return": cum, "annual_return_cagr": m["cagr"],
            "annual_volatility": m["ann_vol"], "sharpe": m["sharpe"],
            "max_drawdown": m["max_drawdown"],
            "calmar": m["cagr"] / m["max_drawdown"] if m["max_drawdown"] > 0 else np.nan,
            "n_trades": m["n_trades"], "win_rate": m["win_rate"],
            "profit_factor": m["profit_factor"], "avg_trade_net": m["avg_trade_return"],
            "transaction_cost_total": cost, "gross_return_before_costs": float(r.sum()) + cost,
            "net_return_sum": float(r.sum()), "n_days": m["n_days"]}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", default="results/holdout")
    ap.add_argument("--pairs-suffix", default="_holdout")
    ap.add_argument("--out", default="results/report/india_vs_us_v2")
    ap.add_argument("--fig", default="paper/figures/compare")
    ap.add_argument("--label", default="")
    a = ap.parse_args()
    OUT, FIG = Path(a.out), Path(a.fig)
    tag = f" ({a.label})" if a.label else ""
    OUT.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    rows, prow, periods, eqs = [], [], [], {}
    for mkt in MARKETS:
        d = Path(a.runs) / mkt
        cfg = yaml.safe_load((d / "config.yaml").read_text())
        c_leg, K, H = cfg["trade"]["c_leg"], cfg["pairs"]["K"], cfg["windows"]["holdout_windows"]
        ret = pd.read_csv(d / "returns.csv", index_col=0, parse_dates=True)
        trades = pd.read_csv(d / "trades.csv", parse_dates=["entry_date", "exit_date"])
        win = pd.read_csv(d / "windows.csv", parse_dates=["trade_start", "trade_end"])
        # A window that selected no pair writes no return rows, but its days are real
        # days in cash: put them back as 0.0 on the market's own calendar, otherwise
        # CAGR/Sharpe are computed over a shorter period than was actually traded.
        cal = load_market(load_config(d / "config.yaml")).panel.index
        cal = cal[(cal >= win["trade_start"].min()) & (cal <= win["trade_end"].max())]
        n_cash = len(cal.difference(ret.index))
        ret = ret.reindex(cal).fillna(0.0)
        ho = win["window"].nlargest(H).min()
        split = win.loc[win["window"] == ho, "trade_start"].iloc[0]
        periods.append({"market": mkt, "first_trade_day": ret.index[0].date(),
                        "holdout_start": split.date(), "last_trade_day": ret.index[-1].date(),
                        "n_windows": len(win), "holdout_windows": H,
                        "avg_pairs_per_window": win["n_pairs"].mean(),
                        "zero_pair_windows": int((win["n_pairs"] == 0).sum()),
                        "cash_days_filled": n_cash,
                        "c_leg_per_side_bp": c_leg * 1e4})
        for per, mask, tmask in (
                ("full", ret.index >= ret.index[0], trades["window"] >= 0),
                ("development", ret.index < split, trades["window"] < ho),
                ("holdout", ret.index >= split, trades["window"] >= ho)):
            for s in STRATS:
                t = trades[(trades["strategy"] == s) & tmask]
                rows.append({"market": mkt, "period": per, "strategy": s,
                             **metrics(ret.loc[mask, s], t, c_leg, K)})
        eqs[mkt] = ((1 + ret[["A0_zscore", "A3_cp_aci", "A5_racspt"]].fillna(0)).cumprod() - 1, split)
        # selected pairs, per window (dev tables + hold-out tables)
        for w in win["window"]:
            f = Path("results/pairs") / f"{mkt}{a.pairs_suffix}" / f"W{w:02d}.csv"
            t = pd.read_csv(f)
            for _, p in t[t["selected"].astype(bool)].iterrows():
                prow.append({"market": mkt, "window": w,
                             "trade_start": win.loc[win["window"] == w, "trade_start"].iloc[0].date(),
                             "pair": f"{p['stock_a']} / {p['stock_b']}", "beta": p["beta"],
                             "correlation": p["correlation"], "coint_pvalue": p["coint_pvalue"],
                             "half_life_days": p["half_life"]})
    met = pd.DataFrame(rows)
    met.to_csv(OUT / "metrics.csv", index=False)
    pairs = pd.DataFrame(prow)
    pairs.to_csv(OUT / "pairs_by_window.csv", index=False)
    freq = (pairs.groupby(["market", "pair"]).agg(windows_selected=("window", "size"),
                                                  median_half_life=("half_life_days", "median"))
            .reset_index().sort_values(["market", "windows_selected"], ascending=[True, False]))
    freq.to_csv(OUT / "pair_frequency.csv", index=False)
    pd.DataFrame(periods).to_csv(OUT / "periods.csv", index=False)

    # ---- figure: equity curves -------------------------------------------------------
    names = {"A0_zscore": "A0 z-score baseline", "A3_cp_aci": "A3 conformal ACI gate",
             "A5_racspt": "A5 RAC-SPT (full system)"}
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8), sharey=True)
    for ax, (mkt, label) in zip(axes, MARKETS.items()):
        eq, split = eqs[mkt]
        ax.axvspan(split, eq.index[-1], color=BAND, zorder=0, lw=0)
        ax.text(split, 0.98, " hold-out", transform=ax.get_xaxis_transform(), fontsize=7.5,
                color=TEXT2, va="top")
        ax.axhline(0, color=AXIS, lw=1)
        for i, c in enumerate(names):
            ax.plot(eq.index, eq[c] * 100, color=SERIES[i], lw=1.6,
                    label=f"{names[c]}  ({eq[c].iloc[-1]:+.2%})")
        ax.set_title(label, loc="left")
        ax.set_ylabel("cumulative net return, % (after costs)")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), fontsize=7.5, ncol=1)
    fig.suptitle(f"Equity curves, India vs US{tag}, 2016-2026 (walk-forward, net of costs)",
                 x=0.01, ha="left", fontweight="bold")
    fig.text(0.01, -0.12, f"Source: {a.runs}/<market>/returns.csv",
             fontsize=7, color=TEXT2)
    fig.savefig(FIG / "equity_india_vs_us.png", dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # ---- figure: key metrics, full period ---------------------------------------------
    full = met[met["period"] == "full"].set_index(["strategy", "market"])
    show = ["A0_zscore", "A3_cp_aci", "A5_racspt"]
    panels = [("sharpe", "Sharpe ratio", 1), ("annual_return_cagr", "Annual return (CAGR), %", 100),
              ("max_drawdown", "Max drawdown, %", 100), ("win_rate", "Win rate, %", 100)]
    fig, axes = plt.subplots(1, 4, figsize=(12.5, 3.6))
    x = np.arange(len(show))
    for ax, (col, title, k) in zip(axes, panels):
        for i, mkt in enumerate(MARKETS):
            v = [full.loc[(s, mkt), col] * k for s in show]
            ax.bar(x + (i - 0.5) * 0.36, v, 0.33, color=SERIES[i], label=MARKETS[mkt].split(" (")[0],
                   edgecolor="white", linewidth=0.5)
        ax.axhline(0, color=AXIS, lw=1)
        ax.set_xticks(x, ["A0", "A3", "A5"])
        ax.set_title(title, loc="left", fontsize=9)
    axes[0].legend(fontsize=7.5, loc="upper left")
    fig.suptitle(f"Key metrics by market{tag}, full period 2016-2026 (A0 baseline, A3 gate, A5 full system)",
                 x=0.01, ha="left", fontweight="bold", y=1.04)
    fig.text(0.01, -0.06, f"Source: {OUT}/metrics.csv", fontsize=7, color=TEXT2)
    fig.tight_layout()
    fig.savefig(FIG / "metrics_india_vs_us.png", dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    pd.set_option("display.width", 220)
    cols = ["cumulative_return", "annual_return_cagr", "annual_volatility", "sharpe",
            "max_drawdown", "calmar", "n_trades", "win_rate", "profit_factor",
            "transaction_cost_total", "gross_return_before_costs"]
    for per in ("full", "development", "holdout"):
        t = met[(met["period"] == per) & met["strategy"].isin(show)]
        print(f"\n== {per}")
        print(t.set_index(["strategy", "market"])[cols].round(4).to_string())
    print(pd.DataFrame(periods).to_string(index=False))
    print(freq.groupby("market").head(8).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
