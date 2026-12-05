#!/usr/bin/env python
"""Compare markets over the dates they ALL traded through (fair cross-market comparison).

Each market is run on its own exchange calendar (spec 5.1), so their walk-forward windows
drift apart by a few days to a whole window. This script finds the common trading span
from each ``results/<market>/windows.csv`` and recomputes performance, selection (RQ0)
and calibration on that span only. Logic lives in :mod:`racspt.compare`.

Usage (after run_walkforward.py has produced each market's results):
    python scripts/compare_markets.py --markets india_5y us_5y
    python scripts/compare_markets.py --markets india us

Writes results/compare/<m1>_vs_<m2>/{performance,selection,calibration}.csv.
"""

from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from racspt.compare import common_trading_period, compare_markets  # noqa: E402
from racspt.config import load_config  # noqa: E402

warnings.filterwarnings("ignore")

TABLES = {"returns": "returns.csv", "events": "events.csv", "trades": "trades.csv",
          "forecasts": "forecasts.csv"}


def load_results(market: str) -> dict:
    d = Path("results") / market
    if not (d / "windows.csv").exists():
        raise SystemExit(f"{market}: no results in {d}; run scripts/run_walkforward.py first")
    out = {"windows": pd.read_csv(d / "windows.csv")}
    for key, fname in TABLES.items():
        if (d / fname).exists():
            out[key] = (pd.read_csv(d / fname, index_col=0, parse_dates=True)
                        if key == "returns" else pd.read_csv(d / fname))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--markets", nargs="+", required=True)
    ap.add_argument("--n-boot", type=int, default=10_000)
    args = ap.parse_args()

    cfgs = {mk: load_config(f"configs/{mk}.yaml") for mk in args.markets}
    # Settings that must agree, or the comparison is not like-for-like.
    for attr in ("seed",):
        vals = {getattr(c, attr) for c in cfgs.values()}
        if len(vals) > 1:
            raise SystemExit(f"configs disagree on {attr}: {vals}")
    first = next(iter(cfgs.values()))
    alphas = {c.conformal.alpha for c in cfgs.values()}
    if len(alphas) > 1:
        raise SystemExit(f"configs disagree on conformal.alpha: {alphas}")

    results = {mk: load_results(mk) for mk in args.markets}
    start, end = common_trading_period({mk: r["windows"] for mk, r in results.items()})

    print("=" * 78)
    print("Own trading spans (each market on its own calendar):")
    for mk, r in results.items():
        w = r["windows"]
        print(f"  {mk:10s} {w['trade_start'].min()} .. {w['trade_end'].max()}  "
              f"({len(w)} windows)")
    print(f"COMMON period used below: {start.date()} .. {end.date()}")
    print("=" * 78)

    tables = compare_markets(
        {mk: {k: v for k, v in r.items() if k != "windows"} for mk, r in results.items()},
        start, end, strategies=first.strategies, alpha=first.conformal.alpha,
        n_boot=args.n_boot, seed=first.seed,
    )

    fmt = lambda x: f"{x:.4f}"  # noqa: E731
    perf = tables["performance"]
    if len(perf):
        cols = ["n_days", "sharpe", "ann_return", "ann_vol", "max_drawdown",
                "max_drawdown_volmatched", "n_trades", "win_rate"]
        print("\n--- performance on the common period ---")
        print(perf.pivot(index="strategy", columns="market", values="sharpe")
              .reindex(first.strategies).to_string(float_format=fmt)
              .replace("market", "Sharpe "))
        print()
        print(perf.set_index(["market", "strategy"])[[c for c in cols if c in perf]]
              .to_string(float_format=fmt))

    sel = tables["selection"]
    if len(sel):
        print("\n--- trade selection (A3 accepted vs rejected, counterfactual w=1) ---")
        cols = ["n_events", "n_accepted", "acceptance_rate", "mean_accepted",
                "mean_rejected", "mean_difference", "diff_ci_low", "diff_ci_high",
                "diff_ci_cluster_low", "diff_ci_cluster_high", "mannwhitney_p",
                "diff_drop_top3", "diff_drop_top5"]
        print(sel.set_index("market")[[c for c in cols if c in sel]].T
              .to_string(float_format=lambda x: f"{x:+.5f}"))

    cal = tables["calibration"]
    if len(cal):
        print(f"\n--- calibration (nominal {1 - first.conformal.alpha:.2f}) ---")
        cols = ["n", "picp", "coverage_error", "mpiw", "interval_score"]
        print(cal.set_index(["variant", "market"])[cols].sort_index()
              .to_string(float_format=fmt))

    out = Path("results/compare") / "_vs_".join(args.markets)
    out.mkdir(parents=True, exist_ok=True)
    for name, df in tables.items():
        df.to_csv(out / f"{name}.csv", index=False)
    (out / "period.txt").write_text(f"{start.date()} {end.date()}\n", encoding="utf-8")
    print(f"\nwrote {out}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
