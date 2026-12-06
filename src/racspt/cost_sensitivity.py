"""Step 5 cost-sensitivity report: frozen baseline vs explicit-cost scenarios.

Every number is recomputed from the run folders' raw CSVs (returns, trades, events,
placebo) with the SAME functions for the frozen run and for the Step 5 runs, so the
comparison is like for like. Frozen folders are only read.

Data structures: each run is a small dict of DataFrames (``load_run``); every table
this module returns is a long DataFrame with one row per (run, strategy) or per check,
because that is what gets written to CSV and filtered in tests.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from scipy import stats

from .config import Config
from .execution import borrow_rate_daily, side_cost_rate
from .metrics import performance_metrics, placebo_percentile, selection_metrics

GATED = ("A3_cp_aci", "A5_racspt")


def load_run(path: Path) -> Dict[str, pd.DataFrame]:
    path = Path(path)
    return {
        "returns": pd.read_csv(path / "returns.csv", index_col=0, parse_dates=True),
        "trades": pd.read_csv(path / "trades.csv", parse_dates=["entry_date", "exit_date"]),
        "events": pd.read_csv(path / "events.csv", parse_dates=["date"]),
        "placebo": pd.read_csv(path / "placebo.csv")["sharpe"],
    }


def assumptions(cfg: Config, scenario: str) -> Dict[str, object]:
    """Per leg / per side / per round trip, in bp of the traded notional."""
    e = cfg.execution
    if not e.enabled:
        side = cfg.trade.c_leg * 1e4
        return {"scenario": scenario, "delay_days": 0, "commission_plus_spread_bp_side": side,
                "slippage_bp_side_charged": 0.0, "per_side_bp": side,
                "round_trip_bp": 2 * side, "borrow_annual": 0.0,
                "note": "frozen: c_leg per side; c_slip in gate buffer only, never charged"}
    side = side_cost_rate(cfg) * 1e4
    return {"scenario": scenario, "delay_days": e.delay_days,
            "commission_bp_side": e.commission_bp, "half_spread_bp_side": e.half_spread_bp,
            "slippage_bp_side": e.slippage_bp, "per_side_bp": side,
            "round_trip_bp": 2 * side, "borrow_annual": e.borrow_fee_annual,
            "borrow_bp_per_day_on_short_leg": borrow_rate_daily(cfg) * 1e4,
            "note": "per leg = per side x that leg's share of gross notional"}


def strategy_table(run: Dict[str, pd.DataFrame], universe: str, scenario: str,
                   n_boot: int, seed: int) -> pd.DataFrame:
    rows: List[dict] = []
    ret, tr, ev, plc = run["returns"], run["trades"], run["events"], run["placebo"]
    for key in ret.columns:
        t = tr[tr["strategy"] == key]
        m = performance_metrics(ret[key].dropna(), t)
        row = {"universe": universe, "scenario": scenario, "strategy": key,
               **{k: m[k] for k in ("total_return", "ann_return", "ann_vol", "sharpe",
                                    "max_drawdown", "n_trades", "win_rate",
                                    "avg_trade_return", "profit_factor")}}
        if len(t) > 1:
            tt = stats.ttest_1samp(t["net_return"], 0.0, alternative="greater")
            row["trade_t"], row["trade_p_gt0"] = float(tt.statistic), float(tt.pvalue)
        for c in ("cost_trading", "cost_borrow"):
            if c in t:
                row[f"sum_{c}"] = float(t[c].sum())
        if key in GATED:
            row["placebo_pct"] = placebo_percentile(m["sharpe"], plc)
            e = ev[(ev["strategy"] == key) & ev["gate_ruled"]]
            s = selection_metrics(e, n_boot=n_boot, seed=seed)
            row.update({"sel_mean_acc": s.get("mean_accepted"),
                        "sel_mean_rej": s.get("mean_rejected"),
                        "sel_diff": s.get("mean_difference"),
                        "sel_ci_low": s.get("diff_ci_low"), "sel_ci_high": s.get("diff_ci_high"),
                        "sel_mw_p": s.get("mannwhitney_p")})
        rows.append(row)
    # every z-signal, counterfactual at w = 1 (A0 rules all of them)
    allsig = ev[(ev["strategy"] == "A0_zscore") & ev["gate_ruled"]]["counterfactual_net_return"]
    allsig = allsig[np.isfinite(allsig)]
    tt = stats.ttest_1samp(allsig, 0.0, alternative="greater")
    rows.append({"universe": universe, "scenario": scenario, "strategy": "ALL_SIGNALS_cf",
                 "n_trades": float(len(allsig)), "avg_trade_return": float(allsig.mean()),
                 "win_rate": float((allsig > 0).mean()), "trade_t": float(tt.statistic),
                 "trade_p_gt0": float(tt.pvalue)})
    return pd.DataFrame(rows)


def _row(check: str, ok: bool, detail: str) -> Dict[str, object]:
    return {"check": check, "ok": bool(ok), "detail": detail}


def audit_costs(run: Dict[str, pd.DataFrame], cfg: Config, cal: pd.DatetimeIndex,
                tol: float = 1e-10) -> List[dict]:
    """Re-derive every charged cost from the config; flag double counting.

    Conservation: portfolio = sum(pair daily) / K, and every return and cost lands in
    exactly one trade, so sum(daily) * K must equal sum(trade net). A cost charged twice
    to the day, or to the day but not the trade, breaks it.
    """
    K = cfg.pairs.K
    ret, tr, ev = run["returns"], run["trades"], run["events"]
    rows: List[dict] = []
    worst = 0.0
    for key in ret.columns:
        if key == "P_random":
            continue
        t = tr[tr["strategy"] == key]
        worst = max(worst, abs(ret[key].fillna(0.0).sum() * K - t["net_return"].sum()))
    rows.append(_row("conservation: sum(daily)*K == sum(trade net), every strategy",
                     worst < 1e-8, f"max abs gap {worst:.2e}"))
    if not cfg.execution.enabled:
        return rows
    sc, bd, d = side_cost_rate(cfg), borrow_rate_daily(cfg), cfg.execution.delay_days
    bad = int((~np.isclose(tr["cost_trading"], 2 * sc * tr["weight"], atol=tol)).sum())
    rows.append(_row("trade cost_trading == 2 * per-side * weight", bad == 0,
                     f"{bad} of {len(tr)} trades differ"))
    cap = tr["weight"] * bd * tr["holding_days"]          # short notional <= 1
    bad = int(((tr["cost_borrow"] < -tol) | (tr["cost_borrow"] > cap + tol)).sum())
    rows.append(_row("0 <= cost_borrow <= weight * daily fee * days held", bad == 0,
                     f"{bad} trades outside"))
    if bd == 0:
        rows.append(_row("borrow fee 0 -> no borrow charged", tr["cost_borrow"].abs().max() < tol,
                         f"max {tr['cost_borrow'].abs().max():.2e}"))
    g = ev[ev["gate_ruled"]]
    bad = int((~np.isclose(g["counterfactual_cost_trading"], 2 * sc, atol=tol)).sum())
    rows.append(_row("counterfactual trading cost == 2 * per-side (w = 1)", bad == 0,
                     f"{bad} of {len(g)} differ"))
    lag = cal.searchsorted(tr["entry_date"]) - cal.searchsorted(pd.to_datetime(tr["decision_date"]))
    # a fill can be pulled earlier only at a window's last close (flattened)
    rows.append(_row(f"entry fills {d} trading day(s) after the decision",
                     bool((lag == d).mean() > 0.99 and (lag <= d).all()),
                     f"{(lag == d).mean():.4f} exactly {d}; max {lag.max()}"))
    return rows
