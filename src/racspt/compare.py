"""Cross-market comparison over a COMMON date range (fair India vs US comparison).

Why this module exists
----------------------
Walk-forward windows are counted in *trading days* (spec 5.1: F = 504, T = 126). NSE and
US exchanges close on different holidays, so even when both markets are downloaded for
identical calendar dates, their trading windows drift apart: by about two weeks over five
years, and by a whole extra window over the 13-year sample. Comparing the markets'
headline numbers directly would then compare *different periods*, and any gap could be
the period, not the market.

The fix here is deliberately a **reporting** change, not a method change: each market is
still run exactly as the spec says, on its own calendar. Afterwards every result table
is restricted to the dates that BOTH markets traded through, and the metrics are
recomputed on that shared span. Nothing upstream (pairs, models, conformal state) moves.

What "restricted to the period" means for each table
----------------------------------------------------
* daily returns   -- rows dated inside [start, end];
* trades          -- trades that both open AND close inside the period, so no trade is
                     counted with half its P&L outside it;
* z-signal events -- events whose decision date is inside the period (their
                     counterfactual return is fixed at decision time + exit rules);
* forecasts       -- forecasts whose origin date is inside the period (calibration
                     scores the interval made at that date against its matured target).

Data structures
---------------
Per-market inputs are a ``dict[str, pd.DataFrame]`` keyed by table name ("returns",
"events", ...): the tables have different columns, so one DataFrame cannot hold them, and
a dict lets the restriction step loop over whichever tables are present. Outputs are
DataFrames with one row per (market, strategy) or (market, variant), because they are
written straight to CSV and printed side by side.
"""

from __future__ import annotations

from typing import Dict, Iterable, Mapping, Tuple

import pandas as pd

from .metrics import calibration_metrics, performance_metrics, selection_metrics

#: The date column of each results table (``returns`` is indexed by date instead).
DATE_COLUMNS: Dict[str, str] = {
    "events": "date",
    "forecasts": "date",
}

#: Conformal variant labels, matching run_walkforward.py's coverage.csv.
VARIANTS: Dict[str, str] = {"split": "C1_split", "aci": "C2_aci", "regime_aci": "C3_regime_aci"}


def common_trading_period(windows: Mapping[str, pd.DataFrame]) -> Tuple[pd.Timestamp, pd.Timestamp]:
    """The date span every market traded through: the intersection of their spans.

    ``windows`` maps market name -> that market's ``windows.csv`` (columns ``trade_start``,
    ``trade_end``). Each market's span runs from its first trade_start to its last
    trade_end; the common span is the latest start to the earliest end.

    Raises ``ValueError`` when the spans do not overlap, because a "comparison" over an
    empty period would silently produce NaN everywhere.
    """
    if len(windows) < 2:
        raise ValueError("need at least two markets to find a common period")
    starts, ends = [], []
    for name, w in windows.items():
        if w.empty:
            raise ValueError(f"{name}: no trading windows")
        starts.append(pd.Timestamp(pd.to_datetime(w["trade_start"]).min()))
        ends.append(pd.Timestamp(pd.to_datetime(w["trade_end"]).max()))
    start, end = max(starts), min(ends)
    if start > end:
        raise ValueError(f"markets do not overlap: latest start {start.date()} "
                         f"is after earliest end {end.date()}")
    return start, end


def restrict_to_period(
    tables: Mapping[str, pd.DataFrame], start: pd.Timestamp, end: pd.Timestamp
) -> Dict[str, pd.DataFrame]:
    """Return copies of a market's results tables limited to [start, end] (inclusive).

    See the module docstring for the rule applied to each table. Tables this function
    does not know are passed through unchanged rather than guessed at.
    """
    out: Dict[str, pd.DataFrame] = {}
    for name, df in tables.items():
        if name == "returns":
            idx = pd.to_datetime(df.index)
            out[name] = df.loc[(idx >= start) & (idx <= end)]
        elif name == "trades":
            entry = pd.to_datetime(df["entry_date"])
            exit_ = pd.to_datetime(df["exit_date"])
            out[name] = df.loc[(entry >= start) & (exit_ <= end)]
        elif name in DATE_COLUMNS:
            d = pd.to_datetime(df[DATE_COLUMNS[name]])
            out[name] = df.loc[(d >= start) & (d <= end)]
        else:
            out[name] = df
    return out


def compare_markets(
    results: Mapping[str, Mapping[str, pd.DataFrame]],
    start: pd.Timestamp,
    end: pd.Timestamp,
    strategies: Iterable[str],
    alpha: float,
    gate_strategy: str = "A3_cp_aci",
    n_boot: int = 10_000,
    seed: int = 42,
) -> Dict[str, pd.DataFrame]:
    """Recompute performance, selection and calibration for each market on [start, end].

    Returns a dict of three DataFrames:

    * ``performance`` -- one row per (market, strategy): spec Section 8 return metrics;
    * ``selection``   -- one row per market: accepted vs rejected counterfactual returns
                         for ``gate_strategy`` (the RQ0 comparison);
    * ``calibration`` -- one row per (market, conformal variant): PICP, MPIW, interval
                         score.
    """
    strategies = list(strategies)
    perf_rows, sel_rows, cal_rows = [], [], []
    for market, tables in results.items():
        t = restrict_to_period(tables, start, end)

        returns, trades = t["returns"], t.get("trades", pd.DataFrame())
        for key in strategies:
            if key not in returns:
                continue
            tr = trades[trades["strategy"] == key] if len(trades) else pd.DataFrame()
            m = performance_metrics(returns[key].dropna(), tr)
            perf_rows.append({"market": market, "strategy": key, **m})

        ev = t.get("events", pd.DataFrame())
        if len(ev):
            ev = ev[(ev["strategy"] == gate_strategy) & ev["gate_ruled"].astype(bool)]
            ev = ev.assign(accepted=ev["accepted"].astype(bool))
            ev = ev.assign(cluster=market + ":" + ev["window"].astype(str))
        sel = selection_metrics(ev, n_boot=n_boot, seed=seed, cluster_col="cluster")
        sel_rows.append({"market": market, "strategy": gate_strategy, **sel})

        fc = t.get("forecasts", pd.DataFrame())
        for mode, label in VARIANTS.items():
            sub = fc[fc["mode"] == mode] if len(fc) and "mode" in fc else pd.DataFrame()
            if not len(sub):
                continue
            cm = calibration_metrics(sub, alpha=alpha)
            if len(cm):
                row = cm.iloc[0].to_dict()
                cal_rows.append({"market": market, "variant": label, **row})

    return {
        "performance": pd.DataFrame(perf_rows),
        "selection": pd.DataFrame(sel_rows),
        "calibration": pd.DataFrame(cal_rows),
    }
