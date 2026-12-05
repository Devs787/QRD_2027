"""M8 hold-out evaluation: score ONLY the hold-out windows of a ``holdout: false`` run.

Why a separate module
---------------------
The hold-out run (spec Section 6, M8) is the full walk-forward with ``holdout: false``:
every window, development and hold-out, is run in one pass so that each window's state
(pairs, models, conformal stores) is built exactly as in development. This module then
**cuts out the hold-out windows** and computes the same metrics the development results
report, plus three checks a single final number needs: a placebo comparison over the
hold-out dates only, regime-wise performance, and top-k trade removal.

It is written and committed **before** the hold-out is run, so the evaluation cannot be
shaped by what the hold-out shows.

How each table is cut
---------------------
* events, trades, forecasts: by their ``window`` column. Every row belongs to exactly one
  window (a trade opened in the last development window stays there even if it closes
  inside the hold-out), so this split is clean.
* daily returns and per-seed placebo returns: by date, from the first hold-out
  ``trade_start`` to the last hold-out ``trade_end``.

Data structures
---------------
Inputs are a ``dict[str, pd.DataFrame]`` of result tables keyed by file stem ("returns",
"events", ...), because the tables have different columns. Every output is a DataFrame
with one row per (strategy), (variant) or (regime, strategy). Each is written straight to
CSV and printed, so a tidy table is the natural form.
"""

from __future__ import annotations

from typing import Dict, List, Mapping, Sequence, Tuple

import numpy as np
import pandas as pd

from .metrics import (
    calibration_metrics,
    forecast_skill,
    performance_metrics,
    placebo_percentile,
    selection_metrics,
    sharpe,
)

#: Conformal variant labels, as in ``coverage.csv``.
VARIANTS: Dict[str, str] = {"split": "C1_split", "aci": "C2_aci", "regime_aci": "C3_regime_aci"}
GATE_STRATEGY = "A3_cp_aci"


def holdout_window_ids(windows: pd.DataFrame, n_holdout: int) -> List[int]:
    """The ids of the last ``n_holdout`` windows of a full (``holdout: false``) run.

    A ``list``, not a set, because order matters: the windows are reported in time order.
    Raises if the run has too few windows, which would mean it was not a full run.
    """
    if n_holdout < 1:
        raise ValueError("n_holdout must be >= 1")
    ids = sorted(int(i) for i in windows["window"])
    if len(ids) <= n_holdout:
        raise ValueError(f"run has {len(ids)} windows; cannot hold out the last {n_holdout}")
    return ids[-n_holdout:]


def holdout_span(windows: pd.DataFrame, ids: Sequence[int]) -> Tuple[pd.Timestamp, pd.Timestamp]:
    """First trade_start and last trade_end of the given windows."""
    w = windows[windows["window"].isin(ids)]
    return (pd.Timestamp(pd.to_datetime(w["trade_start"]).min()),
            pd.Timestamp(pd.to_datetime(w["trade_end"]).max()))


def slice_tables(tables: Mapping[str, pd.DataFrame], ids: Sequence[int],
                 start: pd.Timestamp, end: pd.Timestamp) -> Dict[str, pd.DataFrame]:
    """Keep only the hold-out windows (by id) or the hold-out dates (date-indexed tables)."""
    out: Dict[str, pd.DataFrame] = {}
    for name, df in tables.items():
        if df is None or df.empty:
            out[name] = df
        elif "window" in df.columns:
            out[name] = df[df["window"].isin(ids)].copy()
        else:                                   # date-indexed: returns, placebo_returns
            idx = pd.to_datetime(df.index)
            out[name] = df[(idx >= start) & (idx <= end)].copy()
    return out


def coverage_ci(forecasts: pd.DataFrame, n_boot: int, seed: int,
                level: float = 0.95) -> Tuple[float, float]:
    """CI of PICP, resampling whole pair-windows.

    The 5-day targets overlap, so neighbouring forecasts are not independent. Resampling
    a whole pair-window keeps that dependence inside each draw.
    """
    df = forecasts.dropna(subset=["target"])
    if df.empty:
        return float("nan"), float("nan")
    cov = (df["lower"] <= df["target"]) & (df["target"] <= df["upper"])
    g = cov.groupby([df["pair"], df["window"]]).agg(["sum", "count"]).to_numpy("float64")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(g), size=(n_boot, len(g)))
    m = g[idx, 0].sum(1) / g[idx, 1].sum(1)
    tail = (1.0 - level) / 2.0
    lo, hi = np.quantile(m, [tail, 1.0 - tail])
    return float(lo), float(hi)


def performance_table(returns: pd.DataFrame, trades: pd.DataFrame) -> pd.DataFrame:
    """Spec Section 8 return block per strategy over the hold-out dates."""
    rows = []
    for key in returns.columns:
        tr = trades[trades["strategy"] == key] if len(trades) else pd.DataFrame()
        m = performance_metrics(returns[key].dropna(), tr)
        m["strategy"] = key
        rows.append(m)
    return pd.DataFrame(rows).set_index("strategy")


def calibration_table(forecasts: pd.DataFrame, alpha: float, n_boot: int,
                      seed: int) -> pd.DataFrame:
    """C1/C2/C3: PICP with a pair-window CI, MPIW, interval score, overall and per regime."""
    blocks = []
    for mode, label in VARIANTS.items():
        sub = forecasts[forecasts["mode"] == mode]
        if sub.empty:
            continue
        overall = calibration_metrics(sub, alpha=alpha)
        overall["ci_low"], overall["ci_high"] = coverage_ci(sub, n_boot, seed)
        overall.insert(0, "variant", label)
        overall.insert(1, "slice", "overall")
        blocks.append(overall)
        if "regime" in sub and sub["regime"].notna().any():
            per = calibration_metrics(sub, alpha=alpha, by="regime")
            per.insert(0, "variant", label)
            per.insert(1, "slice", "regime:" + per["regime"].astype(str))
            blocks.append(per.drop(columns=["regime"]))
    return pd.concat(blocks, ignore_index=True) if blocks else pd.DataFrame()


def daily_regime(forecasts: pd.DataFrame) -> pd.Series:
    """The filtered market regime on each date, read from the forecasts.

    The regime is a property of the market index (one HMM per window), so every pair
    carries the same label on a given date. That is checked here rather than assumed: a
    date with two labels raises.
    """
    f = forecasts.dropna(subset=["regime"])
    labels = f.groupby(pd.to_datetime(f["date"]))["regime"].agg(lambda s: set(s))
    clash = labels[labels.map(len) > 1]
    if len(clash):
        raise ValueError(f"{len(clash)} date(s) carry more than one regime label, "
                         f"e.g. {clash.index[0].date()}")
    return labels.map(lambda s: next(iter(s)))


def regime_performance(returns: pd.DataFrame, regime: pd.Series) -> pd.DataFrame:
    """Daily return statistics per (regime, strategy). Days without a label are dropped.

    Short per-regime samples give noisy Sharpe ratios, so ``n_days`` is reported beside
    every row.
    """
    lab = regime.reindex(pd.to_datetime(returns.index))
    rows = []
    for reg in sorted(lab.dropna().unique()):
        mask = (lab == reg).to_numpy()
        for key in returns.columns:
            r = returns[key].to_numpy("float64")[mask]
            r = np.nan_to_num(r, nan=0.0)
            rows.append({"regime": reg, "strategy": key, "n_days": float(mask.sum()),
                         "ann_return": float(r.mean() * 252) if r.size else float("nan"),
                         "sharpe": sharpe(r), "total_log_return": float(r.sum())})
    return pd.DataFrame(rows)


def selection_by_regime(events: pd.DataFrame, n_boot: int, seed: int) -> pd.DataFrame:
    """Accepted-vs-rejected counterfactual return, split by the regime at the decision."""
    rows = []
    for reg, ev in events.groupby("regime"):
        m = selection_metrics(ev, n_boot=n_boot, seed=seed)
        m["regime"] = reg
        rows.append(m)
    return pd.DataFrame(rows)


def gate_events(events: pd.DataFrame, market: str) -> pd.DataFrame:
    """A3's gate-ruled events, with a market:window cluster id."""
    ev = events[(events["strategy"] == GATE_STRATEGY) & events["gate_ruled"].astype(bool)]
    ev = ev.copy()
    ev["accepted"] = ev["accepted"].astype(bool)
    ev["cluster"] = market + ":" + ev["window"].astype(str)
    return ev


def placebo_table(returns: pd.DataFrame, placebo_returns: pd.DataFrame) -> Dict[str, float]:
    """A3's Sharpe against the placebo seeds' Sharpe, both over the hold-out dates only."""
    if placebo_returns is None or placebo_returns.empty or GATE_STRATEGY not in returns:
        return {"placebo_pct": float("nan"), "n_seeds": 0.0}
    dist = np.array([sharpe(placebo_returns[c].to_numpy("float64"))
                     for c in placebo_returns.columns])
    a3 = sharpe(returns[GATE_STRATEGY].to_numpy("float64"))
    return {"a3_sharpe": a3, "placebo_median": float(np.nanmedian(dist)),
            "placebo_p05": float(np.nanquantile(dist, 0.05)),
            "placebo_p95": float(np.nanquantile(dist, 0.95)),
            "placebo_pct": placebo_percentile(a3, dist), "n_seeds": float(dist.size)}


def evaluate(tables: Mapping[str, pd.DataFrame], market: str, alpha: float,
             n_boot: int, seed: int) -> Dict[str, object]:
    """All hold-out metrics for one market. ``tables`` must already be sliced."""
    fc, ev_all = tables["forecasts"], tables["events"]
    ev = gate_events(ev_all, market)
    sel = selection_metrics(ev, n_boot=n_boot, seed=seed, cluster_col="cluster")
    # The point forecast is the same in every conformal mode; score it once.
    skill = forecast_skill(fc[fc["mode"] == "aci"])
    reg = daily_regime(fc[fc["mode"] == "aci"])
    return {
        "performance": performance_table(tables["returns"], tables["trades"]),
        "calibration": calibration_table(fc, alpha, n_boot, seed),
        "skill": skill,
        "selection": sel,
        "selection_by_regime": selection_by_regime(ev, n_boot, seed),
        "regime_performance": regime_performance(tables["returns"], reg),
        "placebo": placebo_table(tables["returns"], tables.get("placebo_returns")),
        "gate_events": ev,
    }
