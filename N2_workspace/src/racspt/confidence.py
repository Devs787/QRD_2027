"""Confidence (uncertainty) summaries from a finished walk-forward folder.

Reads only files run_walkforward.py already wrote (forecasts.csv, events.csv); it
recomputes nothing, so it cannot introduce look-ahead.

What "confidence" means here, precisely:
  * [lower, upper] is a conformal prediction interval for the h-day spread change at
    nominal level 1 - alpha (0.90). It is a statement about where the *spread change*
    lands, NOT a probability of profit.
  * coverage (picp) = share of matured forecasts whose realised target fell inside the
    interval. Near 0.90 = the intervals are honest.
  * alpha_t = the ACI-adapted miscoverage level actually used on that day.
"""

from __future__ import annotations

from typing import Dict, List

import numpy as np
import pandas as pd


def _calib(g: pd.DataFrame, alpha: float) -> pd.Series:
    m = g[g["target"].notna()]   # only matured forecasts can be scored
    width = (m["upper"] - m["lower"]).replace([np.inf, -np.inf], np.nan)
    return pd.Series({
        "n": len(m),
        "coverage": m["covered"].mean() if len(m) else np.nan,
        "coverage_error": (m["covered"].mean() - (1 - alpha)) if len(m) else np.nan,
        "mean_width": width.mean(),
        "mean_alpha_t": m["alpha_t"].mean() if "alpha_t" in m else np.nan,
    })


def coverage_by_period(fc: pd.DataFrame, periods: Dict[str, List[str]],
                       alpha: float) -> pd.DataFrame:
    """Coverage / width / alpha per conformal mode for each named [start, end] period.

    ``periods`` is a dict name -> [start, end] (from config): a lookup by name whose
    order is the config's order, which is the order the table is printed in.
    """
    fc = fc.copy()
    fc["date"] = pd.to_datetime(fc["date"])
    rows = []
    for name, (a, b) in periods.items():
        sl = fc[(fc["date"] >= a) & (fc["date"] <= b)]
        for mode, g in sl.groupby("mode"):
            rows.append({"period": name, "mode": mode, **_calib(g, alpha)})
    return pd.DataFrame(rows)


def coverage_by_regime(fc: pd.DataFrame, alpha: float) -> pd.DataFrame:
    rows = [{"mode": mo, "regime": r, **_calib(g, alpha)}
            for (mo, r), g in fc.groupby(["mode", "regime"])]
    return pd.DataFrame(rows)


def latest_intervals(fc: pd.DataFrame, mode: str) -> pd.DataFrame:
    """Each pair's most recent forecast in ``mode``: the 'current' confidence values."""
    sub = fc[fc["mode"] == mode].copy()
    sub["date"] = pd.to_datetime(sub["date"])
    last = sub.sort_values("date").groupby("pair").tail(1)
    out = last[["date", "pair", "y_hat", "lower", "upper", "alpha_t", "regime",
                "target"]].copy()
    out["width"] = out["upper"] - out["lower"]
    out["interval_excludes_zero"] = (out["lower"] > 0) | (out["upper"] < 0)
    return out.sort_values("date", ascending=False).reset_index(drop=True)


def selection_value(events: pd.DataFrame, strategy: str) -> pd.Series:
    """Did the conformal gate reject worse trades than it accepted?

    Uses the counterfactual net return the walk-forward stored for EVERY candidate
    signal (taken or not), so accepted and rejected are scored the same way.
    """
    ev = events[(events["strategy"] == strategy) & events["gate_ruled"]]
    acc = ev.loc[ev["accepted"], "counterfactual_net_return"].dropna()
    rej = ev.loc[~ev["accepted"], "counterfactual_net_return"].dropna()
    return pd.Series({
        "n_signals": len(ev), "n_accepted": len(acc), "n_rejected": len(rej),
        "mean_ret_accepted": acc.mean(), "mean_ret_rejected": rej.mean(),
        "win_rate_accepted": (acc > 0).mean() if len(acc) else np.nan,
        "win_rate_rejected": (rej > 0).mean() if len(rej) else np.nan,
        "difference": acc.mean() - rej.mean() if len(acc) and len(rej) else np.nan,
    })
