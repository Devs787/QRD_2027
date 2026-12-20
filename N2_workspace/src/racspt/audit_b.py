"""Independent audit of Addendum B outputs (Steps 1 and 7 of the remaining-work list).

Each check re-derives a number from the RAW walk-forward files (events.csv,
forecasts.csv, windows.csv), with code written separately from racspt.reliability, and
compares it with what scripts/label_study.py saved. A check returns a dict with
``check``, ``ok`` and ``detail`` so the script can print one table.
"""

from __future__ import annotations

from typing import Dict, List

import numpy as np
import pandas as pd
from scipy import stats


def _row(check: str, ok: bool, detail: str) -> Dict[str, object]:
    return {"check": check, "ok": bool(ok), "detail": detail}


def trading_calendar(fc: pd.DataFrame) -> pd.DatetimeIndex:
    return pd.DatetimeIndex(sorted(pd.to_datetime(fc["date"]).unique()))


def exit_dates(dates: pd.Series, days: pd.Series, cal: pd.DatetimeIndex) -> pd.Series:
    """Close on which a counterfactual trade's outcome is known: signal date + held days.

    backtest._counterfactual_return enters at the signal day's close and earns
    returns from day start+1, so the outcome is final at the close of start + held.
    """
    pos = cal.searchsorted(pd.to_datetime(dates))
    out = pos + days.astype(int).to_numpy()
    return pd.Series(cal[np.minimum(out, len(cal) - 1)], index=dates.index)


def audit_duplicates(pred: pd.DataFrame, name: str) -> List[dict]:
    d = int(pred.duplicated(["date", "pair"]).sum())
    return [_row(f"{name}: no duplicate (date, pair)", d == 0, f"{d} duplicates in {len(pred)} rows")]


def audit_labels(pred: pd.DataFrame, events: pd.DataFrame, strategy: str, label: str,
                 rt_cost: float) -> List[dict]:
    """Recompute the label from events.csv and compare with the saved `win` column."""
    ev = events[(events["strategy"] == strategy) & events["gate_ruled"]]
    key = ev.set_index(["date", "pair"])
    p = pred.set_index(["date", "pair"])
    e = key.loc[p.index]
    if label == "L1_meaningful_profit":
        y = e["counterfactual_net_return"] > rt_cost
    else:
        y = e["counterfactual_exit"] == "convergence"
    mism = int((y.to_numpy() != p["win"].astype(bool).to_numpy()).sum())
    ret_mism = int((~np.isclose(e["counterfactual_net_return"].to_numpy(),
                                p["counterfactual_net_return"].to_numpy())).sum())
    return [_row(f"{label}: label recomputed from events.csv", mism == 0,
                 f"{mism} mismatches of {len(p)}"),
            _row(f"{label}: net return matches events.csv", ret_mism == 0,
                 f"{ret_mism} mismatches")]


def audit_embargo(pred: pd.DataFrame, events: pd.DataFrame, windows: pd.DataFrame,
                  strategy: str, embargo_bdays: int, cal: pd.DatetimeIndex) -> List[dict]:
    """Every signal a window's model trained on must have CLOSED before that window began.

    Re-derives the training set the way the prereg defines it (signal date < trade_start
    - embargo business days) and checks the latest exit date against trade_start; also
    re-derives n_train.
    """
    ev = events[(events["strategy"] == strategy) & events["gate_ruled"]
                & events["counterfactual_net_return"].notna()].copy()
    ev["date"] = pd.to_datetime(ev["date"])
    ev["exit"] = exit_dates(ev["date"], ev["counterfactual_days"], cal)
    worst_margin, n_bad_ntrain = None, 0
    pred = pred.copy()
    pred["date"] = pd.to_datetime(pred["date"])
    for w, g in pred.groupby("window"):
        start = pd.Timestamp(windows.loc[windows["window"] == w, "trade_start"].iloc[0])
        tr = ev[ev["date"] < start - pd.offsets.BDay(embargo_bdays)]
        margin = (start - tr["exit"].max()).days
        worst_margin = margin if worst_margin is None else min(worst_margin, margin)
        # build_signals drops rows with missing features, so n_train can only be <= this
        if g["n_train"].iloc[0] > len(tr):
            n_bad_ntrain += 1
        if not (g["date"] >= start).all():
            n_bad_ntrain += 1
    return [_row("embargo: latest training exit is before test-window start",
                 worst_margin is not None and worst_margin > 0,
                 f"smallest gap {worst_margin} calendar days"),
            _row("embargo: n_train <= re-derived training set; tests start at trade_start",
                 n_bad_ntrain == 0, f"{n_bad_ntrain} windows violate")]


def recompute_b_verdict(pred: pd.DataFrame, n_bins: int, p_max: float) -> Dict[str, float]:
    """B1/B2 numbers from the saved predictions, independently of reliability.py."""
    y = pred["win"].astype(float).to_numpy()
    p = pred["p_primary"].to_numpy()
    b = np.mean((p - y) ** 2)
    b0 = np.mean((pred["base_rate"].to_numpy() - y) ** 2)
    order = np.argsort(np.argsort(p, kind="stable"), kind="stable")   # ranks 0..n-1
    q = (order * n_bins) // len(p)
    top, bot = y[q == n_bins - 1].mean(), y[q == 0].mean()
    take = pred["decision"] != "NO_TRADE"
    r = pred.loc[take, "counterfactual_net_return"]
    t = stats.ttest_1samp(r, 0.0, alternative="greater")
    return {"bss": 1 - b / b0, "top_minus_bottom": top - bot, "mean_net_ret": r.mean(),
            "p_value": t.pvalue, "n": int(take.sum()),
            "all_mean": pred["counterfactual_net_return"].mean(),
            "B1": bool(1 - b / b0 > 0 and top > bot),
            "B2": bool(r.mean() > 0 and t.pvalue < p_max
                       and r.mean() > pred["counterfactual_net_return"].mean())}


def audit_decisions(pred: pd.DataFrame) -> List[dict]:
    """Decision column obeys the Addendum B rule exactly, and BUY/SELL follows the side."""
    ok = (pred["p_primary"] > pred["base_rate"]) & (pred["e_ret"] > 0) & (pred["signed_yhat"] >= 0)
    want = np.where(~ok, "NO_TRADE",
                    np.where(pred["side"] == "LONG_SPREAD", "BUY_SPREAD", "SELL_SPREAD"))
    bad = int((want != pred["decision"].to_numpy()).sum())
    return [_row("decision rule re-applied", bad == 0, f"{bad} mismatches of {len(pred)}")]


def audit_regime_confidence(conf: pd.DataFrame, fc: pd.DataFrame, events: pd.DataFrame,
                            strategy: str, horizon: int, sample: int, seed: int) -> List[dict]:
    """Step 7: signal-level Regime-ACI values against forecasts.csv, brute force."""
    f = fc[fc["mode"] == "regime_aci"].copy()
    f["date"] = pd.to_datetime(f["date"])
    conf = conf.copy()
    conf["date"] = pd.to_datetime(conf["date"])
    m = conf.merge(f[["date", "pair", "y_hat", "lower", "upper", "alpha_t", "regime"]],
                   on=["date", "pair"], how="left", suffixes=("", "_fc"))
    rows = [_row("confidence row has a same-day regime_aci forecast",
                 m["y_hat_fc"].notna().all(), f"{int(m['y_hat_fc'].isna().sum())} unmatched")]
    for c in ("y_hat", "lower", "upper", "alpha_t"):
        bad = int((~np.isclose(m[c], m[f"{c}_fc"])).sum())
        rows.append(_row(f"confidence {c} == forecasts.csv (same date, pair)", bad == 0,
                         f"{bad} mismatches"))
    ev = events[(events["strategy"] == strategy) & events["gate_ruled"]].copy()
    ev["date"] = pd.to_datetime(ev["date"])
    e = conf.merge(ev[["date", "pair", "regime"]], on=["date", "pair"], how="left",
                   suffixes=("", "_ev"))
    rows.append(_row("signal regime == event regime (filtered label at t)",
                     (e["regime"] == e["regime_ev"]).all(),
                     f"{int((e['regime'] != e['regime_ev']).sum())} mismatches"))
    rows.append(_row("signal regime == forecast regime",
                     (m["regime"] == m["regime_fc"]).all(),
                     f"{int((m['regime'] != m['regime_fc']).sum())} mismatches"))
    # brute-force past-only coverage on a random sample
    fm = f[f["target"].notna()].copy()
    cal = pd.DatetimeIndex(sorted(fm["date"].unique()))
    pos = cal.searchsorted(fm["date"]) + horizon
    fm = fm[pos < len(cal)].copy()
    fm["mature"] = cal[pos[pos < len(cal)]]
    fm["covered"] = fm["covered"].astype(bool)
    s = conf.sample(min(sample, len(conf)), random_state=seed)
    bad, future = 0, 0
    for _, r in s.iterrows():
        past = fm[(fm["regime"] == r["regime"]) & (fm["mature"] < r["date"])]
        if len(past) != r["regime_past_n"]:
            bad += 1
        elif len(past) and not np.isclose(past["covered"].mean(), r["regime_past_coverage"]):
            bad += 1
        if len(past) and past["mature"].max() >= r["date"]:
            future += 1
    rows.append(_row(f"past-only coverage recomputed by brute force ({len(s)} signals)",
                     bad == 0, f"{bad} mismatches"))
    rows.append(_row("no matured forecast at/after the signal date is used",
                     future == 0, f"{future} violations"))
    return rows
