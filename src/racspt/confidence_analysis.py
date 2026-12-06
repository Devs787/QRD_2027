"""Phases 6-9 of the 30-year exploration: does confidence mean anything for trading?

Everything here reads a finished walk-forward folder (events.csv, forecasts.csv,
windows.csv). Nothing is refitted on the evaluation data:

* Phases 6-8 only *slice* stored forecasts/events by quantities known at signal time.
* Phase 9 (probability of profit) is itself a walk-forward: the model scoring window w
  is trained only on signals whose trades had CLOSED before window w opened (an embargo
  of max_hold + extra business days), so no outcome it learns from is in its future.

Terms, kept separate on purpose:
  coverage        - share of realised spread changes inside the conformal interval.
  margin          - how far the gate interval clears the cost buffer in the trade's
                    direction (the gate accepts when margin > 0).
  P(profit)       - a logistic-regression estimate that a signal's net (after-cost)
                    counterfactual return is > 0. A different object from coverage.
"""

from __future__ import annotations

from typing import Dict, List, Sequence

import numpy as np
import pandas as pd

SIDE_DIR = {"LONG_SPREAD": 1.0, "SHORT_SPREAD": -1.0}


# ----------------------------------------------------------------------------------
# Shared: one table of signals with everything known at signal time + the outcome
# ----------------------------------------------------------------------------------


def signal_table(events: pd.DataFrame, forecasts: pd.DataFrame, strategy: str,
                 mode: str) -> pd.DataFrame:
    """Every gate-ruled z-signal of ``strategy`` joined to its ``mode`` forecast.

    A DataFrame because each row is one signal with ~15 mixed-type fields that are then
    grouped, binned and fed to a model -- the tabular case DataFrames exist for.
    """
    ev = events[(events["strategy"] == strategy) & events["gate_ruled"]].copy()
    ev = ev[ev["counterfactual_net_return"].notna()]
    fc = forecasts[forecasts["mode"] == mode][
        ["date", "pair", "alpha_t", "q", "q_gate", "target", "spread_volatility"]]
    df = ev.merge(fc, on=["date", "pair"], how="left", validate="many_to_one")
    df["date"] = pd.to_datetime(df["date"])
    d = df["side"].map(SIDE_DIR)
    df["dir"] = d
    df["signed_yhat"] = d * df["y_hat"]                 # > 0: model agrees with z
    # Gate bound in the trade direction, minus the cost it has to clear.
    df["margin"] = np.where(d > 0, df["gate_lower"], -df["gate_upper"]) - df["cost_buffer"]
    df["width"] = df["upper"] - df["lower"]
    df["abs_z"] = df["z"].abs()
    df["signed_target"] = d * df["target"]
    df["win"] = df["counterfactual_net_return"] > 0
    return df.sort_values("date").reset_index(drop=True)


PERF_COLS = ["counterfactual_net_return", "win"]


def _perf(g: pd.DataFrame) -> pd.Series:
    r = g["counterfactual_net_return"]
    return pd.Series({"n": len(g), "mean_net_ret": r.mean(), "win_rate": g["win"].mean(),
                      "total_net_ret": r.sum()})


# ----------------------------------------------------------------------------------
# Phase 6: gate investigation
# ----------------------------------------------------------------------------------


def gate_investigation(sig: pd.DataFrame, n_bins: int) -> Dict[str, pd.DataFrame]:
    """Five slices of 'confidence vs realised after-cost outcome'.

    Bins are quantiles over the WHOLE sample: descriptive only, nothing is selected
    with them, so using full-sample cut points is not look-ahead in a trading sense.
    """
    out: Dict[str, pd.DataFrame] = {}
    out["accepted_vs_rejected"] = sig.groupby("accepted")[PERF_COLS].apply(_perf).reset_index()

    # 1. does the gate interval exclude zero (ignoring cost) in the trade direction?
    excl = np.where(sig["dir"] > 0, sig["gate_lower"] > 0, sig["gate_upper"] < 0)
    out["gate_excludes_zero"] = sig.groupby(pd.Series(excl, name="excludes_zero")
                                            )[PERF_COLS].apply(_perf).reset_index()

    # 2. direction: does the sign of the forecast match the realised h-day change?
    m = sig[sig["target"].notna() & (sig["y_hat"] != 0)]
    out["direction"] = pd.DataFrame([{
        "n": len(m),
        "forecast_sign_hit": float((np.sign(m["y_hat"]) == np.sign(m["target"])).mean()),
        "mean_reversion_hit": float((m["signed_target"] > 0).mean()),
        "share_yhat_exactly_zero": float((sig["y_hat"] == 0).mean()),
        "corr_signed_yhat_vs_net_ret": float(sig["signed_yhat"].corr(
            sig["counterfactual_net_return"])),
    }])

    # 3. narrow vs wide intervals
    sig = sig.assign(width_bin=pd.qcut(sig["width"], n_bins, labels=False,
                                       duplicates="drop"))
    out["by_width"] = sig.groupby("width_bin")[PERF_COLS].apply(_perf).join(
        sig.groupby("width_bin")["width"].mean().rename("mean_width")).reset_index()

    # 4. confidence level: margin deciles stand in for "stricter / looser alpha_gate":
    #    a stricter gate accepts only the top bins, a looser one goes further down.
    sig = sig.assign(margin_bin=pd.qcut(sig["margin"], n_bins, labels=False,
                                        duplicates="drop"))
    out["by_margin"] = sig.groupby("margin_bin")[PERF_COLS].apply(_perf).join(
        sig.groupby("margin_bin")["margin"].mean().rename("mean_margin")).reset_index()

    # 5. regimes
    out["by_regime_accepted"] = sig.groupby(["regime", "accepted"])[PERF_COLS].apply(
        _perf).reset_index()
    return out


# ----------------------------------------------------------------------------------
# Phase 7: crash-period behaviour
# ----------------------------------------------------------------------------------


def crash_profile(forecasts: pd.DataFrame, index: pd.Series, mode: str,
                  start: str, end: str, vol_window: int) -> pd.DataFrame:
    """Weekly path of coverage, error, width, alpha_t, bear share and index vol."""
    fc = forecasts[forecasts["mode"] == mode].copy()
    fc["date"] = pd.to_datetime(fc["date"])
    fc = fc[(fc["date"] >= start) & (fc["date"] <= end) & fc["target"].notna()]
    fc["abs_err"] = (fc["target"] - fc["y_hat"]).abs()
    fc["half_width"] = (fc["upper"] - fc["lower"]) / 2
    fc["bear"] = fc["regime"] == "bear"
    lr = np.log(index).diff()
    vol = (lr.rolling(vol_window).std() * np.sqrt(252)).rename("index_vol_ann")
    wk = fc.set_index("date").resample("W-FRI").agg(
        {"covered": "mean", "abs_err": "mean", "half_width": "mean",
         "alpha_t": "mean", "bear": "mean", "pair": "count"}
    ).rename(columns={"pair": "n", "covered": "coverage", "bear": "bear_share"})
    wk["err_over_halfwidth"] = wk["abs_err"] / wk["half_width"]
    wk = wk.join(vol.resample("W-FRI").last())
    return wk[wk["n"] > 0]


# ----------------------------------------------------------------------------------
# Phase 8: interval calibration
# ----------------------------------------------------------------------------------


def interval_reliability(forecasts: pd.DataFrame, mode: str, n_bins: int,
                         scale_grid: Sequence[float]) -> Dict[str, pd.DataFrame]:
    """Conditional coverage by width bin, and coverage as the interval is rescaled.

    * by_width: an honest interval covers ~90% in EVERY width bin, not just on average.
      Bins use the width itself, which is known when the forecast is made.
    * scaled: share of |target - y_hat| <= k * half_width. At k=1 this is the coverage;
      how steeply it rises around k=1 shows whether errors are tight around the edge
      (calibrated) or the interval is mostly too wide/too narrow.
    """
    fc = forecasts[(forecasts["mode"] == mode) & forecasts["target"].notna()].copy()
    hw = (fc["upper"] - fc["lower"]) / 2
    fc = fc[np.isfinite(hw)]
    hw = hw[np.isfinite(hw)]
    err = (fc["target"] - fc["y_hat"]).abs()
    fc["width_bin"] = pd.qcut(hw, n_bins, labels=False, duplicates="drop")
    by_w = fc.groupby("width_bin").agg(n=("covered", "size"), coverage=("covered", "mean"))
    by_w["mean_half_width"] = hw.groupby(fc["width_bin"]).mean()
    by_w["mean_abs_err"] = err.groupby(fc["width_bin"]).mean()
    scaled = pd.DataFrame([{"k": k, "coverage": float((err <= k * hw).mean())}
                           for k in scale_grid])
    return {"by_width": by_w.reset_index(), "scaled": scaled}


# ----------------------------------------------------------------------------------
# Phase 9: probability of profit (walk-forward, embargoed)
# ----------------------------------------------------------------------------------

POP_FEATURES: List[str] = ["abs_z", "signed_yhat", "margin", "width", "cost_buffer",
                           "alpha_t", "spread_volatility", "regime_bear", "regime_bull"]


def _features(df: pd.DataFrame) -> pd.DataFrame:
    x = df.copy()
    x["regime_bear"] = (x["regime"] == "bear").astype(float)
    x["regime_bull"] = (x["regime"] == "bull").astype(float)
    return x[POP_FEATURES].astype(float)


def walk_forward_pop(sig: pd.DataFrame, windows: pd.DataFrame, embargo_bdays: int,
                     min_train: int, C: float, seed: int,
                     calibrations: Sequence[str], cv_splits: int) -> pd.DataFrame:
    """Out-of-sample P(net profit > 0) for every signal, one model per window.

    For window w (trade_start s_w), training rows are signals dated before
    s_w - embargo_bdays: their counterfactual trade (<= max_hold days) has closed, so
    its outcome was knowable on s_w. Windows with fewer than ``min_train`` such rows
    are skipped (no prediction rather than a guess). Also returns the training-set base
    rate, the no-skill baseline every probability must beat.
    """
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import TimeSeriesSplit
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    sig = sig.dropna(subset=POP_FEATURES[:-2] + ["counterfactual_net_return"]).copy()
    parts = []
    for _, w in windows.iterrows():
        start, end = pd.Timestamp(w["trade_start"]), pd.Timestamp(w["trade_end"])
        cutoff = start - pd.offsets.BDay(embargo_bdays)
        train = sig[sig["date"] < cutoff]
        test = sig[(sig["date"] >= start) & (sig["date"] <= end)]
        if len(train) < min_train or test.empty or train["win"].nunique() < 2:
            continue
        xt, yt, xs = _features(train), train["win"].values, _features(test)
        out = test[["date", "pair", "side", "window", "accepted", "win",
                    "counterfactual_net_return"]].copy()
        out["base_rate"] = yt.mean()
        out["n_train"] = len(train)
        for cal in calibrations:
            lr = make_pipeline(StandardScaler(),
                               LogisticRegression(C=C, max_iter=1000, random_state=seed))
            if cal == "none":
                model = lr.fit(xt, yt)
            else:  # internal CV on PAST data only, in time order
                model = CalibratedClassifierCV(lr, method=cal,
                                               cv=TimeSeriesSplit(cv_splits)).fit(xt, yt)
            out[f"p_{cal}"] = model.predict_proba(xs)[:, 1]
        parts.append(out)
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def pop_scores(pred: pd.DataFrame, cols: Sequence[str], n_bins: int,
               threshold: float) -> Dict[str, pd.DataFrame]:
    """Brier / log-loss vs base rate, reliability bins, and trading on P > threshold."""
    y = pred["win"].astype(float).values
    eps = 1e-12
    rows, rel, trade = [], [], []
    for c in ["base_rate", *cols]:
        p = pred[c].clip(eps, 1 - eps).values
        rows.append({"model": c, "n": len(p), "brier": float(np.mean((p - y) ** 2)),
                     "log_loss": float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))),
                     "mean_p": float(p.mean()), "realised_win_rate": float(y.mean())})
        if c == "base_rate":
            continue
        b = pd.cut(pred[c], np.linspace(0, 1, n_bins + 1), include_lowest=True)
        g = pred.groupby(b, observed=True).agg(n=("win", "size"), mean_p=(c, "mean"),
                                               realised=("win", "mean"))
        rel.append(g.reset_index().rename(columns={c: "p_bin"}).assign(model=c))
        take = pred[pred[c] > threshold]
        trade.append({"model": c, "rule": f"P>{threshold}", "n": len(take),
                      "mean_net_ret": take["counterfactual_net_return"].mean(),
                      "win_rate": take["win"].mean()})
    trade.append({"model": "all_signals", "rule": "take every z-signal", "n": len(pred),
                  "mean_net_ret": pred["counterfactual_net_return"].mean(),
                  "win_rate": pred["win"].mean()})
    acc = pred[pred["accepted"]]
    trade.append({"model": "conformal_gate", "rule": "A3 accepted", "n": len(acc),
                  "mean_net_ret": acc["counterfactual_net_return"].mean(),
                  "win_rate": acc["win"].mean()})
    return {"scores": pd.DataFrame(rows),
            "reliability": pd.concat(rel, ignore_index=True) if rel else pd.DataFrame(),
            "trading": pd.DataFrame(trade)}


def decisions(pred: pd.DataFrame, col: str, threshold: float) -> pd.DataFrame:
    """BUY (long spread) / SELL (short spread) / NO TRADE with the estimated P(profit)."""
    d = pred.copy()
    act = np.where(d["side"] == "LONG_SPREAD", "BUY_SPREAD", "SELL_SPREAD")
    d["decision"] = np.where(d[col] > threshold, act, "NO_TRADE")
    d["p_profit"] = d[col]
    return d[["date", "pair", "side", "p_profit", "base_rate", "decision",
              "counterfactual_net_return"]]
