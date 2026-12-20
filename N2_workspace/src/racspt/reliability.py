"""Phases 10-16: prediction reliability and profit reliability, as pre-registered.

Spec: docs/research_30y/PREREG_phases10-16.md. Hypothesis ids (H1..H4) refer to it.

Prediction reliability (H1, H2) only reads forecasts.csv. Profit reliability (H3, H4) is a
walk-forward over the run's A3 signals: every model that scores window w is trained only on
signals whose counterfactual trade had closed before w opened (embargo = max_hold + extra
business days). Model choice inside a window is itself made on past data (nested
validation), so the reported numbers are out-of-sample end to end.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy import stats

from .confidence_analysis import signal_table

# ----------------------------------------------------------------------------------
# H1 / H2: prediction reliability
# ----------------------------------------------------------------------------------


def forecast_skill(fc: pd.DataFrame) -> pd.Series:
    """OOS R^2 vs the zero forecast, direction hit rate (+ binomial p), MAE.

    The point forecast is identical in every conformal mode, so one mode ("aci") is used
    to avoid counting each forecast three times.
    """
    m = fc[(fc["mode"] == "aci") & fc["target"].notna()]
    y, yh = m["target"].to_numpy(), m["y_hat"].to_numpy()
    nz = yh != 0
    hits = int((np.sign(yh[nz]) == np.sign(y[nz])).sum())
    n_nz = int(nz.sum())
    p = stats.binomtest(hits, n_nz, 0.5, alternative="greater").pvalue if n_nz else np.nan
    return pd.Series({
        "n": len(m), "oos_r2_vs_zero": 1 - np.sum((y - yh) ** 2) / np.sum(y ** 2),
        "hit_rate": hits / n_nz if n_nz else np.nan, "hit_p_value": p,
        "share_yhat_zero": float((~nz).mean()), "mae": float(np.mean(np.abs(y - yh))),
    })


def interval_reliability(fc: pd.DataFrame, mode: str, n_bins: int,
                         crash: Sequence[str]) -> Dict[str, object]:
    """Overall / per-volatility-quintile / per-regime / crash coverage for one mode.

    Quintiles of ``spread_volatility`` are the H1b binning variable: it is computed from
    data before each forecast and is the same in every variant, so the conditional
    coverage of two variants is compared on identical bins.
    """
    m = fc[(fc["mode"] == mode) & fc["target"].notna()].copy()
    m["date"] = pd.to_datetime(m["date"])
    m["width"] = (m["upper"] - m["lower"]).replace([np.inf, -np.inf], np.nan)
    m["vol_bin"] = pd.qcut(m["spread_volatility"], n_bins, labels=False, duplicates="drop")
    by_vol = m.groupby("vol_bin").agg(n=("covered", "size"), coverage=("covered", "mean"),
                                      mean_width=("width", "mean")).reset_index()
    by_reg = m.groupby("regime").agg(n=("covered", "size"), coverage=("covered", "mean"),
                                     mean_width=("width", "mean")).reset_index()
    cr = m[(m["date"] >= crash[0]) & (m["date"] <= crash[1])]
    return {
        "coverage": float(m["covered"].mean()),
        "mean_width": float(m["width"].mean()),
        "share_infinite": float(m["width"].isna().mean()),
        "cond_spread": float(by_vol["coverage"].max() - by_vol["coverage"].min()),
        "crash_coverage": float(cr["covered"].mean()) if len(cr) else np.nan,
        "by_vol": by_vol, "by_regime": by_reg,
    }


# ----------------------------------------------------------------------------------
# H3 / H4: profit reliability
# ----------------------------------------------------------------------------------

PAIR_STATS = ["half_life", "correlation", "coint_pvalue", "beta", "beta_cv"]
FEATURES: List[str] = [
    "abs_z", "signed_yhat", "margin", "width", "cost_buffer", "alpha_t",
    "spread_volatility", "vol_to_cost", "width_to_cost", "regime_bear", "regime_bull",
    *PAIR_STATS,
]


def pair_stats(pair_dir: Path) -> pd.DataFrame:
    """Selected pairs' formation statistics, keyed by (window, pair 'A-B')."""
    rows = []
    for f in sorted(Path(pair_dir).glob("W*.csv")):
        t = pd.read_csv(f)
        t = t[t["selected"].astype(bool)]
        t["window"] = int(f.stem[1:])
        t["pair"] = t["stock_a"] + "-" + t["stock_b"]
        rows.append(t[["window", "pair", *PAIR_STATS]])
    return pd.concat(rows, ignore_index=True)


def build_signals(events: pd.DataFrame, forecasts: pd.DataFrame, pstats: pd.DataFrame,
                  strategy: str, mode: str, horizon: int) -> pd.DataFrame:
    sig = signal_table(events, forecasts, strategy, mode)
    sig = sig.merge(pstats, on=["window", "pair"], how="left", validate="many_to_one")
    sig["vol_to_cost"] = sig["spread_volatility"] * np.sqrt(horizon) / sig["cost_buffer"]
    sig["width_to_cost"] = sig["width"] / sig["cost_buffer"]
    sig["regime_bear"] = (sig["regime"] == "bear").astype(float)
    sig["regime_bull"] = (sig["regime"] == "bull").astype(float)
    sig = sig.replace([np.inf, -np.inf], np.nan).dropna(subset=FEATURES)
    return sig.sort_values("date").reset_index(drop=True)


def _candidates(hp: Mapping, seed: int, cv_splits: int) -> Dict[str, object]:
    """The 6 pre-registered classifiers: {lr, rf, hgb} x {sigmoid, isotonic}.

    A dict name -> unfitted estimator: candidates are looked up by name when the nested
    selection picks one, and cloned before every fit.
    """
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import TimeSeriesSplit
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    base = {
        "lr": make_pipeline(StandardScaler(), LogisticRegression(
            C=hp["lr"]["C"], max_iter=2000, random_state=seed)),
        "rf": RandomForestClassifier(random_state=seed, n_jobs=1, **hp["rf"]),
        "hgb": HistGradientBoostingClassifier(random_state=seed, **hp["hgb"]),
    }
    return {f"{k}_{m}": CalibratedClassifierCV(est, method=m, cv=TimeSeriesSplit(cv_splits))
            for k, est in base.items() for m in ("sigmoid", "isotonic")}


def _brier(p: np.ndarray, y: np.ndarray) -> float:
    return float(np.mean((p - y) ** 2))


def walk_forward_profit(sig: pd.DataFrame, windows: pd.DataFrame, embargo_bdays: int,
                        cfg: Mapping, seed: int) -> pd.DataFrame:
    """Out-of-sample P(profit) for all 6 candidates + the nested-selected primary,
    and an expected-net-return regression, one fit per window."""
    from sklearn.base import clone
    from sklearn.ensemble import HistGradientBoostingRegressor

    cands = _candidates(cfg["models"], seed, cfg["cv_splits"])
    parts = []
    for _, w in windows.iterrows():
        start, end = pd.Timestamp(w["trade_start"]), pd.Timestamp(w["trade_end"])
        train = sig[sig["date"] < start - pd.offsets.BDay(embargo_bdays)]
        if cfg.get("train_years"):   # Addendum A: rolling, not expanding, history
            cutoff = start - pd.offsets.BDay(embargo_bdays)
            train = train[train["date"] >= cutoff - pd.DateOffset(years=cfg["train_years"])]
        test = sig[(sig["date"] >= start) & (sig["date"] <= end)]
        if len(train) < cfg["min_train"] or test.empty or train["win"].nunique() < 2:
            continue
        # nested selection: validate on the most recent val_frac of training signals,
        # fit on signals that had closed before that validation block began
        v0 = train["date"].iloc[int(len(train) * (1 - cfg["val_frac"]))]
        inner = train[train["date"] < v0 - pd.offsets.BDay(embargo_bdays)]
        val = train[train["date"] >= v0]
        val_brier = {}
        if len(inner) >= cfg["min_train"] // 2 and inner["win"].nunique() == 2:
            for name, est in cands.items():
                m = clone(est).fit(inner[FEATURES], inner["win"])
                val_brier[name] = _brier(m.predict_proba(val[FEATURES])[:, 1],
                                         val["win"].to_numpy(float))
        chosen = min(val_brier, key=val_brier.get) if val_brier else cfg["fallback_model"]

        out = test[["date", "pair", "side", "window", "accepted", "win", "signed_yhat",
                    "counterfactual_net_return"]].copy()
        out["base_rate"] = train["win"].mean()
        out["n_train"] = len(train)
        out["chosen"] = chosen
        for name, est in cands.items():
            out[f"p_{name}"] = clone(est).fit(train[FEATURES], train["win"]).predict_proba(
                test[FEATURES])[:, 1]
        out["p_primary"] = out[f"p_{chosen}"]
        reg = HistGradientBoostingRegressor(random_state=seed, **cfg["regressor"])
        out["e_ret"] = reg.fit(train[FEATURES], train["counterfactual_net_return"]
                               ).predict(test[FEATURES])
        parts.append(out)
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def profit_scores(pred: pd.DataFrame, n_bins: int) -> pd.DataFrame:
    """Brier skill vs base rate and top-vs-bottom quintile win rate, per model."""
    y = pred["win"].to_numpy(float)
    b0 = _brier(pred["base_rate"].to_numpy(), y)
    rows = []
    for c in [c for c in pred.columns if c.startswith("p_")]:
        p = pred[c].to_numpy()
        q = pd.qcut(pd.Series(p).rank(method="first"), n_bins, labels=False)
        wr = pd.Series(y).groupby(q).mean()
        rows.append({"model": c, "n": len(p), "brier": _brier(p, y), "brier_base": b0,
                     "bss": 1 - _brier(p, y) / b0, "win_top_q": wr.iloc[-1],
                     "win_bottom_q": wr.iloc[0]})
    return pd.DataFrame(rows)


def decide(pred: pd.DataFrame, p_min: float, eret_min: float) -> pd.DataFrame:
    """H4 decision engine: TRADE only if P > p_min, E[ret] > eret_min, signed y_hat >= 0."""
    d = pred.copy()
    ok = (d["p_primary"] > p_min) & (d["e_ret"] > eret_min) & (d["signed_yhat"] >= 0)
    act = np.where(d["side"] == "LONG_SPREAD", "BUY_SPREAD", "SELL_SPREAD")
    d["decision"] = np.where(ok, act, "NO_TRADE")
    return d


def decision_table(d: pd.DataFrame, p_min: float) -> pd.DataFrame:
    def row(name, r):
        r = r.dropna()
        t = stats.ttest_1samp(r, 0.0, alternative="greater") if len(r) > 2 else None
        return {"rule": name, "n": len(r), "mean_net_ret": r.mean(),
                "win_rate": (r > 0).mean() if len(r) else np.nan,
                "t_stat": t.statistic if t else np.nan, "p_value": t.pvalue if t else np.nan}
    r = d["counterfactual_net_return"]
    return pd.DataFrame([
        row("decision_engine (H4)", r[d["decision"] != "NO_TRADE"]),
        row(f"P_primary>{p_min} only", r[d["p_primary"] > p_min]),
        row("A3 conformal gate", r[d["accepted"]]),
        row("all signals", r),
    ])


def per_pair(d: pd.DataFrame, min_n: int) -> pd.DataFrame:
    """'Two-stock' reliability: per pair with >= min_n out-of-sample signals."""
    rows = []
    for pair, g in d.groupby("pair"):
        if len(g) < min_n:
            continue
        y = g["win"].to_numpy(float)
        taken = g[g["decision"] != "NO_TRADE"]["counterfactual_net_return"]
        rows.append({"pair": pair, "n": len(g), "win_rate": y.mean(),
                     "brier": _brier(g["p_primary"].to_numpy(), y),
                     "brier_base": _brier(g["base_rate"].to_numpy(), y),
                     "mean_p": g["p_primary"].mean(), "n_trade": len(taken),
                     "mean_net_ret_traded": taken.mean() if len(taken) else np.nan})
    return pd.DataFrame(rows).sort_values("n", ascending=False)


# ----------------------------------------------------------------------------------
# Addendum B: alternative labels and Regime-ACI confidence per signal
# ----------------------------------------------------------------------------------


def past_regime_coverage(fc: pd.DataFrame, sig: pd.DataFrame, mode: str,
                         horizon: int) -> pd.DataFrame:
    """For each signal: coverage of ``mode`` in the signal's regime over forecasts whose
    target had matured strictly BEFORE the signal date (expanding, past data only).

    A forecast issued on trading day t matures on t + horizon trading days; the trading
    calendar is the sorted set of forecast dates (windows are contiguous).
    """
    f = fc[(fc["mode"] == mode) & fc["target"].notna()].copy()
    f["date"] = pd.to_datetime(f["date"])
    cal = pd.DatetimeIndex(sorted(f["date"].unique()))
    pos = cal.searchsorted(f["date"]) + horizon
    f = f[pos < len(cal)]
    f["mature"] = cal[pos[pos < len(cal)]]
    out = np.full(len(sig), np.nan)
    n_out = np.zeros(len(sig), dtype=int)
    for reg, g in f.groupby("regime"):
        g = g.sort_values("mature")
        m = g["mature"].to_numpy()
        cum = np.concatenate([[0], np.cumsum(g["covered"].astype(float).to_numpy())])
        idx = np.where(sig["regime"].to_numpy() == reg)[0]
        k = np.searchsorted(m, sig["date"].to_numpy()[idx], side="left")  # mature < date
        n_out[idx] = k
        with np.errstate(invalid="ignore", divide="ignore"):
            out[idx] = np.where(k > 0, cum[k] / np.maximum(k, 1), np.nan)
    return pd.DataFrame({"regime_past_coverage": out, "regime_past_n": n_out},
                        index=sig.index)


def decide_vs_base(pred: pd.DataFrame, eret_min: float) -> pd.DataFrame:
    """Addendum B rule: TRADE iff P > training base rate, E[ret] > eret_min, signed y_hat >= 0."""
    d = pred.copy()
    ok = (d["p_primary"] > d["base_rate"]) & (d["e_ret"] > eret_min) & (d["signed_yhat"] >= 0)
    act = np.where(d["side"] == "LONG_SPREAD", "BUY_SPREAD", "SELL_SPREAD")
    d["decision"] = np.where(ok, act, "NO_TRADE")
    return d
