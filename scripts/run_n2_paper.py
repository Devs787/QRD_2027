#!/usr/bin/env python3
"""Implementation of the N2 paper: "Regime-Aware Conformal Selective Pairs Trading".

Reconstructs Sections III-IV with documented assumptions on the 20 Indian equities
and NIFTY 50 benchmark, and exports computed results without reading paper targets.

Usage:
    PYTHONPATH=src .venv/bin/python scripts/run_n2_paper.py --config configs/n2_paper.yaml
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import yaml
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from statsmodels.tsa.stattools import coint

from types import SimpleNamespace
from racspt.config import DataCfg
from racspt.data import load_market
from racspt.metrics import max_drawdown, sharpe
from racspt.pairs import beta_stability_cv, half_life, hedge_ratio, spread_series
from racspt.regime import fit_regime_model, filtered_labels


@dataclass
class N2Window:
    idx: int
    form_start: int
    form_end: int
    trade_start: int
    trade_end: int


def build_n2_windows(n_rows: int, wcfg: dict) -> List[N2Window]:
    """Chronological walk-forward windows matching Table I (504d formation, 126d trading)."""
    f_len = int(wcfg["formation_days"])
    t_len = int(wcfg["trading_days"])
    step = int(wcfg["step_days"])
    start = int(wcfg.get("warmup_days", 0))
    include_tail = bool(wcfg.get("include_partial_tail", True))

    windows: List[N2Window] = []
    idx = 0
    while start + f_len < n_rows:
        te = min(start + f_len + t_len, n_rows)
        if not include_tail and (te - (start + f_len)) < t_len:
            break
        windows.append(
            N2Window(
                idx=idx,
                form_start=start,
                form_end=start + f_len,
                trade_start=start + f_len,
                trade_end=te,
            )
        )
        idx += 1
        start += step
    return windows


def shadow_trade_formation(
    la: np.ndarray,
    lb: np.ndarray,
    alpha: float,
    beta: float,
    z_window: int,
    z_entry: float,
    z_exit: float,
    z_stop: float,
    max_hold: int,
    c_leg: float,
    z_min_periods: Optional[int] = None,
) -> Tuple[int, float]:
    """Run simple z-score shadow trading on the formation window to screen profitability."""
    s = spread_series(la, lb, alpha, beta)
    s_ser = pd.Series(s)
    mu = s_ser.rolling(z_window, min_periods=z_min_periods or z_window).mean().to_numpy()
    sd = s_ser.rolling(z_window, min_periods=z_min_periods or z_window).std(ddof=1).to_numpy()
    z = np.where(sd > 1e-12, (s - mu) / sd, np.nan)

    cost_rt = 2.0 * c_leg
    pos = 0
    entry_s = 0.0
    hold = 0
    trade_rets: List[float] = []

    for t in range(z_min_periods - 1 if z_min_periods else z_window, len(s)):
        zt = z[t]
        if not np.isfinite(zt):
            continue
        if pos == 0:
            if zt <= -z_entry:
                pos = 1
                entry_s = s[t]
                hold = 0
            elif zt >= z_entry:
                pos = -1
                entry_s = s[t]
                hold = 0
        else:
            hold += 1
            exit_now = (
                (pos == 1 and zt >= -z_exit)
                or (pos == -1 and zt <= z_exit)
                or abs(zt) >= z_stop
                or hold >= max_hold
                or t == len(s) - 1
            )
            if exit_now:
                raw_ret = pos * (s[t] - entry_s) / (1.0 + abs(beta))
                trade_rets.append((raw_ret - cost_rt) * 1e4)  # in bp
                pos = 0

    if not trade_rets:
        return 0, 0.0
    return len(trade_rets), float(np.mean(trade_rets))


def screen_pairs_n2(
    formation_prices: pd.DataFrame,
    pcfg: dict,
    tcfg: dict,
    z_window: int,
) -> Tuple[List[dict], dict]:
    """Run N2 pair screening (Table II stages) on a single formation window."""
    tickers = list(formation_prices.columns)
    log_p = np.log(formation_prices)
    corr = log_p.diff().dropna().corr()
    hl_lo, hl_hi = pcfg["half_life_range"]
    half_n = len(formation_prices) // 2

    counts = {
        "tested": 0,
        "corr_passed": 0,
        "coint_passed": 0,
        "pos_beta": 0,
        "stability_passed": 0,
        "halflife_passed": 0,
        "initial_selected": 0,
        "two_half_coint": 0,
        "shadow_passed": 0,
        "n2_selected": 0,
    }

    candidates: List[dict] = []
    for a, b in itertools.combinations(tickers, 2):
        counts["tested"] += 1
        rho = corr.at[a, b] if (a in corr.index and b in corr.columns) else np.nan
        if not np.isfinite(rho) or rho < pcfg["min_corr"]:
            continue
        counts["corr_passed"] += 1

        la = log_p[a].to_numpy()
        lb = log_p[b].to_numpy()
        try:
            _, pval, _ = coint(la, lb, trend="c", maxlag=pcfg.get("coint_maxlag"), autolag="aic")
        except Exception:
            continue
        if not np.isfinite(pval) or pval > pcfg["pvalue_max"]:
            continue
        counts["coint_passed"] += 1

        al, be = hedge_ratio(la, lb)
        if not np.isfinite(be) or be <= 0.0:
            continue
        counts["pos_beta"] += 1

        cv = beta_stability_cv(la, lb, int(pcfg["beta_blocks"]), beta_full=be)
        if not np.isfinite(cv) or cv > pcfg["beta_cv_max"]:
            continue
        counts["stability_passed"] += 1

        hl = half_life(spread_series(la, lb, al, be))
        if not np.isfinite(hl) or hl < hl_lo or hl > hl_hi:
            continue
        counts["halflife_passed"] += 1

        candidates.append(
            {
                "a": a,
                "b": b,
                "alpha": float(al),
                "beta": float(be),
                "pvalue": float(pval),
                "half_life": float(hl),
                "beta_cv": float(cv),
                "corr": float(rho),
            }
        )

    candidates.sort(key=lambda r: r["pvalue"])
    initial = candidates[: int(pcfg["K"])]
    counts["initial_selected"] = len(initial)

    selected: List[dict] = []
    for cand in initial:
        la = log_p[cand["a"]].to_numpy()
        lb = log_p[cand["b"]].to_numpy()
        try:
            _, p1, _ = coint(la[:half_n], lb[:half_n], trend="c", maxlag=pcfg.get("coint_maxlag"), autolag="aic")
            _, p2, _ = coint(la[half_n:], lb[half_n:], trend="c", maxlag=pcfg.get("coint_maxlag"), autolag="aic")
        except Exception:
            continue
        if p1 > pcfg["two_half_pvalue_max"] or p2 > pcfg["two_half_pvalue_max"]:
            continue
        counts["two_half_coint"] += 1

        n_sh, avg_bp = shadow_trade_formation(
            la,
            lb,
            cand["alpha"],
            cand["beta"],
            z_window=z_window,
            z_min_periods=pcfg.get("shadow_min_periods"),
            z_entry=float(tcfg["z_entry"]),
            z_exit=float(tcfg["z_exit"]),
            z_stop=float(tcfg["z_stop"]),
            max_hold=int(pcfg.get("shadow_max_hold", tcfg["max_hold"])),
            c_leg=float(tcfg["c_leg"]),
        )
        if n_sh >= int(pcfg["shadow_min_trades"]) and avg_bp >= float(pcfg["shadow_min_avg_bp"]):
            counts["shadow_passed"] += 1
            counts["n2_selected"] += 1
            cand["shadow_trades"] = n_sh
            cand["shadow_avg_bp"] = avg_bp
            selected.append(cand)

    return selected, counts


def build_pair_features(
    log_a: np.ndarray,
    log_b: np.ndarray,
    mkt_ret: np.ndarray,
    alpha: float,
    beta: float,
    z_window: int,
    horizon: int,
    z_min_periods: Optional[int] = None,
) -> pd.DataFrame:
    """Build Equation (7) feature matrix Ft and Equation (8) target Yt = S_{t+h} - S_t."""
    s = spread_series(log_a, log_b, alpha, beta)
    s_ser = pd.Series(s)
    mu = s_ser.rolling(z_window, min_periods=z_min_periods or z_window).mean()
    sd = s_ser.rolling(z_window, min_periods=z_min_periods or z_window).std(ddof=1)
    z = (s_ser - mu) / sd.replace(0.0, np.nan)
    ds = s_ser.diff()
    ra = pd.Series(log_a).diff()
    rb = pd.Series(log_b).diff()
    rcorr = ra.rolling(z_window, min_periods=z_window).corr(rb)
    cov_ab = pd.Series(log_a).rolling(z_window, min_periods=z_window).cov(pd.Series(log_b))
    var_b = pd.Series(log_b).rolling(z_window, min_periods=z_window).var()
    rbeta = cov_ab / var_b.replace(0.0, np.nan)

    df = pd.DataFrame(
        {
            "S_t": s_ser,
            "Z_t": z,
            "dS_t": ds,
            "sigma_t": sd,
            "R_i": ra,
            "R_j": rb,
            "rho_ij": rcorr,
            "beta_ij": rbeta,
            "M_t": mkt_ret,
            "Y_t": s_ser.shift(-horizon) - s_ser,
        }
    )
    return df


def block_bootstrap_sharpe_ci(r: np.ndarray, block: int = 21, n_boot: int = 1000, seed: int = 42) -> Tuple[float, float]:
    """Moving-block bootstrap 95% CI for annualized Sharpe ratio."""
    n = len(r)
    if n < block * 2:
        return math.nan, math.nan
    rng = np.random.default_rng(seed)
    n_blocks = int(math.ceil(n / block))
    starts = rng.integers(0, n - block + 1, size=(n_boot, n_blocks))
    offsets = np.arange(block)
    idx = (starts[:, :, None] + offsets[None, None, :]).reshape(n_boot, -1)[:, :n]
    samples = r[idx]
    boots = [float(sharpe(s)) for s in samples]
    return float(np.nanquantile(boots, 0.025)), float(np.nanquantile(boots, 0.975))


def cqr_quantile(scores: List[float], alpha_t: float) -> float:
    """Finite-sample conformal quantile on matured CQR nonconformity scores."""
    n = len(scores)
    if n < 5:
        return math.inf
    level = min(max((1.0 - alpha_t) * (1.0 + 1.0 / n), 0.0), 1.0)
    return float(np.quantile(np.asarray(scores, dtype=float), level))


def run_n2(cfg_raw: dict) -> dict:
    """Execute the full N2 walk-forward pipeline and return summary metrics."""
    data = DataCfg(**cfg_raw["data"])
    cfg_rac = SimpleNamespace(name=cfg_raw["name"], seed=cfg_raw["seed"], data=data,
                              regime=SimpleNamespace(**cfg_raw["regime"]))
    market = load_market(cfg_rac)
    prices = market.panel.loc[data.start:data.end, list(data.tickers)]
    index_prices = market.index

    # Align index & equity dates
    common_dates = prices.index.intersection(index_prices.index)
    prices = prices.loc[common_dates]
    index_prices = index_prices.loc[common_dates]
    mkt_ret = np.log(index_prices).diff().fillna(0.0).to_numpy()

    if prices.empty or str(prices.index[0].date()) != data.start or str(prices.index[-1].date()) != data.end:
        raise ValueError("Input dates do not cover the configured paper sample")
    signals = []
    audit = []
    trace = []
    windows = build_n2_windows(len(prices), cfg_raw["windows"])
    if cfg_raw.get("pooled_v2", False):
        from n2_bridge import run_pooled
        return run_pooled(cfg_raw, prices, index_prices, windows)
    pcfg = cfg_raw["pairs"]
    fcfg = cfg_raw["features"]
    mcfg = cfg_raw["model"]
    ccfg = cfg_raw["conformal"]
    rcfg = cfg_raw["regime"]
    tcfg = cfg_raw["trade"]

    z_window = int(fcfg["z_window"])
    horizon = int(fcfg["horizon"])
    delay = int(ccfg["update_delay"])
    if delay < horizon:
        raise ValueError("ACI cannot update before the label matures")
    alpha_target = float(ccfg["alpha"])
    gamma = float(ccfg["gamma"])
    alpha_min = float(ccfg["alpha_min"])
    alpha_max = float(ccfg["alpha_max"])
    cal_win = int(ccfg["cal_window"])
    seed = int(cfg_raw["seed"])

    total_counts = {
        "tested": 0,
        "corr_passed": 0,
        "coint_passed": 0,
        "pos_beta": 0,
        "stability_passed": 0,
        "halflife_passed": 0,
        "initial_selected": 0,
        "two_half_coint": 0,
        "shadow_passed": 0,
        "n2_selected": 0,
    }

    # Aggregate collectors
    cal_y_true: List[float] = []
    cal_y_pred: List[float] = []
    oos_y_true: List[float] = []
    oos_y_pred: List[float] = []
    oos_covered: List[bool] = []
    oos_widths: List[float] = []
    oos_regimes: List[str] = []
    window_coverages: List[float] = []

    regime_counts = {"Bull": 0, "Bear": 0, "Sideways": 0}
    candidates_lb_bp: List[float] = []
    executed_trades: List[dict] = []
    daily_portfolio_returns = pd.Series(0.0, index=prices.index[windows[0].trade_start : windows[-1].trade_end])

    feature_cols = ["S_t", "Z_t", "dS_t", "sigma_t", "R_i", "R_j", "rho_ij", "beta_ij", "M_t"]
    risk_map = {"Bull": float(rcfg["risk_multiplier"]["bull"]),
                "Sideways": float(rcfg["risk_multiplier"]["sideways"]),
                "Bear": float(rcfg["risk_multiplier"]["bear"])}

    for w in windows:
        form_prices = prices.iloc[w.form_start : w.form_end]
        selected_pairs, w_counts = screen_pairs_n2(form_prices, pcfg, tcfg, z_window)
        audit.append(dict(window=w.idx, start=str(prices.index[w.trade_start].date()),
                          end=str(prices.index[w.trade_end-1].date()), **w_counts,
                          pairs="|".join(p["a"]+"-"+p["b"] for p in selected_pairs)))
        for k, v in w_counts.items():
            total_counts[k] += v

        # Filtered market regimes (fit on formation index, forward-filter through trading)
        form_dates = prices.index[w.form_start : w.form_end]
        trade_dates = prices.index[w.trade_start : w.trade_end]
        try:
            reg_model = fit_regime_model(index_prices, cfg_rac, form_dates)
            reg_series = filtered_labels(index_prices, reg_model, cfg_rac, upto=trade_dates[-1])
            trade_regimes = reg_series.reindex(trade_dates).ffill().fillna("sideways")
            for r_lbl in trade_regimes.values:
                lbl = str(r_lbl).capitalize()
                if lbl in regime_counts:
                    regime_counts[lbl] += 1
        except Exception as exc:
            raise RuntimeError(f"Regime fit failed in window {w.idx}") from exc

        if not selected_pairs:
            continue

        win_cov_flags: List[bool] = []
        active_positions: List[dict] = []

        # Pre-fit models per selected pair for this window
        pair_models = []
        for p in selected_pairs:
            la_full = np.log(prices[p["a"]].iloc[w.form_start : w.trade_end].to_numpy())
            lb_full = np.log(prices[p["b"]].iloc[w.form_start : w.trade_end].to_numpy())
            mkt_full = mkt_ret[w.form_start : w.trade_end]
            feat_df = build_pair_features(
                la_full, lb_full, mkt_full, p["alpha"], p["beta"], z_window, horizon,
                z_min_periods=fcfg.get("z_min_periods"),
            )
            f_len = w.form_end - w.form_start
            train_end = int(f_len * float(mcfg["train_frac"]))
            cal_start = train_end + horizon  # embargo = horizon

            train_df = feat_df.iloc[:train_end].dropna(subset=feature_cols + ["Y_t"])
            cal_df = feat_df.iloc[cal_start : f_len - horizon].dropna(subset=feature_cols + ["Y_t"])
            if len(train_df) < 30 or len(cal_df) < 10:
                continue

            X_tr, y_tr = train_df[feature_cols].to_numpy(), train_df["Y_t"].to_numpy()
            X_cal, y_cal = cal_df[feature_cols].to_numpy(), cal_df["Y_t"].to_numpy()

            rf = RandomForestRegressor(
                n_estimators=int(mcfg["n_estimators"]),
                max_depth=int(mcfg["max_depth"]),
                min_samples_leaf=int(mcfg["min_samples_leaf"]),
                max_features=float(mcfg["max_features"]),
                random_state=seed,
                n_jobs=1,
            ).fit(X_tr, y_tr)

            q_lo_m = GradientBoostingRegressor(
                loss="quantile",
                alpha=alpha_target / 2.0,
                n_estimators=int(mcfg["gbr_n_estimators"]),
                max_depth=int(mcfg["gbr_max_depth"]),
                learning_rate=float(mcfg["gbr_learning_rate"]),
                subsample=float(mcfg.get("gbr_subsample", 1.0)),
                min_samples_leaf=int(mcfg["gbr_min_samples_leaf"]),
                random_state=seed,
            ).fit(X_tr, y_tr)

            q_hi_m = GradientBoostingRegressor(
                loss="quantile",
                alpha=1.0 - alpha_target / 2.0,
                n_estimators=int(mcfg["gbr_n_estimators"]),
                max_depth=int(mcfg["gbr_max_depth"]),
                learning_rate=float(mcfg["gbr_learning_rate"]),
                subsample=float(mcfg.get("gbr_subsample", 1.0)),
                min_samples_leaf=int(mcfg["gbr_min_samples_leaf"]),
                random_state=seed,
            ).fit(X_tr, y_tr)

            yhat_cal = rf.predict(X_cal)
            cal_y_true.extend(y_cal.tolist())
            cal_y_pred.extend(yhat_cal.tolist())

            ql_cal = q_lo_m.predict(X_cal)
            qh_cal = q_hi_m.predict(X_cal)
            ql_cal, qh_cal = np.minimum(ql_cal, qh_cal), np.maximum(ql_cal, qh_cal)
            cal_scores = np.maximum(ql_cal - y_cal, y_cal - qh_cal)
            cal_widths = np.maximum(qh_cal - ql_cal, 1e-6)
            w_ref = float(np.quantile(cal_widths, float(tcfg["w_ref_quantile"])))

            pair_models.append(
                {
                    "pair": p,
                    "feat_df": feat_df,
                    "f_len": f_len,
                    "rf": rf,
                    "q_lo": q_lo_m,
                    "q_hi": q_hi_m,
                    "scores": deque(cal_scores[-cal_win:].tolist(), maxlen=cal_win),
                    "alpha_t": dict.fromkeys(risk_map, alpha_target),
                    "pending": deque(),  # (mature_t, y_true, lower, upper)
                    "w_ref": w_ref,
                    "open_pos": None,
                }
            )

        # Chronological day-by-day trading loop inside window w
        n_trade_days = w.trade_end - w.trade_start
        max_slots = int(tcfg["max_slots"])
        for t_rel in range(n_trade_days):
            t_date = prices.index[w.trade_start + t_rel]
            reg_raw = str(trade_regimes.iloc[t_rel]).capitalize()
            reg = reg_raw if reg_raw in risk_map else "Sideways"
            day_pnl = 0.0

            for pm in pair_models:
                row_idx = pm["f_len"] + t_rel
                # Mature pending conformal updates (5-day delay)
                while pm["pending"] and pm["pending"][0][0] <= row_idx:
                    _, origin, start_row, lo_m, hi_m, ql_m, qh_m = pm["pending"].popleft()
                    y_m = pm["feat_df"]["S_t"].iat[start_row+horizon] - pm["feat_df"]["S_t"].iat[start_row]
                    if np.isfinite(y_m):
                        sc = max(ql_m - y_m, y_m - qh_m)
                        pm["scores"].append(float(sc))
                        miss = 1.0 if (y_m < lo_m or y_m > hi_m) else 0.0
                        pm["alpha_t"][origin] = float(np.clip(pm["alpha_t"][origin] + gamma * (alpha_target - miss), alpha_min, alpha_max))

                row = pm["feat_df"].iloc[row_idx]
                x_row = row[feature_cols].to_numpy(dtype=float)
                if not np.all(np.isfinite(x_row)):
                    continue

                y_true = float(row["Y_t"])
                y_hat = float(pm["rf"].predict(x_row.reshape(1, -1))[0])
                ql = float(pm["q_lo"].predict(x_row.reshape(1, -1))[0])
                qh = float(pm["q_hi"].predict(x_row.reshape(1, -1))[0])
                q_adj = cqr_quantile(list(pm["scores"]), pm["alpha_t"][reg])
                ql, qh = sorted((ql, qh))
                q_adj = max(q_adj, -(qh-ql)/2)
                lower = ql - q_adj
                upper = qh + q_adj
                width = upper - lower

                if np.isfinite(y_true) and np.isfinite(width):
                    oos_y_true.append(y_true)
                    oos_y_pred.append(y_hat)
                    cov = lower <= y_true <= upper
                    oos_covered.append(cov)
                    win_cov_flags.append(cov)
                    oos_widths.append(width)
                    oos_regimes.append(reg)
                pm["pending"].append((row_idx + delay, reg, row_idx, lower, upper, ql, qh))

                # Position management
                z_t = float(row["Z_t"])
                s_t = float(row["S_t"])
                beta = pm["pair"]["beta"]
                cost_rt = 2.0 * float(tcfg["c_leg"])
                scale = 1.0 + abs(beta)
                hurdle = (cost_rt + float(tcfg["safety_margin"])) * scale

                trace.append(dict(date=str(t_date.date()), window=w.idx, a=pm["pair"]["a"], b=pm["pair"]["b"],
                                  intercept=pm["pair"]["alpha"], beta=beta, spread=s_t, z=z_t,
                                  regime=reg, alpha=pm["alpha_t"][reg], forecast=y_hat, realized=y_true,
                                  ql=ql, qh=qh, adjustment=q_adj, lower=lower, upper=upper, width=width,
                                  reference_width=pm["w_ref"], hurdle=hurdle, open_position=pm["open_pos"] is not None))
                if pm["open_pos"] is not None:
                    pos = pm["open_pos"]
                    day_pnl += pos["size"] / max_slots * pos["side"] * (s_t-pos["last_s"]) / scale
                    pos["last_s"] = s_t
                    pos["hold"] += 1
                    exit_reason = None
                    if (pos["side"] == 1 and z_t >= -float(tcfg["z_exit"])) or (
                        pos["side"] == -1 and z_t <= float(tcfg["z_exit"])
                    ):
                        exit_reason = "Take-profit"
                    elif abs(z_t) >= float(tcfg["z_stop"]):
                        exit_reason = "Stop-loss"
                    elif pos["hold"] >= int(tcfg["max_hold"]) or t_rel == n_trade_days - 1:
                        exit_reason = "Time-stop"

                    if exit_reason is not None:
                        gross_ret = pos["side"] * (s_t - pos["entry_s"]) / (1.0 + abs(beta))
                        net_ret = gross_ret - cost_rt
                        port_contrib = (pos["size"] / max_slots) * net_ret
                        day_pnl -= pos["size"] / max_slots * float(tcfg["c_leg"])
                        executed_trades.append(
                            {
                                "window": w.idx, "entry": pos["entry"], "exit": str(t_date.date()),
                                "pair": f"{pm['pair']['a']}-{pm['pair']['b']}",
                                "regime": pos["regime"],
                                "size": pos["size"],
                                "side": "LONG" if pos["side"] == 1 else "SHORT",
                                "exit_reason": exit_reason,
                                "gross_bp": gross_ret * 1e4,
                                "net_bp": net_ret * 1e4,
                                "cost_bp": cost_rt * 1e4,
                                "port_net_return": port_contrib,
                                "port_gross_return": (pos["size"] / max_slots) * gross_ret,
                                "port_cost": (pos["size"] / max_slots) * cost_rt,
                            }
                        )
                        pm["open_pos"] = None
                        active_positions = [p for p in active_positions if p is not pos]
                else:
                    # Selective entry check
                    want_long = z_t < -float(tcfg["z_entry"])
                    want_short = z_t > float(tcfg["z_entry"])
                    if want_long or want_short:
                        lb_edge = ((lower if want_long else -upper) - hurdle) / scale
                        if np.isfinite(lb_edge):
                            candidates_lb_bp.append(lb_edge * 1e4)
                        if np.isfinite(lower) and np.isfinite(upper) and len(active_positions) < max_slots:
                            enter = (want_long and lower > hurdle) or (want_short and upper < -hurdle)
                            signals.append(dict(date=str(t_date.date()), window=w.idx, regime=reg,
                                                pair=pm["pair"]["a"]+"-"+pm["pair"]["b"],
                                                z=z_t, lower=lower, upper=upper, hurdle=hurdle,
                                                edge_bp=lb_edge*1e4, execute=bool(enter and t_rel<n_trade_days-1)))
                            if enter and t_rel < n_trade_days - 1:
                                w_unc = float(np.clip(pm["w_ref"] / (width + 1e-8), float(tcfg["w_min"]), 1.0))
                                w_final = w_unc * risk_map[reg]
                                day_pnl -= w_final / max_slots * float(tcfg["c_leg"])
                                new_pos = {
                                    "entry": str(t_date.date()), "last_s": s_t,
                                    "side": 1 if want_long else -1,
                                    "entry_s": s_t,
                                    "size": w_final,
                                    "regime": reg,
                                    "hold": 0,
                                }
                                pm["open_pos"] = new_pos
                                active_positions.append(new_pos)

            if t_date in daily_portfolio_returns.index:
                daily_portfolio_returns.loc[t_date] = day_pnl

        if win_cov_flags:
            window_coverages.append(float(np.mean(win_cov_flags)) * 100.0)

    # Compute summary metrics
    mae_bp = float(mean_absolute_error(oos_y_true, oos_y_pred) * 1e4) if oos_y_true else math.nan
    cal_r2 = float(r2_score(cal_y_true, cal_y_pred)) if cal_y_true else math.nan
    dir_acc = float(np.mean(np.sign(oos_y_true) == np.sign(oos_y_pred)) * 100.0) if oos_y_true else math.nan

    total_reg = sum(regime_counts.values()) or 1
    reg_pct = {k: 100.0 * v / total_reg for k, v in regime_counts.items()}

    picp_pct = float(np.mean(oos_covered) * 100.0) if oos_covered else math.nan
    mpiw_bp = float(np.mean(oos_widths) * 1e4) if oos_widths else math.nan
    reg_cov = {}
    for rk in ("Bear", "Bull", "Sideways"):
        flags = [c for c, r in zip(oos_covered, oos_regimes) if r == rk]
        reg_cov[rk] = float(np.mean(flags) * 100.0) if flags else math.nan
    max_shortfall_pp = max([max(0.0, (1.0 - alpha_target) * 100.0 - wc) for wc in window_coverages], default=0.0)

    n_cand = len(candidates_lb_bp)
    n_exec = len(executed_trades)
    n_abst = max(0, n_cand - n_exec)
    exec_rate = 100.0 * n_exec / n_cand if n_cand else 0.0
    abst_rate = 100.0 - exec_rate if n_cand else 0.0
    best_lb = max(candidates_lb_bp) if candidates_lb_bp else math.nan
    med_lb = float(np.median(candidates_lb_bp)) if candidates_lb_bp else math.nan

    if not np.isclose(daily_portfolio_returns.sum(), sum(t["port_net_return"] for t in executed_trades), atol=1e-12, rtol=0):
        raise ValueError("Daily returns and trade ledger disagree")
    out = Path(cfg_raw["out_dir"])
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(signals).to_csv(out / "signals.csv", index=False)
    pd.DataFrame(trace).to_csv(out / "equations.csv", index=False)
    pd.DataFrame(audit).to_csv(out / "windows.csv", index=False)
    daily_portfolio_returns.rename("return").to_csv(out / "daily.csv")
    r_arr = daily_portfolio_returns.to_numpy(dtype=float)
    cum_ret = float(np.prod(1.0 + r_arr) - 1.0)
    n_years = len(r_arr) / 252.0
    cagr = float((1.0 + cum_ret) ** (1.0 / n_years) - 1.0) if n_years > 0 else 0.0
    ann_vol = float(np.std(r_arr, ddof=1) * math.sqrt(252.0)) if len(r_arr) > 1 else 0.0
    sh = float(sharpe(r_arr))
    mdd = float(max_drawdown(np.r_[0., np.log1p(r_arr)]))
    ci_lo, ci_hi = block_bootstrap_sharpe_ci(
        r_arr, block=cfg_raw.get("bootstrap_block", 21), n_boot=1000, seed=seed
    )
    win_rate = float(np.mean([t["net_bp"] > 0 for t in executed_trades]) * 100.0) if executed_trades else 0.0
    tx_costs = float(sum(t["port_cost"] for t in executed_trades))
    gross_daily = daily_portfolio_returns.copy()
    for trade in executed_trades:
        for key in ("entry", "exit"):
            gross_daily.loc[trade[key]] += trade["port_cost"] / 2
    gross_ret = float((1 + gross_daily).prod() - 1)

    return {
        "n_windows": len(windows),
        "n_obs": len(prices),
        "data": dict(start=str(prices.index[0].date()), end=str(prices.index[-1].date()),
                     oos=audit[0]["start"], panel_sha=market.panel_sha, index_sha=market.index_sha),
        "screening": total_counts,
        "forecast": {"mae_bp": mae_bp, "cal_r2": cal_r2, "dir_acc_pct": dir_acc},
        "regime": reg_pct,
        "conformal": {
            "target_pct": (1.0 - alpha_target) * 100.0,
            "picp_pct": picp_pct,
            "mpiw_bp": mpiw_bp,
            "Bear_pct": reg_cov["Bear"],
            "Bull_pct": reg_cov["Bull"],
            "Sideways_pct": reg_cov["Sideways"],
            "max_shortfall_pp": max_shortfall_pp,
        },
        "selective": {
            "candidates": n_cand,
            "executed": n_exec,
            "abstained": n_abst,
            "exec_rate_pct": exec_rate,
            "abstain_rate_pct": abst_rate,
            "best_lb_bp": best_lb,
            "median_lb_bp": med_lb,
        },
        "trades": executed_trades,
        "portfolio": {
            "cum_return_pct": cum_ret * 100.0,
            "cagr_pct": cagr * 100.0,
            "ann_vol_pct": ann_vol * 100.0,
            "sharpe": sh,
            "max_dd_pct": mdd * 100.0,
            "n_trades": n_exec,
            "win_rate_pct": win_rate,
            "tx_costs_pct": tx_costs * 100.0,
            "gross_return_pct": gross_ret * 100.0,
            "sharpe_ci": [float(ci_lo), float(ci_hi)],
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run and verify N2 paper RAC-SPT implementation")
    parser.add_argument("--config", default="configs/n2_paper.yaml", help="Path to N2 YAML config")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg_raw = yaml.safe_load(f)

    res = run_n2(cfg_raw)
    print(json.dumps(res["portfolio"], indent=2))

    out_dir = Path(cfg_raw.get("out_dir", "results/N2/experiments/reproduction"))
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "n2_verification.json", "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    pd.DataFrame(res["trades"]).to_csv(out_dir / "n2_trades.csv", index=False)
    print(f"\nSaved outputs to {out_dir}/")


if __name__ == "__main__":
    main()
