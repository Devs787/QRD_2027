#!/usr/bin/env python3
"""
RAC-SPT v2: Regime-Aware Conformal Selective Pairs Trading  --  20 Indian stocks (NSE)
=====================================================================================
Step-by-step implementation of the flowchart with the v2 improvements, comparing the
PROPOSED method against the TRADITIONAL one under IDENTICAL trading rules and costs.

What v2 changes (all fixed in advance, none tuned on test results)
  1. Pair selection: v1 filters + (a) cointegration must hold in BOTH halves of the formation
     window, (b) the pair's own shadow z-score trades in the formation window must have earned at
     least `cost_mult` x round-trip cost on average (cost-aware pair quality).
  2. Uncertainty: conformalized QUANTILE regression (CQR, gradient-boosting quantiles) gives
     intervals whose width adapts to each signal, with ACI on top (v1 used one constant-width
     residual interval).
  3. Decision: a signal is traded only if the calibrated one-sided bound of the net edge clears
     the round-trip cost at a declared reliability level (alpha_v2, default 0.40 -> ~80% one-sided).
  4. Sizing: position shrinks with interval width; half size in Bear regimes.

Strategies (same entry/exit/stop/time-stop, costs, capital slots)
  T0 traditional z-score (all signals)   | R1 RAC-SPT v1 (previous proposal)
  N0 v2 pairs + all signals (ablation)   | N1 v2 pairs + CQR-ACI gate
  N2 RAC-SPT v2 = N1 + sizing + regime haircut (PROPOSED) | P random placebo (n = N2 trades)

No look-ahead: pairs, hedge ratios, models and calibration use the FORMATION window only; ACI is
updated only with realised outcomes (h days late); regime is causal from the NIFTY 50 close.
The program reports the comparison whichever way it comes out (paired bootstrap for N2 vs T0).

Usage
  python rac_spt_v2_india20.py --synthetic     # offline test
  python rac_spt_v2_india20.py                 # real data via yfinance
  Colab:  %run rac_spt_v2_india20.py
Install: pip install numpy pandas scipy scikit-learn statsmodels matplotlib yfinance
"""

import argparse
import math
import os
import sys
import warnings
from collections import deque
from itertools import combinations

import matplotlib
IN_NOTEBOOK = "ipykernel" in sys.modules
if not IN_NOTEBOOK:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from statsmodels.tsa.stattools import coint

warnings.filterwarnings("ignore")
SEED = 42
pd.set_option("display.width", 230)
pd.set_option("display.max_columns", 60)
pd.set_option("display.max_rows", 250)

STOCKS = {  # symbol: sector
    "HDFCBANK": "Banks", "ICICIBANK": "Banks", "SBIN": "Banks", "KOTAKBANK": "Banks",
    "AXISBANK": "Banks", "TCS": "IT", "INFY": "IT", "HCLTECH": "IT",
    "RELIANCE": "Energy", "ONGC": "Energy", "NTPC": "Utility",
    "HINDUNILVR": "Staples", "ITC": "Staples", "NESTLEIND": "Staples",
    "SUNPHARMA": "Pharma", "CIPLA": "Pharma", "MARUTI": "Autos", "M&M": "Autos",
    "TATASTEEL": "Materials", "LT": "Industrials",
}
INDEX_TICKER = "^NSEI"
FEATURES = ["z", "dz1", "dz5", "absz", "vol20", "mom5", "corr60",
            "ix_ret5", "ix_ret20", "ix_vol20", "regime_score"]
REGIME_SCORE = {"Bear": -1.0, "Sideways": 0.0, "Bull": 1.0}
NAMES = {"T0": "T0 Traditional z-score (existing)", "R1": "R1 RAC-SPT v1 (previous)",
         "N0": "N0 v2 pairs + all signals (ablation)", "N1": "N1 v2 pairs + CQR-ACI gate",
         "N2": "N2 RAC-SPT v2 (PROPOSED)", "P": "P random placebo (n = N2 trades)"}


# ==========================================================================
# helpers
# ==========================================================================
def banner(title):
    print("\n" + "=" * 110)
    print(title)
    print("=" * 110)


def show(fig, name, args):
    path = os.path.join(args.out, name)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    if IN_NOTEBOOK:
        plt.show()
    plt.close(fig)
    print(f"   [figure saved: {path}]")


def sharpe0(r):
    sd = np.std(r)
    return float(np.mean(r) / sd * math.sqrt(252)) if sd > 0 else 0.0


# ==========================================================================
# STEP 1: data
# ==========================================================================
def make_synthetic(n_days=3100, seed=SEED):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2026-01-01", periods=n_days)
    regime = np.zeros(n_days, int)
    for t in range(1, n_days):
        regime[t] = regime[t - 1] if rng.random() > 0.004 else rng.integers(0, 3)
    mkt = np.array([0.0006, 0.0, -0.0012])[regime] + np.array([0.007, 0.006, 0.016])[regime] * rng.standard_normal(n_days)
    sectors = sorted(set(STOCKS.values()))
    sec = {s: np.cumsum(0.006 * rng.standard_normal(n_days)) for s in sectors}
    data = {}
    for sym, sector in STOCKS.items():
        ou = np.zeros(n_days)
        for t in range(1, n_days):
            ou[t] = 0.94 * ou[t - 1] + 0.006 * rng.standard_normal()
        drift = np.cumsum(0.0008 * rng.standard_normal(n_days))
        data[sym] = np.exp(5 + np.cumsum(mkt) + sec[sector] + ou + drift)
    px = pd.DataFrame(data, index=idx)
    index = pd.Series(10000 * np.exp(np.cumsum(mkt)), index=idx, name="NIFTY50")
    return px, index


def load_data(args):
    if args.synthetic:
        return make_synthetic()
    os.makedirs(args.cache, exist_ok=True)
    cache = os.path.join(args.cache, f"india20_{args.start}_{args.end}.pkl")
    if os.path.exists(cache):
        return pd.read_pickle(cache)
    import yfinance as yf
    tickers = [f"{s}.NS" for s in STOCKS] + [INDEX_TICKER]
    raw = yf.download(tickers, start=args.start, end=args.end, auto_adjust=True, progress=False)
    close = raw["Close"] if isinstance(raw.columns, pd.MultiIndex) else raw
    close.columns = [c.replace(".NS", "") for c in close.columns]
    idx = close[INDEX_TICKER].copy()
    px = close[[s for s in STOCKS if s in close.columns]]
    keep = [c for c in px.columns if px[c].notna().mean() >= 0.98]
    px = px[keep].ffill(limit=3).dropna()
    idx = idx.reindex(px.index).ffill()
    pd.to_pickle((px, idx), cache)
    return px, idx


def step1_report(px, idx, args):
    banner("STEP 1: Historical market data (Indian equity prices)")
    tbl = pd.DataFrame({
        "Sector": [STOCKS[c] for c in px.columns],
        "First date": [px[c].first_valid_index().date() for c in px.columns],
        "Observations": px.notna().sum().values,
        "Last price": px.iloc[-1].round(2).values,
    }, index=px.columns)
    print(f"Stocks kept: {px.shape[1]} of {len(STOCKS)} | days: {len(px)} | "
          f"{px.index[0].date()} -> {px.index[-1].date()} | benchmark: NIFTY 50")
    print(tbl.to_string())
    print("\nFirst rows of adjusted close prices:")
    print(px.iloc[:5, :6].round(2).to_string())
    fig, ax = plt.subplots(figsize=(10, 5))
    (px / px.iloc[0] * 100).plot(ax=ax, lw=0.7, legend=False)
    (idx / idx.iloc[0] * 100).plot(ax=ax, lw=2, color="k", label="NIFTY 50")
    ax.set_title("Step 1: price history rebased to 100"); ax.set_yscale("log"); ax.grid(alpha=0.3)
    show(fig, "step1_prices.png", args)


# ==========================================================================
# STEP 5A: regime (causal, from NIFTY 50 close)
# ==========================================================================
def compute_regime(idx):
    ma200 = idx.rolling(200).mean()
    r63 = idx / idx.shift(63) - 1
    dd = idx / idx.rolling(252, min_periods=60).max() - 1
    reg = pd.Series("Sideways", index=idx.index)
    reg[(idx > ma200) & (r63 > 0.03)] = "Bull"
    reg[(idx < ma200) & ((r63 < -0.04) | (dd < -0.10))] = "Bear"
    reg[ma200.isna()] = "Sideways"
    return reg


# ==========================================================================
# z-score rule used both for pair-quality screening (v2) and for trading
# ==========================================================================
def rule_trades(s, z, beta, i0, i1, args):
    """Ungated trades of the z-score rule inside [i0, i1): (entry, exit, direction, gross)."""
    out, i = [], i0
    while i < i1 - 1:
        zi = z[i]
        if np.isnan(zi) or abs(zi) < args.entry or abs(zi) >= args.stop:
            i += 1
            continue
        d = -1 if zi > 0 else 1
        j = i + 1
        while True:
            zj = z[j]
            if abs(zj) < args.exit_z or abs(zj) >= args.stop or j - i >= args.h or j >= i1 - 1:
                break
            j += 1
        out.append((i, j, d, d * (s[j] - s[i]) / (1 + beta)))
        i = j + 1
    return out


# ==========================================================================
# STEP 2: candidate pair identification (v1 filters + v2 cost-aware filters)
# ==========================================================================
def select_pairs(lp, args):
    ret = lp.diff().dropna()
    corr = ret.corr()
    cols = list(lp.columns)
    n = len(lp)
    half = n // 2
    blocks = np.array_split(np.arange(n), 4)
    cost_rt = (2 * args.cost_bps + args.margin_bps) * 1e-4
    f = dict(tested=0, corr_ok=0, coint_ok=0, beta_pos=0, beta_stable=0, hl_ok=0, v1_selected=0,
             v2_both_halves=0, v2_profitable=0, v2_selected=0)
    cands = []
    for a, b in combinations(cols, 2):
        f["tested"] += 1
        if corr.loc[a, b] < args.min_corr:
            continue
        f["corr_ok"] += 1
        try:
            p = coint(lp[a].values, lp[b].values, maxlag=5, autolag="aic")[1]
        except Exception:
            continue
        if p > args.coint_p:
            continue
        f["coint_ok"] += 1
        beta = sm.OLS(lp[a].values, sm.add_constant(lp[b].values)).fit().params[1]
        if beta <= 0:
            continue
        f["beta_pos"] += 1
        bs = [np.polyfit(lp[b].values[k], lp[a].values[k], 1)[0] for k in blocks]
        cv = np.std(bs) / abs(np.mean(bs))
        if cv > args.beta_cv:
            continue
        f["beta_stable"] += 1
        s = lp[a].values - beta * lp[b].values
        phi = 1 + sm.OLS(np.diff(s), sm.add_constant(s[:-1])).fit().params[1]
        hl = -math.log(2) / math.log(phi) if 0 < phi < 1 else np.inf
        if not (args.hl_min <= hl <= args.hl_max):
            continue
        f["hl_ok"] += 1
        cands.append(dict(A=a, B=b, beta=beta, corr=corr.loc[a, b], p=p, half_life=hl, beta_cv=cv))

    # ---- v2 extras (computed on formation data only) ----
    for c in cands:
        a, b = c["A"], c["B"]
        try:
            c["p_h1"] = coint(lp[a].values[:half], lp[b].values[:half], maxlag=5, autolag="aic")[1]
            c["p_h2"] = coint(lp[a].values[half:], lp[b].values[half:], maxlag=5, autolag="aic")[1]
        except Exception:
            c["p_h1"] = c["p_h2"] = 1.0
        c["ok_halves"] = c["p_h1"] <= args.half_p and c["p_h2"] <= args.half_p
        s = lp[a].values - c["beta"] * lp[b].values
        ss = pd.Series(s)
        z = ((ss - ss.rolling(args.zwin, min_periods=30).mean()) / ss.rolling(args.zwin, min_periods=30).std()).values
        g = np.array([t[3] for t in rule_trades(s, z, c["beta"], 0, n, args)])
        c["shadow_n"] = len(g)
        c["shadow_gross_bp"] = 1e4 * g.mean() if len(g) else np.nan
        c["ok_profit"] = len(g) >= 3 and g.mean() >= args.cost_mult * cost_rt

    def greedy(lst):
        lst = sorted(lst, key=lambda c: c["p"])
        used, sel = set(), []
        for c in lst:
            if c["A"] in used or c["B"] in used:
                continue
            sel.append(c)
            used |= {c["A"], c["B"]}
            if len(sel) >= args.max_pairs:
                break
        return sel

    v2_pool = [c for c in cands if c["ok_halves"] and c["ok_profit"]]
    f["v2_both_halves"] = sum(c["ok_halves"] for c in cands)
    f["v2_profitable"] = len(v2_pool)
    sel1, sel2 = greedy(cands), greedy(v2_pool)
    f["v1_selected"], f["v2_selected"] = len(sel1), len(sel2)
    return sel1, sel2, f


# ==========================================================================
# STEP 3: spread construction and features
# ==========================================================================
def make_frame(lA, lB, beta, ixf, args):
    s = lA - beta * lB
    ds = s.diff()
    mu = s.rolling(args.zwin, min_periods=30).mean()
    sd = s.rolling(args.zwin, min_periods=30).std()
    z = (s - mu) / sd
    ra, rb = lA.diff(), lB.diff()
    df = pd.DataFrame({"s": s, "z": z}, index=s.index)
    df["dz1"] = z.diff()
    df["dz5"] = z.diff(5)
    df["absz"] = z.abs()
    df["vol20"] = ds.rolling(20).std() / (1 + beta)
    df["mom5"] = (s - s.shift(5)) / (1 + beta)
    df["corr60"] = ra.rolling(60).corr(rb)
    for c in ixf.columns:
        df[c] = ixf[c]
    df["y"] = (s.shift(-args.h) - s) / (1 + beta)      # h-day-ahead spread change, return on gross exposure
    df["pos"] = np.arange(len(df))
    return df


def conformal_q(scores, alpha):
    n = len(scores)
    k = min(math.ceil((n + 1) * (1 - alpha)), n)
    return np.sort(scores)[k - 1]


# ==========================================================================
# STEPS 2-5 for one walk-forward window
# ==========================================================================
def run_window(w, logp, ixf, regime, args):
    f0, f1, t0, t1 = w["f0"], w["f1"], w["t0"], w["t1"]
    sel1, sel2, funnel = select_pairs(logp.iloc[f0:f1], args)
    names2 = {(c["A"], c["B"]) for c in sel2}
    names1 = {(c["A"], c["B"]) for c in sel1}
    union = {}
    for c in sel1 + sel2:
        union[(c["A"], c["B"])] = c
    w.update(funnel=funnel, ok=False, reason="")
    plist = []
    for k, c in union.items():
        d = dict(c); d["in_v1"] = k in names1; d["in_v2"] = k in names2
        plist.append(d)
    w["pairs"] = pd.DataFrame(plist)
    if not union:
        w["reason"] = "no valid pair"
        return w
    frames = {k: make_frame(logp[k[0]], logp[k[1]], c["beta"], ixf, args) for k, c in union.items()}

    # ---- STEP 4: train forecasting models on the formation window ----
    D = pd.concat([fr.iloc[f0:f1 - args.h][FEATURES + ["y", "pos"]].dropna() for fr in frames.values()])
    cut = f0 + int(0.75 * (f1 - args.h - f0))
    tr, ca = D[D["pos"] <= cut - args.h], D[D["pos"] > cut]       # h-day embargo
    if len(tr) < 200 or len(ca) < 60:
        w["reason"] = "too little data"
        return w
    Xtr, ytr, Xca, yca = tr[FEATURES].values, tr["y"].values, ca[FEATURES].values, ca["y"].values
    rf = RandomForestRegressor(n_estimators=args.trees, max_depth=6, min_samples_leaf=20,
                               max_features=0.6, random_state=SEED, n_jobs=-1).fit(Xtr, ytr)
    pred_ca = rf.predict(Xca)
    res = np.abs(yca - pred_ca)
    gbk = dict(loss="quantile", n_estimators=args.gb_trees, max_depth=3, learning_rate=0.05, subsample=0.8,
               min_samples_leaf=20, random_state=SEED)
    gb_lo = GradientBoostingRegressor(alpha=args.alpha_v2 / 2, **gbk).fit(Xtr, ytr)
    gb_hi = GradientBoostingRegressor(alpha=1 - args.alpha_v2 / 2, **gbk).fit(Xtr, ytr)
    lo_c, hi_c = gb_lo.predict(Xca), gb_hi.predict(Xca)
    lo_c, hi_c = np.minimum(lo_c, hi_c), np.maximum(lo_c, hi_c)
    E = np.maximum(lo_c - yca, yca - hi_c)                         # CQR conformity scores
    qc0 = conformal_q(E, args.alpha_v2)
    wref = float(np.median(hi_c - lo_c + 2 * qc0))
    q_fix = conformal_q(res, args.alpha)
    ss_res, ss_tot = ((yca - pred_ca) ** 2).sum(), ((yca - yca.mean()) ** 2).sum()
    w["model"] = dict(n_train=len(tr), n_cal=len(ca), MAE_bp=1e4 * res.mean(), R2_cal=1 - ss_res / ss_tot,
                      DirAcc=float(np.mean(np.sign(pred_ca) == np.sign(yca))),
                      CQR_cov_cal=float(np.mean((yca >= lo_c - qc0) & (yca <= hi_c + qc0))),
                      CQR_width_bp=1e4 * wref, ystd_bp=1e4 * yca.std())
    w["importance"] = pd.Series(rf.feature_importances_, index=FEATURES)
    w["cal_scatter"] = (yca, pred_ca)
    w["q_fix"], w["wref"] = q_fix, wref

    # ---- STEP 5: adaptive conformal prediction over the trading window ----
    reg_arr = regime.values[t0:t1]
    a1_tgt = np.array([args.alpha_bear if r == "Bear" else args.alpha for r in reg_arr])
    # Match the paper's stated global 60% target for both static and adaptive CQR.
    # Regime effects are evaluated separately; Bear-risk exposure is handled in sizing.
    a2_tgt = np.full(len(reg_arr), args.alpha_v2, dtype=float)
    pdata, recs = [], []
    for key, c in union.items():
        fr = frames[key]
        X = fr[FEATURES].iloc[t0:t1].fillna(0.0).values
        yhat = rf.predict(X)
        lo, hi = gb_lo.predict(X), gb_hi.predict(X)
        lo, hi = np.minimum(lo, hi), np.maximum(lo, hi)
        y = fr["y"].values[t0:t1]
        n_t = t1 - t0
        pool1, pool2 = deque(res.tolist(), maxlen=1500), deque(E.tolist(), maxlen=1500)
        al1, al2 = a1_tgt[0], a2_tgt[0]
        q1, q2 = np.zeros(n_t), np.zeros(n_t)
        al2_path = np.zeros(n_t)
        for u in range(n_t):
            if u >= args.h:
                k = u - args.h                                   # outcome of day k is realised by day u
                err1 = float(abs(y[k] - yhat[k]) > q1[k])
                al1 += args.gamma * (a1_tgt[k] - err1)
                pool1.append(abs(y[k] - yhat[k]))
                err2 = float((y[k] < lo[k] - q2[k]) or (y[k] > hi[k] + q2[k]))
                al2 += args.gamma * (a2_tgt[k] - err2)
                pool2.append(max(lo[k] - y[k], y[k] - hi[k]))
            q1[u] = np.quantile(np.fromiter(pool1, float), 1 - float(np.clip(al1, 0.005, 0.5)))
            q2[u] = np.quantile(np.fromiter(pool2, float), 1 - float(np.clip(al2, 0.02, 0.9)))
            al2_path[u] = al2
        nm = f"{key[0]}/{key[1]}"
        pdata.append(dict(name=nm, beta=c["beta"], in_v1=key in names1, in_v2=key in names2,
                          s=fr["s"].values, z=fr["z"].values, yhat=yhat, q_aci=q1, q_fix=q_fix,
                          lo=lo, hi=hi, qc=q2, q_static=qc0, wref=wref, regime=reg_arr, alpha_t=al2_path, y=y,
                          dates=fr.index[t0:t1], frame=fr.iloc[t0:t1]))
        ok = ~np.isnan(y)
        recs.append(pd.DataFrame({
            "date": fr.index[t0:t1][ok], "pair": nm, "window": w["id"], "in_v2": key in names2,
            "regime": reg_arr[ok], "y": y[ok], "yhat": yhat[ok],
            "q_aci": q1[ok], "cov_aci": np.abs(y[ok] - yhat[ok]) <= q1[ok],
            # Static CQR: one fixed calibration correction qc0 for the full test window.
            "cqr_static_width": np.maximum(0.0, hi - lo + 2 * qc0)[ok],
            "cov_cqr_static": (y[ok] >= (lo - qc0)[ok]) & (y[ok] <= (hi + qc0)[ok]),
            # Adaptive CQR: q2 is updated only after the h-day outcome matures.
            "cqr_adaptive_width": np.maximum(0.0, hi - lo + 2 * q2)[ok],
            "cov_cqr_adaptive": (y[ok] >= (lo - q2)[ok]) & (y[ok] <= (hi + q2)[ok])}))
    w["pairs_data"], w["conf"], w["ok"] = pdata, pd.concat(recs), True
    return w


# ==========================================================================
# STEPS 6-7: gates and trade simulation
# ==========================================================================
def make_gate(name, args):
    cost_rt = (2 * args.cost_bps + args.margin_bps) * 1e-4

    def gate(d, info):
        if name in ("T0", "N0"):
            return True, 1.0, np.nan
        if name == "R1":
            lb = d * info["yhat"] - info["q_aci"]
            return lb > cost_rt, 1.0, lb
        lb = (info["lo"] - info["qc"]) if d > 0 else -(info["hi"] + info["qc"])
        valid_interval = (info["lo"] - info["qc"]) <= (info["hi"] + info["qc"])
        ok, size = valid_interval and (lb > cost_rt), 1.0
        if name == "N2":
            width = (info["hi"] - info["lo"]) + 2 * info["qc"]
            size = float(np.clip(info["wref"] / max(width, 1e-9), args.min_size, 1.0))
            if info["regime"] == "Bear":
                size *= 0.5
        return ok, size, lb
    return gate


def simulate(name, W, N, args):
    gate = make_gate(name, args)
    c = args.cost_bps * 1e-4
    port = np.zeros(N)
    trades, cands = [], []
    use_v2 = name in ("N0", "N1", "N2")
    for w in W:
        if not w["ok"]:
            continue
        t0, t1 = w["t0"], w["t1"]
        for pr in w["pairs_data"]:
            if not (pr["in_v2"] if use_v2 else pr["in_v1"]):
                continue
            s, z, beta = pr["s"], pr["z"], pr["beta"]
            i = t0
            while i < t1:
                zi = z[i]
                if np.isnan(zi) or abs(zi) < args.entry or abs(zi) >= args.stop:
                    i += 1
                    continue
                if i + 1 >= N:
                    break
                d = -1 if zi > 0 else 1
                u = i - t0
                info = dict(yhat=pr["yhat"][u], q_aci=pr["q_aci"][u], lo=pr["lo"][u], hi=pr["hi"][u],
                            qc=pr["qc"][u], wref=pr["wref"], regime=pr["regime"][u])
                ok, size, lb = gate(d, info)
                cands.append(dict(window=w["id"], pair=pr["name"], date=pr["dates"][u], direction=d, z=zi,
                                  yhat_bp=1e4 * info["yhat"],
                                  lower_bound_bp=1e4 * lb if not np.isnan(lb) else np.nan,
                                  regime=info["regime"], accepted=ok, size=size if ok else 0.0))
                if not ok:
                    i += 1
                    continue
                e = min(i + args.delay, N - 1)
                j, reason = i + 1, "time-stop"
                while True:
                    zj = z[j]
                    if abs(zj) < args.exit_z:
                        reason = "take-profit"; break
                    if abs(zj) >= args.stop:
                        reason = "stop-loss"; break
                    if j - i >= args.h:
                        reason = "time-stop"; break
                    if j >= t1 - 1:
                        reason = "window-end"; break
                    j += 1
                x = min(j + args.delay, N - 1)
                ks = np.arange(e, x + 1)
                vals = np.zeros(len(ks))
                if len(ks) > 1:
                    vals[1:] = d * np.diff(s[e:x + 1]) / (1 + beta) * size
                gross = vals.sum()
                vals[0] -= c * size
                vals[-1] -= c * size
                port[ks] += vals / args.max_pairs
                trades.append(dict(window=w["id"], pair=pr["name"], entry_idx=e, exit_idx=x, direction=d,
                                   size=size, z_entry=zi, regime=info["regime"], reason=reason,
                                   gross=gross, cost=2 * c * size, net=gross - 2 * c * size, ks=ks, vals=vals))
                i = x + 1
    return port, trades, pd.DataFrame(cands)


def placebo(pool_trades, n, N, args):
    rng = np.random.default_rng(SEED)
    port, chosen = np.zeros(N), []
    if n > 0 and len(pool_trades) > 0:
        for k in rng.choice(len(pool_trades), size=min(n, len(pool_trades)), replace=False):
            t = pool_trades[k]
            port[t["ks"]] += t["vals"] / args.max_pairs
            chosen.append(t)
    return port, chosen


# ==========================================================================
# metrics
# ==========================================================================
def perf(port, trades, a, b, slots):
    r = port[a:b]
    eq = np.cumprod(1 + r)
    yrs, sd = len(r) / 252, r.std()
    nets = np.array([t["net"] for t in trades])
    wins, losses = nets[nets > 0].sum(), -nets[nets < 0].sum()
    return {
        "CumRet%": 100 * (eq[-1] - 1), "CAGR%": 100 * (eq[-1] ** (1 / yrs) - 1),
        "Vol%": 100 * sd * math.sqrt(252), "Sharpe": r.mean() / sd * math.sqrt(252) if sd > 0 else np.nan,
        "MaxDD%": abs(100 * (eq / np.maximum.accumulate(eq) - 1).min()),
        "Trades": len(trades), "WinRate%": 100 * (nets > 0).mean() if len(nets) else np.nan,
        "ProfitFactor": wins / losses if losses > 0 else np.nan,
        "Costs%": 100 * sum(t["cost"] for t in trades) / slots,
        "BeforeCosts%": 100 * sum(t["gross"] for t in trades) / slots,
    }


def _bidx(n, rng, block):
    nb = int(np.ceil(n / block))
    return ((rng.integers(0, n, nb)[:, None] + np.arange(block)) % n).ravel()[:n]


def boot_ci(r, reps, block=10):
    if np.std(r) == 0:
        return np.nan, np.nan
    rng = np.random.default_rng(SEED)
    v = [sharpe0(r[_bidx(len(r), rng, block)]) for _ in range(reps)]
    return np.percentile(v, 2.5), np.percentile(v, 97.5)


def paired_boot(r1, r0, reps, block=10):
    rng = np.random.default_rng(SEED)
    obs = sharpe0(r1) - sharpe0(r0)
    d = []
    for _ in range(reps):
        ix = _bidx(len(r1), rng, block)
        d.append(sharpe0(r1[ix]) - sharpe0(r0[ix]))
    d = np.array(d)
    return obs, np.percentile(d, 2.5), np.percentile(d, 97.5), 2 * min((d <= 0).mean(), (d >= 0).mean())


# ==========================================================================
# reports
# ==========================================================================
def pick_demo(W, args):
    ok = [w for w in W if w["ok"]]
    if not ok:
        return None
    return ok[args.demo_window] if -len(ok) <= args.demo_window < len(ok) else ok[-1]


def step2_report(W, args):
    banner("STEP 2: Candidate pair identification (v1 filters + v2 cost-aware filters)")
    cost_rt = 2 * args.cost_bps + args.margin_bps
    print(f"v1 filters per {args.form}-day formation window: corr >= {args.min_corr}; Engle-Granger p <= {args.coint_p}; "
          f"beta > 0; beta CV <= {args.beta_cv}; half-life {args.hl_min}-{args.hl_max} d; best {args.max_pairs} by p, no stock reused.")
    print(f"v2 adds: cointegration p <= {args.half_p} in BOTH halves of the window; shadow z-score trades in the "
          f"window must average >= {args.cost_mult} x round-trip cost ({args.cost_mult * cost_rt:.0f} bp) with >= 3 trades.\n")
    rows = []
    for w in W:
        r = {"Win": w["id"], "Trading starts": w["d_t0"]}
        r.update(w["funnel"])
        rows.append(r)
    fun = pd.DataFrame(rows)
    print(fun.to_string(index=False))
    cols = ["tested", "corr_ok", "coint_ok", "beta_pos", "beta_stable", "hl_ok", "v1_selected",
            "v2_both_halves", "v2_profitable", "v2_selected"]
    tot = fun[cols].sum()
    print("\nTotals over all windows:\n" + tot.to_string())
    print(f"\nCointegrated at p<={args.coint_p}: {tot['coint_ok']} vs about {0.05 * tot['corr_ok']:.0f} expected by chance.")
    allp = [w["pairs"].assign(Win=w["id"], Starts=w["d_t0"]) for w in W if len(w["pairs"])]
    if allp:
        P = pd.concat(allp)
        P["Pair"] = P["A"] + "/" + P["B"]
        show_cols = ["Win", "Starts", "Pair", "beta", "corr", "p", "p_h1", "p_h2", "half_life", "shadow_n",
                     "shadow_gross_bp", "in_v1", "in_v2"]
        print("\nSelected pairs, window by window (in_v1 = traditional set, in_v2 = proposed set):")
        print(P[show_cols].round(3).to_string(index=False))
        P.to_csv(os.path.join(args.out, "step2_selected_pairs.csv"), index=False)
        fig, ax = plt.subplots(1, 2, figsize=(13, 4))
        tot.plot(kind="bar", ax=ax[0], color="#2a6f97"); ax[0].set_title("Step 2: filter funnel (all windows)")
        P[P["in_v2"]]["Pair"].value_counts().head(10).sort_values().plot(kind="barh", ax=ax[1], color="#e07a1f")
        ax[1].set_title("Most frequently selected pairs (v2)")
        fig.tight_layout(); show(fig, "step2_pairs.png", args)
    fun.to_csv(os.path.join(args.out, "step2_funnel.csv"), index=False)


def step3_report(W, args):
    banner("STEP 3: Spread construction and feature extraction")
    d = pick_demo(W, args)
    if d is None:
        print("No window with selected pairs."); return
    pr = next((p for p in d["pairs_data"] if p["in_v2"]), d["pairs_data"][0])
    print(f"Demo window {d['id']} (trading from {d['d_t0']}), pair {pr['name']}, hedge ratio beta = {pr['beta']:.3f}")
    print("Spread  s_t = log(A_t) - beta * log(B_t);  z_t = (s_t - mean_60d) / std_60d  (past data only)")
    print(f"Target  y_t = (s_(t+h) - s_t) / (1 + beta)  [return on gross exposure, h = {args.h} days]\n")
    fr = pr["frame"]
    print("Feature sample (first 5 trading days):")
    print(fr[["s"] + FEATURES].head().round(4).to_string())
    print("\nFeature summary (trading window):")
    print(fr[FEATURES].describe().T[["mean", "std", "min", "max"]].round(4).to_string())
    fig, ax = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    ax[0].plot(fr.index, fr["s"], lw=1); ax[0].set_title(f"Step 3: spread of {pr['name']} (demo window)")
    ax[1].plot(fr.index, fr["z"], lw=1)
    for lv, cl in [(args.entry, "r"), (-args.entry, "r"), (args.exit_z, "g"), (-args.exit_z, "g"), (0, "k")]:
        ax[1].axhline(lv, color=cl, lw=0.7, ls="--")
    ax[1].set_ylabel("z-score"); fig.tight_layout(); show(fig, "step3_spread_zscore.png", args)


def step4_report(W, args):
    banner("STEP 4: Machine-learning forecasting (RF mean forecast + gradient-boosting quantiles for CQR)")
    rows = [dict(Window=w["id"], **w["model"]) for w in W if w["ok"]]
    if not rows:
        print("No model trained."); return
    M = pd.DataFrame(rows)
    print("Chronological split inside each formation window: first 75% train (h-day embargo), last 25% calibration.")
    print(M.round(3).to_string(index=False))
    print(f"\nAverages: MAE = {M['MAE_bp'].mean():.1f} bp | calibration R2 = {M['R2_cal'].mean():.3f} | direction accuracy = "
          f"{100 * M['DirAcc'].mean():.1f}% | CQR calibration coverage = {100 * M['CQR_cov_cal'].mean():.1f}% "
          f"(target {100 * (1 - args.alpha_v2):.0f}%)")
    M.to_csv(os.path.join(args.out, "step4_model_metrics.csv"), index=False)
    d = pick_demo(W, args)
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    y, p = d["cal_scatter"]
    ax[0].scatter(1e4 * p, 1e4 * y, s=6, alpha=0.4); ax[0].axhline(0, c="k", lw=0.5); ax[0].axvline(0, c="k", lw=0.5)
    ax[0].set_xlabel("predicted (bp)"); ax[0].set_ylabel("actual (bp)"); ax[0].set_title("Step 4: calibration-set forecast")
    d["importance"].sort_values().plot(kind="barh", ax=ax[1], color="#2a6f97"); ax[1].set_title("Feature importance")
    fig.tight_layout(); show(fig, "step4_forecast.png", args)


def step5_report(W, regime, args):
    banner("STEP 5A: Market regime identification (NIFTY 50, causal rules)")
    print("Bull: close > 200d MA and 63d return > +3% | Bear: close < 200d MA and (63d return < -4% or drawdown > 10%) | else Sideways")
    print("\nShare of days by regime (%):\n" + regime.value_counts(normalize=True).mul(100).round(1).to_string())
    print("\nRegime share by year (%):\n" + pd.crosstab(regime.index.year, regime, normalize="index").mul(100).round(0).to_string())

    banner("STEP 5B: Static CQR vs Adaptive CQR-ACI (plus v1 residual-ACI)")
    print(f"v1: symmetric residual interval, target {100 * (1 - args.alpha):.0f}% (alpha_bear {args.alpha_bear}). "
          f"v2: CQR interval, global target {100 * (1 - args.alpha_v2):.0f}%. ACI gamma = {args.gamma}; "
          f"outcomes enter ACI only after {args.h} days.\n")
    C = pd.concat([w["conf"] for w in W if w["ok"]])
    if len(C) == 0:
        print("No conformal records."); return C
    tab = C.groupby("window").agg(
        PICP_static_CQR_pct=("cov_cqr_static", lambda v: 100 * v.mean()),
        MPIW_static_CQR_bp=("cqr_static_width", lambda v: 1e4 * v.mean()),
        PICP_adaptive_CQR_pct=("cov_cqr_adaptive", lambda v: 100 * v.mean()),
        MPIW_adaptive_CQR_bp=("cqr_adaptive_width", lambda v: 1e4 * v.mean()),
        Days=("y", "size")).round(3)
    print("Per-window coverage (PICP) and mean interval width (MPIW), all pair-days:")
    print(tab.to_string())
    byreg = C.groupby("regime").agg(
        PICP_static_CQR_pct=("cov_cqr_static", lambda v: 100 * v.mean()),
        MPIW_static_CQR_bp=("cqr_static_width", lambda v: 1e4 * v.mean()),
        PICP_adaptive_CQR_pct=("cov_cqr_adaptive", lambda v: 100 * v.mean()),
        MPIW_adaptive_CQR_bp=("cqr_adaptive_width", lambda v: 1e4 * v.mean()),
        Days=("y", "size")).round(3)
    print("\nStatic vs adaptive CQR by regime:\n" + byreg.to_string())
    print("\nOVERALL static CQR: "
          f"PICP = {100 * C['cov_cqr_static'].mean():.1f}% | "
          f"MPIW = {1e4 * C['cqr_static_width'].mean():.0f} bp")
    print("OVERALL adaptive CQR-ACI: "
          f"PICP = {100 * C['cov_cqr_adaptive'].mean():.1f}% | "
          f"MPIW = {1e4 * C['cqr_adaptive_width'].mean():.0f} bp")
    print(f"Target coverage = {100 * (1 - args.alpha_v2):.1f}%")
    # Paired comparison on identical pair-day observations.
    C["static_abs_error"] = (C["cov_cqr_static"].astype(float) - (1 - args.alpha_v2)).abs()
    C["adaptive_abs_error"] = (C["cov_cqr_adaptive"].astype(float) - (1 - args.alpha_v2)).abs()
    comparison = pd.DataFrame({
        "Method": ["Static CQR", "Adaptive CQR-ACI"],
        "PICP_pct": [100*C["cov_cqr_static"].mean(), 100*C["cov_cqr_adaptive"].mean()],
        "MPIW_bp": [1e4*C["cqr_static_width"].mean(), 1e4*C["cqr_adaptive_width"].mean()],
        "Abs_coverage_error_pp": [abs(100*C["cov_cqr_static"].mean()-100*(1-args.alpha_v2)),
                                  abs(100*C["cov_cqr_adaptive"].mean()-100*(1-args.alpha_v2))],
        "N_pair_days": [len(C), len(C)]})
    comparison.to_csv(os.path.join(args.out, "static_vs_adaptive_cqr_summary.csv"), index=False)
    byreg.to_csv(os.path.join(args.out, "static_vs_adaptive_cqr_by_regime.csv"))
    C.to_csv(os.path.join(args.out, "step5_conformal_records.csv"), index=False)
    d = pick_demo(W, args)
    pr = next((p for p in d["pairs_data"] if p["in_v2"]), d["pairs_data"][0])
    fig, ax = plt.subplots(2, 1, figsize=(11, 7), sharex=True)
    ax[0].plot(pr["dates"], 1e4 * pr["y"], lw=0.8, label="actual h-day change")
    ax[0].plot(pr["dates"], 1e4 * pr["yhat"], lw=0.8, label="RF forecast")
    ax[0].fill_between(pr["dates"], 1e4 * (pr["lo"] - pr["qc"]), 1e4 * (pr["hi"] + pr["qc"]), alpha=0.25, label="Adaptive CQR-ACI")
    ax[0].plot(pr["dates"], 1e4 * (pr["lo"] - pr["q_static"]), lw=0.6, ls="--", label="Static CQR lower")
    ax[0].plot(pr["dates"], 1e4 * (pr["hi"] + pr["q_static"]), lw=0.6, ls="--", label="Static CQR upper")
    ax[0].set_ylabel("bp"); ax[0].legend(fontsize=8); ax[0].set_title(f"Step 5: v2 conformal intervals, {pr['name']} (demo window)")
    ax[1].plot(pr["dates"], pr["alpha_t"], lw=1); ax[1].set_ylabel("adaptive alpha_t (v2)")
    fig.tight_layout(); show(fig, "step5_conformal.png", args)
    fig, ax = plt.subplots(figsize=(11, 3.5))
    ax.plot(regime.index, regime.map(REGIME_SCORE), drawstyle="steps-post", lw=0.8)
    ax.set_yticks([-1, 0, 1]); ax.set_yticklabels(["Bear", "Sideways", "Bull"]); ax.set_title("Step 5A: market regime")
    fig.tight_layout(); show(fig, "step5a_regime.png", args)
    return C


def step6_report(c_r1, c_n1, args):
    banner("STEP 6: 'Reliable signal?' -- gate on the calibrated lower bound of the net edge")
    cost_rt = 2 * args.cost_bps + args.margin_bps
    print(f"Entry candidates: |z| >= {args.entry}. Reliable only if the conservative bound of the h-day edge exceeds the "
          f"round-trip cost + margin = {cost_rt:.1f} bp.")
    print("  R1 (v1): direction x RF forecast - residual-ACI half-width     |   N1/N2 (v2): lower quantile - CQR-ACI correction\n")
    rows = []
    for nm, c in [("R1 (v1 gate)", c_r1), ("N1/N2 (v2 gate)", c_n1)]:
        if len(c):
            rows.append(dict(Gate=nm, Candidates=len(c), Reliable=int(c["accepted"].sum()),
                             Abstain=int((~c["accepted"]).sum()), BestLower_bp=c["lower_bound_bp"].max(),
                             MedianLower_bp=c["lower_bound_bp"].median(), Needed_bp=cost_rt))
        else:
            rows.append(dict(Gate=nm, Candidates=0, Reliable=0, Abstain=0, BestLower_bp=np.nan, MedianLower_bp=np.nan, Needed_bp=cost_rt))
    print(pd.DataFrame(rows).round(1).to_string(index=False))
    if len(c_n1):
        by = c_n1.groupby("window").agg(Candidates=("accepted", "size"), Accepted=("accepted", "sum"),
                                        BestLower_bp=("lower_bound_bp", "max")).round(1)
        print("\nv2 gate by window:\n" + by.to_string())
        c_n1.to_csv(os.path.join(args.out, "step6_candidates_v2.csv"), index=False)
    fig, ax = plt.subplots(figsize=(9, 4))
    for nm, c, col in [("R1 v1 gate", c_r1, "#999999"), ("N1 v2 gate", c_n1, "#2a6f97")]:
        if len(c):
            ax.hist(c["lower_bound_bp"].dropna(), bins=50, alpha=0.6, label=nm, color=col)
    ax.axvline(cost_rt, color="r", lw=2, label=f"needed {cost_rt:.0f} bp"); ax.legend()
    ax.set_xlabel("gate lower bound (bp)"); ax.set_title("Step 6: reliability gate on every candidate signal")
    fig.tight_layout(); show(fig, "step6_gate.png", args)


def step7_report(trades, c_n2, args):
    banner("STEP 7: Execute trade (reliable) / Abstain (proposed N2)")
    n_abs = int((~c_n2["accepted"]).sum()) if len(c_n2) else 0
    print(f"N2: executed {len(trades)} trades; abstained on {n_abs} candidate signals (capital preserved, wait for next opportunity).")
    if trades:
        T = pd.DataFrame([{k: v for k, v in t.items() if k not in ("ks", "vals")} for t in trades])
        T["net_bp"] = 1e4 * T["net"]
        T["side"] = np.where(T["direction"] > 0, "LONG spread (buy A, sell B)", "SHORT spread (sell A, buy B)")
        print("\nExecuted trades (first 40):")
        print(T[["window", "pair", "side", "size", "z_entry", "regime", "reason", "net_bp"]].head(40).round(2).to_string(index=False))
        print("\nExit reasons:\n" + T["reason"].value_counts().to_string())
        T.to_csv(os.path.join(args.out, "step7_trades_N2.csv"), index=False)
    else:
        print("No trade cleared the reliability gate (an honest outcome).")


def step8_report(C, trades_n2, args):
    banner("STEP 8: Regime-aware dynamic risk management and monitoring")
    print(f"Rules: size = clip(reference CQR width / current CQR width, {args.min_size}, 1); half size in Bear regime; "
          f"stop-loss |z| >= {args.stop}; time stop {args.h} days; idle capital slots earn 0%.\n")
    if trades_n2:
        s = pd.DataFrame([{"regime": t["regime"], "size": t["size"]} for t in trades_n2])
        print(f"N2 sizes: mean {s['size'].mean():.2f}, min {s['size'].min():.2f}, max {s['size'].max():.2f}")
        print("By regime at entry:\n" + s.groupby("regime")["size"].agg(["mean", "count"]).round(2).to_string())
    if len(C):
        tgt = 100 * (1 - args.alpha_v2)
        m = C.groupby("window")["cov_cqr_adaptive"].mean().mul(100).round(1)
        bad = m[(m < tgt - 10)]
        print(f"\nMonitoring: v2 coverage per window (target ~{tgt:.0f}%). Windows more than 10 points below target: "
              f"{list(bad.index) if len(bad) else 'none'}")


def step9_report(port, trades, a, b, idx, C, args, dates):
    banner("STEP 9: Portfolio performance evaluation  (TRADITIONAL vs PROPOSED, identical trading rules)")
    rows = []
    for k in ["T0", "R1", "N0", "N1", "N2", "P"]:
        r = perf(port[k], trades[k], a, b, args.max_pairs)
        lo, hi = boot_ci(port[k][a:b], args.boot)
        rows.append({"Strategy": NAMES[k], **r, "Sharpe_CI95": f"[{lo:.2f}, {hi:.2f}]" if not np.isnan(lo) else "n/a"})
    T = pd.DataFrame(rows).round(3)
    print(f"Out-of-sample {dates[a].date()} -> {dates[b - 1].date()} | cost {args.cost_bps} bp/side | fill delay {args.delay} day(s) | "
          f"{args.max_pairs} capital slots (idle slots earn 0%)\n")
    print(T.to_string(index=False))
    T.to_csv(os.path.join(args.out, "step9_performance.csv"), index=False)
    bh = idx.iloc[a:b].pct_change().dropna()
    print(f"\nNIFTY 50 buy & hold, same period: CAGR {100 * ((idx.iloc[b - 1] / idx.iloc[a]) ** (252 / (b - a)) - 1):.1f}% | "
          f"Sharpe {bh.mean() / bh.std() * math.sqrt(252):.2f} | vol {100 * bh.std() * math.sqrt(252):.1f}%")

    print("\nPaired block-bootstrap test of the Sharpe difference (proposed minus comparator):")
    comp = []
    for k0 in ["T0", "R1", "P"]:
        if np.std(port["N2"][a:b]) == 0 or np.std(port[k0][a:b]) == 0:
            continue
        obs, lo, hi, p = paired_boot(port["N2"][a:b], port[k0][a:b], args.boot)
        comp.append({"Comparator": NAMES[k0], "dSharpe": obs, "CI95_low": lo, "CI95_high": hi, "p_value": p})
    CP = pd.DataFrame(comp).round(3)
    if len(CP):
        print(CP.to_string(index=False))
        CP.to_csv(os.path.join(args.out, "step9_paired_tests.csv"), index=False)
    n2, t0 = perf(port["N2"], trades["N2"], a, b, args.max_pairs), perf(port["T0"], trades["T0"], a, b, args.max_pairs)
    print("\nVERDICT (computed from the numbers above, not pre-written):")
    if len(trades["N2"]) == 0:
        print("  N2 made no trades: the reliability gate never cleared the cost, so v2 shows no tradable edge here.")
    elif len(CP) and CP.iloc[0]["CI95_low"] > 0:
        print("  N2 beats the traditional strategy with a paired-bootstrap interval above zero (still check trade count, "
              "delay sensitivity and survivorship bias).")
    elif (n2["Sharpe"] or 0) > (t0["Sharpe"] or 0):
        print("  N2 has a higher Sharpe than the traditional strategy, but the difference is NOT statistically distinguishable "
              "from zero -- report it as suggestive only.")
    else:
        print("  N2 does not outperform the traditional strategy on this data.")
    if len(trades["N2"]) < 30:
        print(f"  Caution: only {len(trades['N2'])} N2 trades -- too few for a reliable Sharpe ratio.")
    fig, ax = plt.subplots(2, 1, figsize=(11, 8), sharex=True)
    for k in ["T0", "R1", "N0", "N2", "P"]:
        eq = np.cumprod(1 + port[k][a:b])
        ax[0].plot(dates[a:b], 100 * (eq - 1), lw=1.3 if k == "N2" else 0.9, label=NAMES[k])
        ax[1].plot(dates[a:b], -100 * (1 - eq / np.maximum.accumulate(eq)), lw=0.9)
    ax[0].set_ylabel("cumulative net return (%)"); ax[0].legend(fontsize=8); ax[0].grid(alpha=0.3)
    ax[0].set_title("Step 9: out-of-sample equity curves (net of costs)"); ax[1].set_ylabel("drawdown (%)")
    fig.tight_layout(); show(fig, "step9_equity.png", args)


# ==========================================================================
# main
# ==========================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic", action="store_true", help="offline synthetic data")
    ap.add_argument("--start", default="2014-01-01")
    ap.add_argument("--end", default="2026-12-16", help="exclusive yfinance end date; includes data through 2026-12-15")
    ap.add_argument("--form", type=int, default=504)
    ap.add_argument("--test", type=int, default=126)
    ap.add_argument("--max-pairs", type=int, default=10)
    ap.add_argument("--min-corr", type=float, default=0.3)
    ap.add_argument("--coint-p", type=float, default=0.05)
    ap.add_argument("--beta-cv", type=float, default=0.30)
    ap.add_argument("--hl-min", type=float, default=2)
    ap.add_argument("--hl-max", type=float, default=60)
    ap.add_argument("--half-p", type=float, default=0.10, help="v2: cointegration p in each half-window")
    ap.add_argument("--cost-mult", type=float, default=1.0, help="v2: shadow gross profit >= mult x round-trip cost")
    ap.add_argument("--zwin", type=int, default=60)
    ap.add_argument("--h", type=int, default=5)
    ap.add_argument("--entry", type=float, default=2.0)
    ap.add_argument("--exit-z", type=float, default=0.5)
    ap.add_argument("--stop", type=float, default=4.0)
    ap.add_argument("--alpha", type=float, default=0.10, help="v1 miscoverage")
    ap.add_argument("--alpha-bear", type=float, default=0.05)
    ap.add_argument("--alpha-v2", type=float, default=0.40, help="v2 central-interval miscoverage (declared a priori)")
    ap.add_argument("--gamma", type=float, default=0.01)
    ap.add_argument("--cost-bps", type=float, default=10.0)
    ap.add_argument("--margin-bps", type=float, default=2.0)
    ap.add_argument("--delay", type=int, default=0)
    ap.add_argument("--min-size", type=float, default=0.25)
    ap.add_argument("--trees", type=int, default=200)
    ap.add_argument("--gb-trees", type=int, default=150)
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--demo-window", type=int, default=-1)
    ap.add_argument("--out", default="results/step_outputs")
    ap.add_argument("--cache", default="data/cache")
    args, _ = ap.parse_known_args()            # also works inside Jupyter/Colab
    os.makedirs(args.out, exist_ok=True)
    np.random.seed(SEED)

    px, idx = load_data(args)
    step1_report(px, idx, args)
    logp, N, dates = np.log(px), len(px), px.index
    regime = compute_regime(idx)
    li = np.log(idx)
    ixf = pd.DataFrame({"ix_ret5": li.diff(5), "ix_ret20": li.diff(20), "ix_vol20": li.diff().rolling(20).std(),
                        "regime_score": regime.map(REGIME_SCORE)})

    W, t0, wid = [], args.form, 0
    while t0 + 30 < N:
        W.append(dict(id=wid, f0=t0 - args.form, f1=t0, t0=t0, t1=min(t0 + args.test, N),
                      d_t0=dates[t0].date()))
        t0 += args.test
        wid += 1
    print(f"\nWalk-forward: {len(W)} windows (formation {args.form} days -> trading {args.test} days)")
    for w in W:
        run_window(w, logp, ixf, regime, args)
        npair = len(w["pairs"]) if len(w["pairs"]) else 0
        v2n = int(w["pairs"]["in_v2"].sum()) if npair else 0
        v1n = int(w["pairs"]["in_v1"].sum()) if npair else 0
        print(f"  window {w['id']:>2} trading {w['d_t0']} | v1 pairs: {v1n:>2} | v2 pairs: {v2n:>2} | "
              f"{'ok' if w['ok'] else 'skipped (' + w['reason'] + ')'}")

    step2_report(W, args)
    step3_report(W, args)
    step4_report(W, args)
    C = step5_report(W, regime, args)

    port, trades, cands = {}, {}, {}
    for k in ["T0", "R1", "N0", "N1", "N2"]:
        port[k], trades[k], cands[k] = simulate(k, W, N, args)
    port["P"], trades["P"] = placebo(trades["N0"], len(trades["N2"]), N, args)

    step6_report(cands["R1"], cands["N1"], args)
    step7_report(trades["N2"], cands["N2"], args)
    step8_report(C if C is not None else pd.DataFrame(), trades["N2"], args)
    ok = [w for w in W if w["ok"]]
    a = min(w["t0"] for w in ok)
    b = min(N, max(w["t1"] for w in ok) + args.delay + 1)
    step9_report(port, trades, a, b, idx, C if C is not None else pd.DataFrame(), args, dates)
    print(f"\nAll tables and figures saved in {args.out}/")


if __name__ == "__main__":
    main()
