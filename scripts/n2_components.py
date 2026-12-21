"""Selection, pooled forecasts and execution adapted from the supplied RAC-SPT v2 script."""
from collections import deque
from itertools import combinations
import math
import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from statsmodels.tsa.stattools import coint
SEED = 42
FEATURES = ["z", "dz1", "dz5", "absz", "vol20", "mom5", "corr60",
            "ix_ret5", "ix_ret20", "ix_vol20", "regime_score"]
REGIME_SCORE = {"Bear": -1.0, "Sideways": 0.0, "Bull": 1.0}
def sharpe0(r):
    sd = np.std(r)
    return float(np.mean(r) / sd * math.sqrt(252)) if sd > 0 else 0.0


# ==========================================================================
# STEP 1: data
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
        if np.isnan(zi) or abs(zi) < args.entry or (args.paper and abs(zi) == args.entry) or abs(zi) >= args.stop:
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
    blocks = np.array_split(np.arange(n), args.blocks)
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
            p = coint(lp[a].values, lp[b].values, maxlag=args.maxlag, autolag="aic")[1]
        except Exception:
            continue
        if p > args.coint_p:
            continue
        f["coint_ok"] += 1
        intercept, beta = sm.OLS(lp[a].values, sm.add_constant(lp[b].values)).fit().params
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
        cands.append(dict(A=a, B=b, intercept=intercept, beta=beta, corr=corr.loc[a, b], p=p, half_life=hl, beta_cv=cv))

    # ---- v2 extras (computed on formation data only) ----
    for c in cands:
        a, b = c["A"], c["B"]
        try:
            c["p_h1"] = coint(lp[a].values[:half], lp[b].values[:half], maxlag=args.maxlag, autolag="aic")[1]
            c["p_h2"] = coint(lp[a].values[half:], lp[b].values[half:], maxlag=args.maxlag, autolag="aic")[1]
        except Exception:
            c["p_h1"] = c["p_h2"] = 1.0
        c["ok_halves"] = c["p_h1"] <= args.half_p and c["p_h2"] <= args.half_p
        s = lp[a].values - c["beta"] * lp[b].values
        ss = pd.Series(s)
        z = ((ss - ss.rolling(args.zwin, min_periods=args.min_periods).mean()) / ss.rolling(args.zwin, min_periods=args.min_periods).std()).values
        g = np.array([t[3] for t in rule_trades(s, z, c["beta"], 0, n, args)])
        c["shadow_n"] = len(g)
        c["shadow_gross_bp"] = 1e4 * g.mean() if len(g) else np.nan
        c["ok_profit"] = len(g) >= args.min_trades and g.mean() >= args.shadow_bp * 1e-4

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
    mu = s.rolling(args.zwin, min_periods=args.min_periods).mean()
    sd = s.rolling(args.zwin, min_periods=args.min_periods).std()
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


def paper_frame(a, b, pair, market, args):
    """Equations 4–8. Coefficients remain fixed throughout the trading window."""
    beta = pair["beta"]
    spread = a - pair["intercept"] - beta * b
    rolling = spread.rolling(args.zwin, min_periods=args.min_periods)
    ra, rb = a.diff(), b.diff()
    frame = pd.DataFrame({
        "s": spread,
        "z": (spread - rolling.mean()) / rolling.std(),
        "change": spread.diff(),
        "volatility": spread.diff().rolling(args.vol_window).std() / (1 + beta if args.volatility_on_gross else 1),
        "return_i": ra, "return_j": rb,
        "correlation": ra.rolling(args.zwin).corr(rb),
        "beta": beta,
    }).join(market)
    frame["y"] = spread.shift(-args.h) - spread
    if args.normalized:
        frame["y"] /= 1 + abs(beta)
    frame["pos"] = np.arange(len(frame))
    return frame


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
    for c in (sel2 if args.paper and not args.include_initial else sel1 + sel2):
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
    if args.paper and not args.v2_predictors:
        frames = {k: paper_frame(logp[k[0]], logp[k[1]], c, ixf, args) for k, c in union.items()}
        features = list(next(iter(frames.values())).columns.drop(["y", "pos"]))
    else:
        frames = {k: make_frame(logp[k[0]], logp[k[1]], c["beta"], ixf, args) for k, c in union.items()}
        features = FEATURES

    # ---- STEP 4: train forecasting models on the formation window ----
    D = pd.concat([
        fr.iloc[f0:f1 - args.h][features + ["y", "pos"]].dropna().assign(pair="/".join(pair))
        for pair,fr in frames.items()
    ])
    cut = f0 + int(args.train_frac * (f1 - args.h - f0))
    tr, ca = D[D["pos"] <= cut - args.h], D[D["pos"] > cut]       # h-day embargo
    if len(tr) < 200 or len(ca) < 60:
        w["reason"] = "too little data"
        return w
    Xtr, ytr, Xca, yca = tr[features].values, tr["y"].values, ca[features].values, ca["y"].values
    rf = RandomForestRegressor(n_estimators=args.trees, max_depth=args.model["max_depth"], min_samples_leaf=args.model["min_samples_leaf"],
                               max_features=args.model["max_features"], random_state=args.seed, n_jobs=1).fit(Xtr, ytr)
    pred_ca = rf.predict(Xca)
    res = np.abs(yca - pred_ca)
    gbk = dict(loss="quantile", n_estimators=args.gb_trees, max_depth=args.model["gbr_max_depth"], learning_rate=args.model["gbr_learning_rate"], subsample=args.model["gbr_subsample"],
               min_samples_leaf=args.model["gbr_min_samples_leaf"], random_state=args.seed)
    gb_lo = GradientBoostingRegressor(alpha=args.levels[0], **gbk).fit(Xtr, ytr)
    gb_hi = GradientBoostingRegressor(alpha=args.levels[1], **gbk).fit(Xtr, ytr)
    lo_c, hi_c = gb_lo.predict(Xca), gb_hi.predict(Xca)
    lo_c, hi_c = np.minimum(lo_c, hi_c), np.maximum(lo_c, hi_c)
    E = np.maximum(lo_c - yca, yca - hi_c)                         # CQR conformity scores
    if args.paper:
        assert tr["pos"].max()+args.h < ca["pos"].min()
        assert ca["pos"].max()+args.h < t0
        w["calibration"] = pd.DataFrame(dict(window=w["id"],date=ca.index,y=yca,
            forecast=pred_ca,q_low=lo_c,q_high=hi_c,score=E))
    qc0 = conformal_q(E, args.alpha_v2)
    wref = float(np.quantile(hi_c - lo_c + 2 * qc0, args.ref_quantile))
    if args.export_v2:
        assert tr["pos"].max()+args.h < ca["pos"].min()
        assert ca["pos"].max()+args.h < t0
        w["calibration"] = pd.DataFrame(dict(
            window=w["id"], pair=ca["pair"].values, date=ca.index, outcome=yca,
            forecast=pred_ca, q_low=lo_c, q_high=hi_c, score=E,
            static_correction=qc0, static_width=hi_c-lo_c+2*qc0, reference_width=wref))
    q_fix = None if args.paper else conformal_q(res, args.alpha)
    ss_res, ss_tot = ((yca - pred_ca) ** 2).sum(), ((yca - yca.mean()) ** 2).sum()
    w["model"] = dict(n_train=len(tr), n_cal=len(ca), MAE_bp=1e4 * res.mean(), R2_cal=1 - ss_res / ss_tot,
                      DirAcc=float(np.mean(np.sign(pred_ca) == np.sign(yca))),
                      CQR_cov_cal=float(np.mean((yca >= lo_c - qc0) & (yca <= hi_c + qc0))),
                      CQR_width_bp=1e4 * wref, ystd_bp=1e4 * yca.std())
    w["importance"] = pd.Series(rf.feature_importances_, index=features)
    w["cal_scatter"] = (yca, pred_ca)
    w["q_fix"], w["wref"] = q_fix, wref

    # ---- STEP 5: adaptive conformal prediction over the trading window ----
    reg_arr = regime.values[t0:t1]
    if not args.paper:
        a1_tgt = np.array([args.alpha_bear if r == "Bear" else args.alpha for r in reg_arr])
    # Match the paper's stated global 60% target for both static and adaptive CQR.
    # Regime effects are evaluated separately; Bear-risk exposure is handled in sizing.
    a2_tgt = np.full(len(reg_arr), args.alpha_v2, dtype=float)
    pdata, recs = [], []
    for key, c in union.items():
        fr = frames[key]
        X = fr[features].iloc[t0:t1].fillna(0.0).values
        yhat = rf.predict(X)
        lo, hi = gb_lo.predict(X), gb_hi.predict(X)
        lo, hi = np.minimum(lo, hi), np.maximum(lo, hi)
        y = fr["y"].values[t0:t1]
        if args.paper:
            # The bridge applies Eq. 13 once, using only matured scores.
            pdata.append(dict(name=f"{key[0]}/{key[1]}", beta=c["beta"], in_v2=key in names2,
                              s=fr["s"].values, z=fr["z"].values, yhat=yhat, lo=lo, hi=hi,
                              wref=wref, regime=reg_arr, y=y, dates=fr.index[t0:t1],
                              scores=E, calibration_regimes=regime.loc[ca.index].to_numpy(), frame=fr.iloc[t0:t1]))
            continue
        n_t = t1 - t0
        pool1, pool2 = deque(res.tolist(), maxlen=args.pool), deque(E.tolist(), maxlen=args.pool)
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
            q2[u] = np.quantile(np.fromiter(pool2, float), 1 - float(np.clip(al2, args.amin, args.amax)))
            al2_path[u] = al2
        nm = f"{key[0]}/{key[1]}"
        pdata.append(dict(name=nm, beta=c["beta"], in_v1=key in names1, in_v2=key in names2,
                          s=fr["s"].values, z=fr["z"].values, yhat=yhat, q_aci=q1, q_fix=q_fix,
                          lo=lo, hi=hi, qc=q2, q_static=qc0, wref=wref, regime=reg_arr, alpha_t=al2_path, y=y,
                          dates=fr.index[t0:t1], scores=E, frame=fr.iloc[t0:t1]))
        ok = ~np.isnan(y)
        recs.append(pd.DataFrame({
            "date": fr.index[t0:t1][ok], "pair": nm, "window": w["id"], "in_v2": key in names2,
            "regime": reg_arr[ok], "y": y[ok], "yhat": yhat[ok],
            "q_aci": q1[ok], "cov_aci": np.abs(y[ok] - yhat[ok]) <= q1[ok],
            # Static CQR: one fixed calibration correction qc0 for the full test window.
            "cqr_static_width": (hi - lo + 2 * qc0)[ok],
            "cov_cqr_static": (y[ok] >= (lo - qc0)[ok]) & (y[ok] <= (hi + qc0)[ok]),
            # Adaptive CQR: q2 is updated only after the h-day outcome matures.
            "cqr_adaptive_width": (hi - lo + 2 * q2)[ok],
            "cov_cqr_adaptive": (y[ok] >= (lo - q2)[ok]) & (y[ok] <= (hi + q2)[ok])}))
    w["pairs_data"], w["conf"], w["ok"] = pdata, pd.concat(recs) if recs else None, True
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
        if args.paper and not args.normalized:
            # Eq. 15 compares raw spread bounds with the gross exposure cost.
            lb /= 1 + abs(info["beta"])
        ok, size = lb > cost_rt, 1.0
        if name == "N2":
            width = (info["hi"] - info["lo"]) + 2 * info["qc"]
            denominator = width + args.epsilon if args.paper else max(width, 1e-9)
            size = float(np.clip(info["wref"] / denominator, args.min_size, 1.0))
            if info["regime"] == "Bear":
                size *= args.bear_size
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
                if np.isnan(zi) or abs(zi) < args.entry or (args.paper and abs(zi) == args.entry) or abs(zi) >= args.stop:
                    i += 1
                    continue
                if i + 1 >= N:
                    break
                d = -1 if zi > 0 else 1
                u = i - t0
                info = dict(beta=beta,yhat=pr["yhat"][u], q_aci=None if args.paper else pr["q_aci"][u], lo=pr["lo"][u], hi=pr["hi"][u],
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


def boot_ci(r, reps, block=10, seed=SEED):
    if np.std(r) == 0:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    v = [sharpe0(r[_bidx(len(r), rng, block)]) for _ in range(reps)]
    return np.percentile(v, 2.5), np.percentile(v, 97.5)


