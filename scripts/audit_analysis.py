#!/usr/bin/env python
"""Reviewer audit of the India vs US comparison: statistics, benchmarks, regimes, pairs,
conformal/ACI, sizing and risk. READ-ONLY on every run it reads.

    python scripts/audit_analysis.py [--audit configs/audit_india_us.yaml]

Reads results/holdout/<market>/ (frozen) and, when present, the explicit-cost scenario runs
in <out_dir>/<market>_<scenario>/. Writes CSVs to results/audit_india_us/analysis_v1/.

Statistics (why each one):
* Sharpe 95% CI by MOVING-BLOCK bootstrap of daily returns (blocks of 21 and 63 days):
  positions last days and windows share a model, so daily returns are autocorrelated and an
  i.i.d. bootstrap would understate uncertainty.
* Newey-West (HAC) t-statistic of the mean daily return, lag 10 (> max holding period):
  the same dependence, handled analytically instead of by resampling.
* Holm correction across every (market, strategy) test: we test many strategies at once,
  so the chance of one false "significant" result grows with the number of tests.
* India - US Sharpe difference: the two markets trade on different calendars, so each is
  bootstrapped on its own and the draws are differenced (treats the markets as
  independent; their daily returns are not aligned, so no pairing is possible).
* Gate selection (accepted vs rejected z-signals): WINDOW-CLUSTER bootstrap, resampling
  whole walk-forward windows, because trades in one window share pairs and a fitted model.
Convention: Sharpe = mean / sd * sqrt(252), zero risk-free rate, sample sd (racspt.metrics).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy import stats
from statsmodels.tsa.stattools import coint

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from racspt.config import load_config  # noqa: E402
from racspt.data import load_market  # noqa: E402
from racspt.metrics import performance_metrics, selection_metrics, sharpe  # noqa: E402

OUT = Path("results/audit_india_us/analysis_v2")  # v2: cost runs from costs_v2 (delayed-fill fix)
# An audit yaml may set `analysis_dir` (overrides OUT) and `name_prefix` (scenario run
# folders are <out_dir>/<name_prefix><market>_<scenario>); both default to the values above.
STRATS = ["A0_zscore", "A1_ml_point", "A2_cp_split", "A3_cp_aci", "P_random",
          "A4_cp_aci_sized", "A5_racspt"]
TESTED = ["A0_zscore", "A1_ml_point", "A3_cp_aci", "A4_cp_aci_sized", "A5_racspt"]


def load_run(d: Path, cal: pd.DatetimeIndex) -> dict:
    """Returns on the full trading calendar (days with no pair = cash at 0.0)."""
    ret = pd.read_csv(d / "returns.csv", index_col=0, parse_dates=True)
    win = pd.read_csv(d / "windows.csv", parse_dates=["trade_start", "trade_end"])
    c = cal[(cal >= win["trade_start"].min()) & (cal <= win["trade_end"].max())]
    return {"returns": ret.reindex(c).fillna(0.0),
            "trades": pd.read_csv(d / "trades.csv", parse_dates=["entry_date", "exit_date"]),
            "events": pd.read_csv(d / "events.csv", parse_dates=["date"]),
            "windows": win}


def block_sharpes(r: np.ndarray, block: int, n_boot: int, rng) -> np.ndarray:
    n = r.size
    nb = int(np.ceil(n / block))
    starts = rng.integers(0, n - block + 1, size=(n_boot, nb))
    idx = (starts[:, :, None] + np.arange(block)).reshape(n_boot, -1)[:, :n]
    x = r[idx]
    sd = x.std(axis=1, ddof=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(sd > 1e-12, x.mean(axis=1) / sd * np.sqrt(252.0), np.nan)


def newey_west_t(r: np.ndarray, lag: int = 10) -> tuple:
    """HAC t-statistic and two-sided p-value for mean(r) = 0 (Bartlett kernel)."""
    n = r.size
    e = r - r.mean()
    s = e @ e / n
    for k in range(1, lag + 1):
        s += 2 * (1 - k / (lag + 1)) * (e[k:] @ e[:-k]) / n
    if s <= 0:
        return float("nan"), float("nan")
    t = r.mean() / np.sqrt(s / n)
    return float(t), float(2 * stats.norm.sf(abs(t)))


def holm(p: pd.Series) -> pd.Series:
    """Holm step-down adjusted p-values (NaN kept as NaN)."""
    q = p.dropna().sort_values()
    m = len(q)
    adj = np.minimum(1.0, np.maximum.accumulate((m - np.arange(m)) * q.to_numpy()))
    return pd.Series(adj, index=q.index).reindex(p.index)


def stat_table(runs: dict, n_boot: int, seed: int) -> tuple:
    rows, draws = [], {}
    for (mkt, scen), run in runs.items():
        for s in STRATS:
            r = run["returns"][s].to_numpy()
            tr = run["trades"][run["trades"]["strategy"] == s]
            row = {"market": mkt, "scenario": scen, "strategy": s, "n_days": r.size,
                   "n_trades": len(tr), "sharpe": sharpe(r)}
            if len(tr) >= 2 and np.std(r) > 0:
                rng = np.random.default_rng(seed)
                for b in (21, 63):
                    d = block_sharpes(r, b, n_boot, rng)
                    d = d[np.isfinite(d)]
                    row[f"sharpe_ci{b}_low"], row[f"sharpe_ci{b}_high"] = np.quantile(d, [.025, .975])
                    row[f"p_sharpe_le0_b{b}"] = float((d <= 0).mean())
                    if b == 21:
                        draws[(mkt, scen, s)] = d
                row["nw_t"], row["nw_p"] = newey_west_t(r)
                row["trade_t_p"] = float(stats.ttest_1samp(tr["net_return"], 0.0).pvalue) \
                    if len(tr) > 2 else np.nan
            rows.append(row)
    t = pd.DataFrame(rows)
    for scen in t["scenario"].unique():
        m = (t["scenario"] == scen) & t["strategy"].isin(TESTED)
        t.loc[m, "nw_p_holm"] = holm(t.loc[m, "nw_p"])
    diff = []
    for scen in t["scenario"].unique():
        for s in STRATS:
            a, b = draws.get(("india", scen, s)), draws.get(("us", scen, s))
            if a is None or b is None:
                continue
            k = min(a.size, b.size)
            d = a[:k] - b[:k]
            diff.append({"scenario": scen, "strategy": s,
                         "sharpe_india": t.query("market=='india' and scenario==@scen and strategy==@s")["sharpe"].iloc[0],
                         "sharpe_us": t.query("market=='us' and scenario==@scen and strategy==@s")["sharpe"].iloc[0],
                         "diff_ci_low": np.quantile(d, .025), "diff_ci_high": np.quantile(d, .975),
                         "p_india_le_us": float((d <= 0).mean())})
    return t, pd.DataFrame(diff)


def selection_table(runs: dict, seed: int) -> pd.DataFrame:
    rows = []
    for (mkt, scen), run in runs.items():
        ev = run["events"]
        ev = ev[(ev["strategy"] == "A3_cp_aci") & ev["gate_ruled"]]
        ev = ev.assign(cluster=ev["window"].astype(str))
        if ev.empty or not ev["accepted"].any():
            rows.append({"market": mkt, "scenario": scen, "n_events": len(ev)})
            continue
        m = selection_metrics(ev, n_boot=10_000, seed=seed, cluster_col="cluster")
        rows.append({"market": mkt, "scenario": scen, **{k: m.get(k) for k in (
            "n_events", "n_accepted", "mean_accepted", "mean_rejected", "mean_difference",
            "diff_ci_low", "diff_ci_high", "diff_ci_cluster_low", "diff_ci_cluster_high",
            "n_clusters", "mannwhitney_p")}})
    return pd.DataFrame(rows)


def benchmarks(mkt: str, run: dict, index: pd.Series) -> list:
    r = run["returns"]
    ix = index.pct_change().reindex(r.index).fillna(0.0)
    out = []
    for name, x in (("BUY_HOLD_INDEX", ix), ("CASH", pd.Series(0.0, index=r.index))):
        m = performance_metrics(x)
        out.append({"market": mkt, "strategy": name, "cagr": m["cagr"], "ann_vol": m["ann_vol"],
                    "sharpe": m["sharpe"], "max_drawdown": m["max_drawdown"],
                    "calmar": m["cagr"] / m["max_drawdown"] if m["max_drawdown"] > 0 else np.nan,
                    "corr_with_index": np.nan})
    for s in ("A0_zscore", "A1_ml_point", "A3_cp_aci", "A5_racspt"):
        m = performance_metrics(r[s])
        out.append({"market": mkt, "strategy": s, "cagr": m["cagr"], "ann_vol": m["ann_vol"],
                    "sharpe": m["sharpe"], "max_drawdown": m["max_drawdown"],
                    "calmar": m["cagr"] / m["max_drawdown"] if m["max_drawdown"] > 0 else np.nan,
                    "corr_with_index": float(r[s].corr(ix))})
    return out


def regimes(mkt: str, run: dict, fc: pd.DataFrame) -> tuple:
    reg = fc.groupby("date")["regime"].first()
    reg.index = pd.to_datetime(reg.index)
    reg = reg.reindex(run["returns"].index)
    dist = reg.value_counts(normalize=True, dropna=False).rename("share").reset_index()
    dist.insert(0, "market", mkt)
    rows = []
    tr = run["trades"]
    for g in ("bull", "sideways", "bear"):
        days = reg == g
        for s in STRATS:
            x = run["returns"].loc[days, s]
            t = tr[(tr["strategy"] == s) & tr["entry_date"].map(reg).eq(g)]
            rows.append({"market": mkt, "regime": g, "strategy": s, "n_days": int(days.sum()),
                         "ann_return": float(x.mean() * 252) if len(x) else np.nan,
                         "sharpe": sharpe(x), "n_trades_entered": len(t),
                         "win_rate": float((t["net_return"] > 0).mean()) if len(t) else np.nan,
                         "mean_trade": float(t["net_return"].mean()) if len(t) else np.nan})
    return dist, pd.DataFrame(rows)


def pair_tables(mkt: str, pair_dir: Path, windows: pd.DataFrame, panel: pd.DataFrame,
                n_universe: int) -> tuple:
    reasons, sel = [], []
    n_cand = n_universe * (n_universe - 1) // 2
    for w in windows["window"]:
        t = pd.read_csv(pair_dir / f"W{w:02d}.csv")
        rr = t["reject_reason"].fillna("SELECTED").value_counts().to_dict()
        rr["corr<min_corr (pre-filter)"] = n_cand - len(t)
        tested = t["coint_pvalue"].notna()
        rr.update({"window": w, "candidates": n_cand, "coint_tested": int(tested.sum()),
                   "coint_p<=0.05": int((t["coint_pvalue"] <= 0.05).sum()),
                   "expected_false_pos_5pct": 0.05 * int(tested.sum()),
                   "bh_q<=0.05": int((t["coint_qvalue"] <= 0.05).sum())})
        reasons.append(rr)
        row = windows.loc[windows["window"] == w].iloc[0]
        for _, p in t[t["selected"].astype(bool)].iterrows():
            px = np.log(panel[[p["stock_a"], p["stock_b"]]])
            oos = px.loc[row["trade_start"]:row["trade_end"]].dropna()
            p_oos = coint(oos.iloc[:, 0], oos.iloc[:, 1], trend="c", autolag="aic")[1] \
                if len(oos) > 30 else np.nan
            nxt = Path(pair_dir / f"W{w + 1:02d}.csv")
            again = np.nan
            if nxt.exists():
                n = pd.read_csv(nxt)
                again = bool(((n["stock_a"] == p["stock_a"]) & (n["stock_b"] == p["stock_b"])
                              & n["selected"].astype(bool)).any())
            sel.append({"market": mkt, "window": w, "pair": f"{p['stock_a']}/{p['stock_b']}",
                        "beta": p["beta"], "beta_cv": p["beta_cv"], "correlation": p["correlation"],
                        "coint_pvalue": p["coint_pvalue"], "coint_qvalue_bh": p["coint_qvalue"],
                        "half_life": p["half_life"], "oos_coint_pvalue": p_oos,
                        "oos_still_coint_5pct": (p_oos <= 0.05) if np.isfinite(p_oos) else np.nan,
                        "reselected_next_window": again})
    rs = pd.DataFrame(reasons).fillna(0)
    rs.insert(0, "market", mkt)
    return rs, pd.DataFrame(sel)


def aci_and_sizing(mkt: str, fc: pd.DataFrame, run: dict, K: int) -> tuple:
    a = []
    for mode, g in fc.groupby("mode"):
        for reg, h in [("all", g)] + list(g.groupby("regime")):
            a.append({"market": mkt, "mode": mode, "regime": reg, "n": len(h),
                      "coverage": h["covered"].mean(), "alpha_mean": h["alpha_t"].mean(),
                      "alpha_p05": h["alpha_t"].quantile(.05), "alpha_p95": h["alpha_t"].quantile(.95),
                      "width_mean": (h["upper"] - h["lower"]).mean(),
                      "width_p95": (h["upper"] - h["lower"]).quantile(.95)})
    s, tr, cal = [], run["trades"], run["returns"].index
    for strat in ("A0_zscore", "A3_cp_aci", "A4_cp_aci_sized", "A5_racspt"):
        t = tr[tr["strategy"] == strat]
        if t.empty:
            continue
        open_n = pd.Series(0, index=cal)
        gross = pd.Series(0.0, index=cal)
        for _, x in t.iterrows():
            m = (cal >= x["entry_date"]) & (cal <= x["exit_date"])
            open_n[m] += 1
            gross[m] += x["weight"] / K
        pnl = t.groupby("pair")["net_return"].sum().abs()
        s.append({"market": mkt, "strategy": strat, "n_trades": len(t),
                  "weight_mean": t["weight"].mean(), "weight_min": t["weight"].min(),
                  "weight_p50": t["weight"].median(), "weight_max": t["weight"].max(),
                  "days_with_position_pct": float((open_n > 0).mean() * 100),
                  "max_simultaneous_pairs": int(open_n.max()),
                  "mean_pairs_when_invested": float(open_n[open_n > 0].mean()) if (open_n > 0).any() else 0,
                  "max_gross_exposure_pct_capital": float(gross.max() * 100),
                  "top_pair_share_of_abs_pnl": float(pnl.max() / pnl.sum()) if pnl.sum() > 0 else np.nan,
                  "n_distinct_pairs_traded": int(t["pair"].nunique())})
    return pd.DataFrame(a), pd.DataFrame(s)


def validate_costs(runs: dict, au: dict, cals: dict) -> pd.DataFrame:
    """(1) xslip must reproduce every frozen trade and differ by exactly 2*slip*weight;
    (2) racspt.cost_sensitivity.audit_costs (double counting, fills, delay) on every
    explicit-cost scenario."""
    from racspt import cost_sensitivity as cs
    rows = []
    for mkt in au["markets"]:
        f, s = runs.get((mkt, "frozen")), runs.get((mkt, "xslip"))
        if f is not None and s is not None:
            k = ["strategy", "pair", "window", "entry_date", "exit_date", "side"]
            m = f["trades"].merge(s["trades"], on=k, how="outer", suffixes=("_f", "_s"),
                                  indicator=True)
            both = m[m["_merge"] == "both"]
            slip = au["scenarios"]["xslip"][mkt]["slippage_bp"] * 1e-4
            ok = (len(both) == len(m) and np.allclose(both["weight_f"], both["weight_s"])
                  and np.allclose(both["net_return_f"] - both["net_return_s"],
                                  2 * slip * both["weight_f"], atol=1e-12))
            rows.append({"market": mkt, "scenario": "xslip", "check":
                         "reproduces every frozen trade; differs by exactly 2*slippage*weight",
                         "ok": bool(ok), "detail": f"{len(both)}/{len(m)} trades matched"})
        for scen in au["scenarios"]:
            if (mkt, scen) not in runs:
                continue
            cfg = load_config(Path(au["out_dir"]) / f"{au.get('name_prefix', '')}{mkt}_{scen}" / "config.yaml")
            run = cs.load_run(Path(au["out_dir"]) / f"{au.get('name_prefix', '')}{mkt}_{scen}")
            for r in cs.audit_costs(run, cfg, run["returns"].index):
                rows.append({"market": mkt, "scenario": scen, **r})
    return pd.DataFrame(rows)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--audit", default="configs/audit_india_us.yaml")
    ap.add_argument("--n-boot", type=int, default=5000)
    a = ap.parse_args()
    au = yaml.safe_load(Path(a.audit).read_text(encoding="utf-8"))
    global OUT
    OUT = Path(au.get("analysis_dir", OUT))
    OUT.mkdir(parents=True, exist_ok=True)
    runs, mk = {}, {}
    seed = None
    for mkt, src in au["markets"].items():
        cfg = load_config(src["frozen_config"])
        seed = cfg.seed
        market = load_market(cfg)
        mk[mkt] = (cfg, market)
        cal = market.panel.index
        runs[(mkt, "frozen")] = load_run(Path(src["frozen_dir"]), cal)
        for scen in au["scenarios"]:
            d = Path(au["out_dir"]) / f"{au.get('name_prefix', '')}{mkt}_{scen}"
            if (d / "returns.csv").exists():
                runs[(mkt, scen)] = load_run(d, cal)

    val = validate_costs(runs, au, None)
    val.to_csv(OUT / "cost_validation.csv", index=False)
    print(f"cost validation: {int(val['ok'].sum())}/{len(val)} checks pass")
    if not val["ok"].all():
        print(val[~val["ok"]].to_string(index=False))

    st, diff = stat_table(runs, a.n_boot, seed)
    st.to_csv(OUT / "stats_sharpe_ci.csv", index=False)
    diff.to_csv(OUT / "stats_india_minus_us.csv", index=False)
    sel = selection_table(runs, seed)
    sel.to_csv(OUT / "stats_gate_selection.csv", index=False)

    bm, rd, rp, rs, sp, ac, sz = [], [], [], [], [], [], []
    for mkt, (cfg, market) in mk.items():
        run = runs[(mkt, "frozen")]
        bm += benchmarks(mkt, run, market.index)
        fc = pd.read_csv(Path(au["markets"][mkt]["frozen_dir"]) / "forecasts.csv",
                         usecols=["date", "mode", "regime", "alpha_t", "lower", "upper", "covered"])
        d1, d2 = regimes(mkt, run, fc)
        rd.append(d1)
        rp.append(d2)
        r1, r2 = pair_tables(mkt, Path("results/pairs") / cfg.name, run["windows"],
                             market.panel, market.panel.shape[1])
        rs.append(r1)
        sp.append(r2)
        a1, a2 = aci_and_sizing(mkt, fc, run, cfg.pairs.K)
        ac.append(a1)
        sz.append(a2)
    pd.DataFrame(bm).to_csv(OUT / "benchmarks.csv", index=False)
    pd.concat(rd).to_csv(OUT / "regime_distribution.csv", index=False)
    pd.concat(rp).to_csv(OUT / "regime_performance.csv", index=False)
    pd.concat(rs).to_csv(OUT / "pair_selection_reasons.csv", index=False)
    pairs = pd.concat(sp)
    pairs.to_csv(OUT / "selected_pairs_beta_stability.csv", index=False)
    pd.concat(ac).to_csv(OUT / "aci_alpha_width.csv", index=False)
    pd.concat(sz).to_csv(OUT / "sizing_and_risk.csv", index=False)
    print(f"wrote {OUT}/ ({len(runs)} runs: {sorted(set(s for _, s in runs))})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
