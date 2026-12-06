"""Step 9 acceptance: replay the daily pipeline over a historical window and require it
to reproduce the walk-forward (Step 5 xbase run) exactly.

    python scripts/paper_replay_check.py [--window 17]

Each day sees data only up to that day and goes through a real Ledger in
results/research_30y/paper_replay_v1/ (recreated every run). Compares:
  pair selection, every forecast/interval/alpha/regime, every A5 signal status, every
  fill (entry date, decision date), every closed trade's net return and costs, and every
  matured interval's coverage flag; then verifies the ledger hash chain.
Exit code 1 on any mismatch.
"""

from __future__ import annotations

import argparse
import logging
import shutil
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from racspt import paper as pp  # noqa: E402
from racspt.config import load_config  # noqa: E402
from racspt.data import load_market  # noqa: E402
from racspt.pairs import select_pairs, selected_pairs  # noqa: E402
from racspt.walkforward import make_windows  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--window", type=int, default=17)
    ap.add_argument("--paper-config", default="configs/paper/paper_v1.yaml")
    a = ap.parse_args()
    warnings.filterwarnings("ignore")
    logging.disable(logging.WARNING)
    pc = pp.load_paper_cfg(a.paper_config)
    cfg = load_config(pc["strategy_config"])
    m = load_market(cfg)
    w = [x for x in make_windows(m.panel.index, cfg) if x.idx == a.window][0]
    run = Path(pc["history_run"])
    rows = []

    def check(name: str, ok: bool, detail: str) -> None:
        rows.append({"check": name, "ok": bool(ok), "detail": detail})

    # pair selection recomputed from formation data == the walk-forward's table
    table = select_pairs(m.panel.iloc[w.form_start:w.form_end], cfg)
    cached = pd.read_csv(Path(pc["history_pairs"]) / f"W{w.idx:02d}.csv")
    s1, s2 = selected_pairs(table), selected_pairs(cached)
    same = (list(s1["stock_a"] + s1["stock_b"]) == list(s2["stock_a"] + s2["stock_b"])
            and np.allclose(s1["beta"], s2["beta"]) and np.allclose(s1["alpha"], s2["alpha"]))
    check("pair selection recomputed == walk-forward table", same, f"{len(s1)} pairs")

    art = pp.history_artifacts(pc, cfg, w.trade_start_date)   # trained before this window
    fz = pp.Frozen(cfg, pc["strategy"], pc["mode"], art["profit_model"],
                   art["return_model"], art["base_rate"], art["regime_prior"])
    out_dir = ROOT / "results/research_30y/paper_replay_v1"
    if out_dir.exists():
        for f in out_dir.rglob("*"):
            f.chmod(0o755 if f.is_dir() else 0o644)
        shutil.rmtree(out_dir)
    ledger = pp.Ledger(out_dir / "ledger")
    days = m.panel.index[w.trade_start:w.trade_end]
    for d in days:
        o = pp.run_day(m.panel, m.index, d, w.trade_start_date, table, fz,
                       past_intervals=ledger.read_all("interval_outcomes"))
        ledger.write_day(d, o, f"replay {d.date()}\n")
    pred = ledger.read_all("predictions")
    pred["date"] = pd.to_datetime(pred["date"])
    fills, touts = ledger.read_all("fills"), ledger.read_all("trade_outcomes")
    iouts = ledger.read_all("interval_outcomes")

    fc = pd.read_csv(run / "forecasts.csv", parse_dates=["date"])
    fc = fc[(fc["window"] == w.idx) & (fc["mode"] == pc["mode"])].set_index(["date", "pair"])
    p = pred.set_index(["date", "pair"])
    check("one prediction per (day, pair), incl. NO_TRADE",
          len(p) == len(fc) and not p.index.duplicated().any(), f"{len(p)} vs {len(fc)}")
    for mine, theirs in (("y_hat", "y_hat"), ("lower_90", "lower"), ("upper_90", "upper"),
                         ("gate_lower", "gate_lower"), ("gate_upper", "gate_upper"),
                         ("alpha_t", "alpha_t"), ("zscore", "zscore")):
        bad = int((~np.isclose(p[mine], fc.loc[p.index, theirs], equal_nan=True)).sum())
        check(f"{mine} == walk-forward", bad == 0, f"{bad} mismatches")
    bad = int((p["regime"] != fc.loc[p.index, "regime"]).sum())
    check("regime == walk-forward (filtered)", bad == 0, f"{bad} mismatches")
    probs = p[[c for c in p.columns if c.startswith("p_") and c != "p_profit"]]
    check("regime probabilities sum to 1, argmax == label",
          np.allclose(probs.sum(axis=1), 1) and
          (probs.idxmax(axis=1).str[2:] == p["regime"]).all(), "")

    ev = pd.read_csv(run / "events.csv", parse_dates=["date"])
    ev = ev[(ev["window"] == w.idx) & (ev["strategy"] == pc["strategy"])].set_index(["date", "pair"])
    bad = int((p.loc[ev.index, "status"] != ev["status"]).sum())
    check("signal status == walk-forward events", bad == 0, f"{bad} of {len(ev)} signals")
    acc = ev[ev["accepted"]]
    want = np.where(acc["side"] == "LONG_SPREAD", "BUY_SPREAD", "SELL_SPREAD")
    check("BUY/SELL decisions == accepted signals",
          (p.loc[acc.index, "decision"].to_numpy() == want).all()
          and (p["decision"] != "NO_TRADE").sum() == len(acc), f"{len(acc)} trades")

    tr = pd.read_csv(run / "trades.csv", parse_dates=["entry_date", "exit_date", "decision_date"])
    tr = tr[(tr["window"] == w.idx) & (tr["strategy"] == pc["strategy"])]
    k1 = set(zip(tr["pair"], tr["entry_date"].dt.date.astype(str)))
    k2 = set(zip(fills["pair"], pd.to_datetime(fills["fill_date"]).dt.date.astype(str))) if len(fills) else set()
    check("fills == walk-forward entries", k1 == k2, f"{len(k2)} fills vs {len(k1)} trades")
    if len(touts):
        t = touts.merge(tr.assign(exit_date=tr["exit_date"].dt.date.astype(str)),
                        left_on=["pair", pd.to_datetime(touts["exit_date"]).dt.date.astype(str)],
                        right_on=["pair", "exit_date"], suffixes=("", "_wf"))
        ok = (len(t) == len(tr) and np.allclose(t["net_return"], t["net_return_wf"])
              and np.allclose(t["cost_trading"], t["cost_trading_wf"])
              and np.allclose(t["cost_borrow"], t["cost_borrow_wf"]))
        check("closed trades: net, trading cost, borrow == walk-forward", ok,
              f"{len(touts)} recorded, {len(tr)} in walk-forward")
    iv = iouts.assign(origin_date=pd.to_datetime(iouts["origin_date"])).set_index(["origin_date", "pair"])
    cov = fc.loc[iv.index, "covered"].astype(bool)
    check("matured interval coverage == walk-forward", (iv["covered"].astype(bool) == cov).all(),
          f"{len(iv)} matured intervals")
    sigs = pred[pred["p_profit"].notna()]
    check("P(profit) recorded for every gate-ruled signal",
          len(sigs) == int(ev["gate_ruled"].sum()), f"{len(sigs)} vs {int(ev['gate_ruled'].sum())}")
    check("ledger hash chain verifies", not ledger.verify(), "; ".join(ledger.verify()))

    res = pd.DataFrame(rows)
    res.to_csv(out_dir / "replay_check.csv", index=False)
    pd.set_option("display.width", 200)
    print(f"replay of window {w.idx} ({days[0].date()}..{days[-1].date()}, {len(days)} days)")
    print(res.to_string(index=False))
    return 0 if res["ok"].all() else 1


if __name__ == "__main__":
    sys.exit(main())
