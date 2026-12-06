"""Phases 10-16 report: H1-H4 of docs/research_30y/PREREG_phases10-16.md.

    python scripts/reliability_report.py

Reads finished walk-forward folders under results/<run>/; writes
results/research_30y/phases10-16/. Prints a PASS/FAIL verdict per hypothesis.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from racspt import reliability as rl  # noqa: E402

F = lambda x: f"{x:.4f}"  # noqa: E731


def load(run):
    d = Path("results") / run
    return (yaml.safe_load((d / "config.yaml").read_text()),
            pd.read_csv(d / "forecasts.csv"), pd.read_csv(d / "events.csv"),
            pd.read_csv(d / "windows.csv"), pd.read_csv(d / "summary.csv", index_col=0))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/history_audit.yaml")
    rc = yaml.safe_load(Path(ap.parse_args().config).read_text())["reliability"]
    pc = rc["profit"]
    out = Path("results/research_30y/phases10-16"); out.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 220)

    runs = list(dict.fromkeys([rc["baseline"], "us_30y_pit", *rc["forecaster_runs"],
                               *[r for p in rc["pairs"] for r in p]]))
    data = {r: load(r) for r in runs}

    # ---------------- phases 10/11: prediction reliability ----------------
    pr, skill = [], []
    for r, (cfg, fc, *_rest) in data.items():
        ir = rl.interval_reliability(fc, rc["mode"], rc["n_bins"], rc["crash"])
        ir["by_vol"].assign(run=r).to_csv(out / f"h1_by_vol_{r}.csv", index=False)
        pr.append({"run": r, **{k: v for k, v in ir.items() if not isinstance(v, pd.DataFrame)}})
        skill.append({"run": r, **rl.forecast_skill(fc)})
    pr, skill = pd.DataFrame(pr).set_index("run"), pd.DataFrame(skill).set_index("run")
    pr.to_csv(out / "h1_intervals.csv"); skill.to_csv(out / "h2_skill.csv")
    print("\n===== PHASE 10/11: prediction reliability (C2 ACI) =====")
    print(pr.to_string(float_format=F))
    print("\n-- conditional coverage by spread-volatility quintile --")
    for r in runs:
        print(f"  {r:<18s} " + "  ".join(
            f"{c:.3f}" for c in pd.read_csv(out / f"h1_by_vol_{r}.csv")["coverage"]))
    print("\n-- H2 forecast skill --")
    print(skill.to_string(float_format=F))

    verdict = []
    lo, hi = rc["h1_coverage_band"]
    base_of = {"us_30y_vn": rc["baseline"], "us_30y_pit_vn": "us_30y_pit"}
    h1 = []
    for r in [x for p in rc["pairs"] for x in p]:
        a = lo <= pr.loc[r, "coverage"] <= hi
        b = pr.loc[r, "cond_spread"] <= rc["h1_spread_ratio_max"] * pr.loc[base_of[r], "cond_spread"]
        h1.append(a and b)
        verdict.append({"hypothesis": "H1a coverage in band", "run": r, "pass": a,
                        "value": pr.loc[r, "coverage"]})
        verdict.append({"hypothesis": "H1b cond. spread <= 0.5 x V0", "run": r, "pass": b,
                        "value": pr.loc[r, "cond_spread"] / pr.loc[base_of[r], "cond_spread"]})
    for r in rc["forecaster_runs"] + ["us_30y_pit_vn"]:
        ok = skill.loc[r, "oos_r2_vs_zero"] > 0 and skill.loc[r, "hit_rate"] > 0.5 \
            and skill.loc[r, "hit_p_value"] < rc["h2_p_max"]
        verdict.append({"hypothesis": "H2 forecast skill", "run": r, "pass": ok,
                        "value": skill.loc[r, "oos_r2_vs_zero"]})

    # ---------------- phases 12-15: profit reliability ----------------
    print("\n===== PHASE 12-15: profit reliability (walk-forward, embargoed) =====")
    for r in [x for p in rc["pairs"] for x in p]:
        cfg, fc, ev, win, _ = data[r]
        ps = rl.pair_stats(Path("results/pairs") / r)
        sig = rl.build_signals(ev, fc, ps, pc["strategy"], rc["mode"],
                               cfg["features"]["horizon"])
        emb = int(cfg["trade"]["max_hold"]) + int(pc["embargo_extra_bdays"])
        pred = rl.walk_forward_profit(sig, win, emb, pc, int(cfg["seed"]))
        d = rl.decide(pred, pc["p_min"], pc["eret_min"])
        d.to_csv(out / f"h3_predictions_{r}.csv", index=False)
        sc = rl.profit_scores(pred, rc["n_bins"]); sc.to_csv(out / f"h3_scores_{r}.csv", index=False)
        dt = rl.decision_table(d, pc["p_min"]); dt.to_csv(out / f"h4_decisions_{r}.csv", index=False)
        pp = rl.per_pair(d, pc["per_pair_min"]); pp.to_csv(out / f"per_pair_{r}.csv", index=False)
        print(f"\n######## {r}: {len(sig)} signals, {len(pred)} scored OOS "
              f"in {pred['window'].nunique()} windows (embargo {emb} bdays)")
        print("chosen model per window:", pred.groupby("window")["chosen"].first()
              .value_counts().to_dict())
        print(sc.to_string(index=False, float_format=F))
        print(dt.to_string(index=False, float_format=F))
        print(f"-- per pair (>= {pc['per_pair_min']} OOS signals) --")
        print(pp.to_string(index=False, float_format=F))
        prim = sc.set_index("model").loc["p_primary"]
        verdict.append({"hypothesis": "H3a BSS > 0", "run": r, "pass": prim["bss"] > 0,
                        "value": prim["bss"]})
        verdict.append({"hypothesis": "H3b win top q > bottom q", "run": r,
                        "pass": prim["win_top_q"] > prim["win_bottom_q"],
                        "value": prim["win_top_q"] - prim["win_bottom_q"]})
        e, al = dt.iloc[0], dt.set_index("rule").loc["all signals"]
        verdict.append({"hypothesis": "H4 engine mean>0 (p<.05) & > all", "run": r,
                        "pass": bool(e["mean_net_ret"] > 0 and e["p_value"] < rc["h4_p_max"]
                                     and e["mean_net_ret"] > al["mean_net_ret"]),
                        "value": e["mean_net_ret"]})

    # ---------------- Addendum A: 15-year vs expanding history ----------------
    aa = rc["addendum_a"]
    print(f"\n===== ADDENDUM A: P(profit) trained on {aa['train_years']}y rolling vs "
          f"expanding, scored on signals >= {aa['eval_start']} =====")
    for r in [x for p in rc["pairs"] for x in p]:
        cfg, fc, ev, win, _ = data[r]
        ps = rl.pair_stats(Path("results/pairs") / r)
        sig = rl.build_signals(ev, fc, ps, pc["strategy"], rc["mode"],
                               cfg["features"]["horizon"])
        emb = int(cfg["trade"]["max_hold"]) + int(pc["embargo_extra_bdays"])
        win_a = win[pd.to_datetime(win["trade_start"]) >= aa["eval_start"]]
        full = pd.read_csv(out / f"h3_predictions_{r}.csv", parse_dates=["date"])
        full = full[full["date"] >= aa["eval_start"]].drop(columns=["decision"])
        short = rl.walk_forward_profit(sig, win_a, emb,
                                       {**pc, "train_years": aa["train_years"]},
                                       int(cfg["seed"]))
        assert len(full) == len(short), "30Y and 15Y must score the same signals"
        d30 = rl.decide(full, pc["p_min"], pc["eret_min"])
        d15 = rl.decide(short, pc["p_min"], pc["eret_min"])
        d15.to_csv(out / f"addA_predictions_{r}.csv", index=False)
        rows = {}
        for lab, pred, dd in (("30Y_expanding", full, d30),
                              (f"{aa['train_years']}Y_rolling", short, d15)):
            sc = rl.profit_scores(pred, rc["n_bins"]).set_index("model").loc["p_primary"]
            en = rl.decision_table(dd, pc["p_min"]).iloc[0]
            rows[lab] = {"BSS": sc["bss"], "win_top_q": sc["win_top_q"],
                         "win_bottom_q": sc["win_bottom_q"], "engine_n": en["n"],
                         "engine_mean_net_ret": en["mean_net_ret"],
                         "engine_win_rate": en["win_rate"], "engine_p_value": en["p_value"]}
        cmp_ = pd.DataFrame(rows)
        cmp_.to_csv(out / f"addA_compare_{r}.csv")
        print(f"\n-- {r}: {len(short)} common OOS signals --")
        print(cmp_.to_string(float_format=F))
        b30, b15 = cmp_.loc["BSS"].iloc[0], cmp_.loc["BSS"].iloc[1]
        verdict.append({"hypothesis": "A1 15Y BSS > 30Y BSS", "run": r,
                        "pass": bool(b15 > b30), "value": b15 - b30})
        verdict.append({"hypothesis": "A1 15Y passes H3a", "run": r,
                        "pass": bool(b15 > 0), "value": b15})
    print("\n-- C2 coverage over the last 15 years only --")
    for r in runs:
        fc = data[r][1]
        ir = rl.interval_reliability(fc[pd.to_datetime(fc["date"]) >= aa["eval_start"]],
                                     rc["mode"], rc["n_bins"], rc["crash"])
        print(f"  {r:<18s} coverage {ir['coverage']:.4f}  cond_spread {ir['cond_spread']:.4f}"
              f"  width {ir['mean_width']:.4f}")

    # ---------------- phase 16: comparison ----------------
    cols = ["sharpe", "ann_return", "max_drawdown", "n_trades", "win_rate"]
    comp = pd.concat({r: data[r][4].loc[["A0_zscore", "A3_cp_aci", "A5_racspt"], cols]
                      for r in runs}, names=["run", "strategy"])
    comp.to_csv(out / "phase16_strategies.csv")
    print("\n===== PHASE 16: walk-forward strategies per variant =====")
    print(comp.to_string(float_format=F))
    v = pd.DataFrame(verdict); v.to_csv(out / "verdict.csv", index=False)
    print("\n===== PRE-REGISTERED VERDICT =====")
    print(v.to_string(index=False, float_format=F))
    for h in ["H1", "H3", "H4", "A1"]:
        s = v[v["hypothesis"].str.startswith(h)]
        print(f"  {h}: {'PASS' if s['pass'].all() else 'FAIL'}  "
              f"({int(s['pass'].sum())}/{len(s)} checks)")
    # H2 (prereg): some forecaster must pass on us_30y AND on its 56-name replication.
    # Only ols_z (us_30y_vn) has a replication run here (us_30y_pit_vn); another
    # forecaster passing on us_30y alone triggers the Vbp replication, not a PASS.
    h2 = v[v["hypothesis"] == "H2 forecast skill"].set_index("run")["pass"]
    ok = bool(h2.get("us_30y_vn", False) and h2.get("us_30y_pit_vn", False))
    others = [r for r in rc["forecaster_runs"] if r != "us_30y_vn" and h2.get(r, False)]
    print(f"  H2: {'PASS' if ok else 'FAIL'} (ols_z on both universes)"
          + (f"; needs replication on 56 names: {others}" if others else ""))


if __name__ == "__main__":
    main()
