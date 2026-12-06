"""Addendum B: P(label) for L1 (meaningful profit) and L2 (convergence) on A5 signals,
with Regime-ACI (C3) confidence values per signal.

    python scripts/label_study.py

Writes results/research_30y/addendum_b/. Pre-registration: docs/research_30y/
PREREG_phases10-16.md, Addendum B.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from racspt import reliability as rl  # noqa: E402

F = lambda x: f"{x:.4f}"  # noqa: E731


def main() -> None:
    allc = yaml.safe_load(Path("configs/history_audit.yaml").read_text())
    rc, pc, bc = allc["reliability"], allc["reliability"]["profit"], allc["addendum_b"]
    out = Path("results/research_30y/addendum_b"); out.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 240)
    verdict = []
    for r in bc["runs"]:
        d = Path("results") / r
        cfg = yaml.safe_load((d / "config.yaml").read_text())
        fc, ev = pd.read_csv(d / "forecasts.csv"), pd.read_csv(d / "events.csv")
        win = pd.read_csv(d / "windows.csv")
        h = int(cfg["features"]["horizon"])
        sig = rl.build_signals(ev, fc, rl.pair_stats(Path("results/pairs") / r),
                               bc["strategy"], bc["mode"], h)
        rt_cost = 2 * cfg["trade"]["c_leg"] + cfg["trade"]["c_slip"]
        labels = {"L1_meaningful_profit": sig["counterfactual_net_return"] > rt_cost,
                  "L2_convergence": sig["counterfactual_exit"] == "convergence"}
        emb = int(cfg["trade"]["max_hold"]) + int(pc["embargo_extra_bdays"])
        conf = sig[["date", "pair", "side", "regime", "y_hat", "lower", "upper", "alpha_t",
                    "counterfactual_net_return"]].join(
            rl.past_regime_coverage(fc, sig, bc["mode"], h))
        print(f"\n######## {r}: {len(sig)} A5 signals, round-trip cost {rt_cost}")
        for lab in bc["labels"]:
            s2 = sig.copy()
            s2["win"] = labels[lab].to_numpy()
            pred = rl.walk_forward_profit(s2, win, emb, pc, int(cfg["seed"]))
            dd = rl.decide_vs_base(pred, pc["eret_min"])
            dd.to_csv(out / f"pred_{lab}_{r}.csv", index=False)
            sc = rl.profit_scores(pred, rc["n_bins"])
            sc.to_csv(out / f"scores_{lab}_{r}.csv", index=False)
            dt = rl.decision_table(dd, pc["p_min"])
            dt = dt[dt["rule"] != f"P_primary>{pc['p_min']} only"]
            dt.to_csv(out / f"decisions_{lab}_{r}.csv", index=False)
            print(f"\n== {lab}: label base rate {s2['win'].mean():.3f}, "
                  f"{len(pred)} OOS signals ==")
            print(sc.to_string(index=False, float_format=F))
            print(dt.to_string(index=False, float_format=F))
            prim = sc.set_index("model").loc["p_primary"]
            e, al = dt.iloc[0], dt.set_index("rule").loc["all signals"]
            verdict += [
                {"hypothesis": f"B1 {lab}", "run": r,
                 "pass": bool(prim["bss"] > 0 and prim["win_top_q"] > prim["win_bottom_q"]),
                 "bss": prim["bss"], "top_minus_bottom": prim["win_top_q"] - prim["win_bottom_q"]},
                {"hypothesis": f"B2 {lab}", "run": r,
                 "pass": bool(e["mean_net_ret"] > 0 and e["p_value"] < rc["h4_p_max"]
                              and e["mean_net_ret"] > al["mean_net_ret"]),
                 "mean_net_ret": e["mean_net_ret"], "p_value": e["p_value"], "n": e["n"]}]
            key = dd.set_index(["date", "pair"])
            conf = conf.join(key[["p_primary", "base_rate", "decision"]].rename(columns={
                "p_primary": f"p_{lab}", "base_rate": f"base_{lab}",
                "decision": f"decision_{lab}"}), on=["date", "pair"])
            if "e_ret" not in conf:
                conf = conf.join(key[["e_ret"]], on=["date", "pair"])
        conf.to_csv(out / f"confidence_all_signals_{r}.csv", index=False)
    v = pd.DataFrame(verdict); v.to_csv(out / "verdict.csv", index=False)
    print("\n===== ADDENDUM B VERDICT (must pass on both runs) =====")
    print(v.to_string(index=False, float_format=F))
    for lab in bc["labels"]:
        for b in ("B1", "B2"):
            s = v[v["hypothesis"] == f"{b} {lab}"]
            print(f"  {b} {lab}: {'PASS' if s['pass'].all() else 'FAIL'}")


if __name__ == "__main__":
    main()
