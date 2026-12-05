#!/usr/bin/env python
"""M5: the RQ0 GO / NO-GO gate (spec Section 10, M5) -- the project's primary decision.

Prints, per market and pooled: the number of z-signal events, A3's acceptance rate, the
accepted vs rejected mean/median counterfactual net return with a bootstrap CI, the
Mann-Whitney p-value, A3's percentile within the placebo Sharpe distribution, and C2
coverage.

Verdict rules, exactly as spec Section 10 states them:

* **GO**    -- accepted-minus-rejected mean positive in BOTH markets AND the pooled CI
               excludes zero AND A3 is above the placebo median.
* **WEAK**  -- positive but the CI includes zero (and still above the placebo).
* **NO-GO** -- accepted ~ rejected, or A3 <= placebo.

The comparison is between two sets of **counterfactual** returns, both simulated at
w = 1 under identical exit rules. The only difference between an accepted and a rejected
event is the gate's decision, which is what makes this a test of selection skill rather
than of position sizing or of simply trading less.

Usage:
    python scripts/selection_gate.py --markets india us
"""

from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from racspt.config import load_config  # noqa: E402
from racspt.metrics import gate_verdict, placebo_percentile, selection_metrics  # noqa: E402

warnings.filterwarnings("ignore")


def load(market: str):
    d = Path("results") / market
    if not (d / "events.csv").exists():
        return None
    events = pd.read_csv(d / "events.csv")
    summary = pd.read_csv(d / "summary.csv").set_index("strategy")
    placebo = (pd.read_csv(d / "placebo.csv")["sharpe"].to_numpy()
               if (d / "placebo.csv").exists() else np.array([]))
    coverage = (pd.read_csv(d / "coverage.csv")
                if (d / "coverage.csv").exists() else pd.DataFrame())
    return events, summary, placebo, coverage


def report(name: str, events: pd.DataFrame, cfg, n_boot: int) -> dict:
    ev = events[(events["strategy"] == "A3_cp_aci") & events["gate_ruled"]]
    m = selection_metrics(ev, n_boot=n_boot, seed=cfg.seed, cluster_col="cluster")
    print(f"\n{'=' * 72}\n{name.upper()}\n{'=' * 72}")
    print(f"  z-signal events (gate ruled) : {int(m['n_events'])}")
    print(f"  accepted                     : {int(m['n_accepted'])} "
          f"({m['acceptance_rate'] * 100:.1f}%)")
    print(f"  rejected                     : {int(m['n_rejected'])} "
          f"({m['rejection_rate'] * 100:.1f}%)")
    print(f"\n  counterfactual net return (w = 1, identical exits)")
    print(f"    accepted  mean {m['mean_accepted']:+.5f}   median {m['median_accepted']:+.5f}"
          f"   win {m['win_rate_accepted'] * 100:.1f}%")
    print(f"    rejected  mean {m['mean_rejected']:+.5f}   median {m['median_rejected']:+.5f}"
          f"   win {m['win_rate_rejected'] * 100:.1f}%")
    print(f"    difference     {m['mean_difference']:+.5f}")
    print(f"    95% bootstrap CI [{m['diff_ci_low']:+.5f}, {m['diff_ci_high']:+.5f}]"
          f"   excludes zero: {'YES' if m['diff_ci_excludes_zero'] else 'no'}")
    print(f"    Mann-Whitney U p = {m['mannwhitney_p']:.4f}")
    if "diff_ci_cluster_low" in m:
        lo, hi = m["diff_ci_cluster_low"], m["diff_ci_cluster_high"]
        print(f"    robustness: window-cluster bootstrap CI [{lo:+.5f}, {hi:+.5f}]  "
              f"({int(m['n_clusters'])} windows; trades in a window are not independent)")
    return m


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--markets", nargs="+", default=["india", "us"])
    ap.add_argument("--n-boot", type=int, default=10_000)
    args = ap.parse_args()

    per_market, pooled_events, placebos = {}, [], {}
    for mk in args.markets:
        got = load(mk)
        if got is None:
            print(f"{mk}: no results; run scripts/run_walkforward.py first")
            continue
        events, summary, placebo, coverage = got
        # One cluster per market:window, so pooled India W03 and US W03 stay distinct.
        events = events.assign(cluster=mk + ":" + events["window"].astype(str))
        cfg = load_config(f"configs/{mk}.yaml")
        m = report(mk, events, cfg, args.n_boot)
        per_market[mk] = m
        pooled_events.append(events[(events["strategy"] == "A3_cp_aci")
                                    & events["gate_ruled"]])
        placebos[mk] = placebo

        if len(placebo):
            a3 = summary.loc["A3_cp_aci", "sharpe"]
            a0 = summary.loc["A0_zscore", "sharpe"]
            pct = placebo_percentile(a3, placebo)
            per_market[mk]["placebo_pct"] = pct
            per_market[mk]["a3_sharpe"] = a3
            print(f"\n  A0 Sharpe {a0:+.4f}   A3 Sharpe {a3:+.4f}")
            print(f"  placebo ({len(placebo)} seeds): median {np.median(placebo):+.4f} "
                  f"[{np.quantile(placebo, 0.05):+.4f}, {np.quantile(placebo, 0.95):+.4f}]")
            print(f"  A3 percentile within the placebo distribution: {pct:.1f}"
                  f"   {'ABOVE' if pct > 50 else 'at or below'} the placebo median")
        # Select the C2 row by name: coverage.csv lists C1 first, so iloc[0] was C1.
        c2 = (coverage[(coverage["variant"] == "C2_aci") & (coverage["slice"] == "overall")]
              if len(coverage) else coverage)
        if len(c2):
            c = c2.iloc[0]
            print(f"\n  C2 coverage: PICP {c['picp']:.4f} "
                  f"(nominal {1 - cfg.conformal.alpha:.2f}, error {c['coverage_error']:+.4f})"
                  f"   MPIW {c['mpiw']:.4f}")

    if not per_market:
        return 2

    # ---- pooled -------------------------------------------------------------------
    cfg = load_config(f"configs/{args.markets[0]}.yaml")
    pooled = pd.concat(pooled_events, ignore_index=True)
    pm = report("pooled", pd.concat([pooled.assign(strategy="A3_cp_aci")]), cfg, args.n_boot)

    # ---- verdict ------------------------------------------------------------------
    diffs = {k: v["mean_difference"] for k, v in per_market.items()}
    pooled_excludes = bool(pm["diff_ci_excludes_zero"])
    above_placebo = all(v.get("placebo_pct", 0.0) > 50.0 for v in per_market.values())

    print(f"\n{'=' * 72}\nVERDICT (spec Section 10, M5)\n{'=' * 72}")
    for k, d in diffs.items():
        print(f"  {k:8s} accepted - rejected = {d:+.5f}  "
              f"({'positive' if d > 0 else 'NOT positive'})")
    print(f"  pooled CI excludes zero          : {'YES' if pooled_excludes else 'no'}")
    print(f"  A3 above the placebo median      : {'YES' if above_placebo else 'no'}")

    explain = {
        "GO": "GO -- the gate selects. Continue to M6.",
        "WEAK": ("WEAK -- positive but the CI includes zero. Continue, and lead the "
                 "paper with calibration (RQ1/RQ3) and drawdown at matched volatility."),
        "NO-GO": ("NO-GO -- the gate adds nothing. Switch to a calibration-study "
                  "framing, or revisit the forecaster and features."),
    }
    verdict = explain[gate_verdict(list(diffs.values()), pooled_excludes, above_placebo)]
    print(f"\n  >>> {verdict}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
