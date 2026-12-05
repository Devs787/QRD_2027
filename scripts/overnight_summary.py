#!/usr/bin/env python
"""Read back everything the overnight batch produced, in one command.

    python scripts/overnight_summary.py

Prints: what finished, the cross-market replication of RQ0, calibration C1/C2/C3 per
market, the strategy ladders, and the RQ4 sensitivity tables.
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from racspt.config import load_config  # noqa: E402
from racspt.metrics import placebo_percentile, selection_metrics  # noqa: E402

warnings.filterwarnings("ignore")
pd.set_option("display.width", 200)

MARKETS = ["india", "us", "ftse", "tsx", "dax", "asx"]
FMT = lambda x: f"{x:.4f}"  # noqa: E731


def section(title: str) -> None:
    print(f"\n{'=' * 100}\n{title}\n{'=' * 100}")


def main() -> int:
    prog = Path("logs/overnight/_progress.txt")
    section("PROGRESS")
    print(prog.read_text().strip() if prog.exists() else "no progress file found")

    # ---------------------------------------------------------------- RQ0 replication
    section("RQ0: accepted vs rejected, replicated across markets")
    rows, pooled = [], []
    for m in MARKETS:
        f = Path("results") / m / "events.csv"
        if not f.exists():
            continue
        ev = pd.read_csv(f)
        ev = ev[(ev["strategy"] == "A3_cp_aci") & ev["gate_ruled"]]
        if not len(ev):
            continue
        cfg = load_config(f"configs/{m}.yaml")
        s = selection_metrics(ev, n_boot=10_000, seed=cfg.seed)
        pooled.append(ev)
        summ = pd.read_csv(Path("results") / m / "summary.csv").set_index("strategy")
        pf = Path("results") / m / "placebo.csv"
        plc = pd.read_csv(pf)["sharpe"].to_numpy() if pf.exists() else np.array([])
        rows.append({
            "market": m, "events": int(s["n_events"]), "accept%": 100 * s["acceptance_rate"],
            "accepted": s["mean_accepted"], "rejected": s["mean_rejected"],
            "difference": s["mean_difference"], "ci_low": s["diff_ci_low"],
            "ci_high": s["diff_ci_high"], "p": s["mannwhitney_p"],
            "A0_sharpe": summ.loc["A0_zscore", "sharpe"] if "A0_zscore" in summ.index else np.nan,
            "A3_sharpe": summ.loc["A3_cp_aci", "sharpe"] if "A3_cp_aci" in summ.index else np.nan,
            "placebo_pct": placebo_percentile(
                summ.loc["A3_cp_aci", "sharpe"], plc) if len(plc) else np.nan,
        })
    if rows:
        df = pd.DataFrame(rows)
        print(df.to_string(index=False, float_format=FMT))
        allev = pd.concat(pooled, ignore_index=True)
        ps = selection_metrics(allev, n_boot=10_000, seed=42)
        print(f"\nPOOLED over {len(rows)} markets: {int(ps['n_events'])} events, "
              f"difference {ps['mean_difference']:+.6f}, "
              f"95% CI [{ps['diff_ci_low']:+.6f}, {ps['diff_ci_high']:+.6f}], "
              f"p = {ps['mannwhitney_p']:.4f}")
        n_pos = int((df["difference"] > 0).sum())
        print(f"markets with a POSITIVE difference: {n_pos}/{len(df)}")
        print(f"markets where A3 beats the placebo median: "
              f"{int((df['placebo_pct'] > 50).sum())}/{df['placebo_pct'].notna().sum()}")

    # ------------------------------------------------------------------- calibration
    section("RQ1 / RQ3: calibration, C1 vs C2 vs C3 (nominal 0.90)")
    blocks = []
    for m in MARKETS:
        f = Path("results") / m / "coverage.csv"
        if not f.exists():
            continue
        c = pd.read_csv(f)
        c = c[c["slice"].isin(["overall", "post_switch_20d"])].copy()
        c.insert(0, "market", m)
        blocks.append(c)
    if blocks:
        cov = pd.concat(blocks, ignore_index=True)
        piv = cov.pivot_table(index="market", columns=["slice", "variant"],
                              values="coverage_error")
        print(piv.to_string(float_format=FMT))

    # ----------------------------------------------------------------------- ladders
    section("Strategy ladders (Sharpe)")
    lad = {}
    for m in MARKETS:
        f = Path("results") / m / "summary.csv"
        if f.exists():
            s = pd.read_csv(f).set_index("strategy")
            lad[m] = s["sharpe"]
    if lad:
        print(pd.DataFrame(lad).to_string(float_format=FMT))
        print("\ntrade counts:")
        tc = {}
        for m in MARKETS:
            f = Path("results") / m / "summary.csv"
            if f.exists():
                tc[m] = pd.read_csv(f).set_index("strategy")["n_trades"]
        print(pd.DataFrame(tc).to_string(float_format=lambda x: f"{x:.0f}"))

    # -------------------------------------------------------------------- sensitivity
    section("RQ4 sensitivity")
    for m in ("india", "us"):
        f = Path("results/sensitivity") / m / "sensitivity.csv"
        if not f.exists():
            print(f"{m}: not present")
            continue
        d = pd.read_csv(f)
        show = [c for c in ("label", "sharpe_A0_zscore", "sharpe_A3_cp_aci", "accept_rate",
                            "rq0_difference", "rq0_p", "cov_err_C2", "cov_err_C3",
                            "postswitch_err_C3") if c in d]
        print(f"\n######## {m} ########")
        for dim in d["dimension"].unique():
            print(f"\n[{dim}]")
            print(d[d["dimension"] == dim][show].to_string(index=False, float_format=FMT))

    section("HEALTH")
    for name in ("pytest", "foundation"):
        f = Path("logs/overnight") / f"{name}.log"
        print(f"{name}: {f.read_text().strip().splitlines()[-1] if f.exists() else 'not run'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
