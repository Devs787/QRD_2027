"""Step 5: cost-sensitivity comparison, frozen baseline vs explicit-cost scenarios.

    python scripts/cost_sensitivity.py

Reads results/<universe>/ (frozen, read-only) and <out_dir>/<universe>_<scenario>/
(produced by run_walkforward.py --out). Writes to <out_dir>/: assumptions.csv,
cost_sensitivity.csv, cost_audit.csv. Exit code 1 if any audit check fails.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from racspt import cost_sensitivity as cs  # noqa: E402
from racspt.config import load_config  # noqa: E402


def main() -> int:
    allc = yaml.safe_load(Path("configs/history_audit.yaml").read_text())
    sc = allc["step5_costs"]
    seed = load_config(f"configs/{sc['universes'][0]}.yaml").seed
    out = Path(sc["out_dir"])
    tables, audit, assum = [], [], []
    for u in sc["universes"]:
        runs = [("frozen", Path("results") / u, Path(f"configs/{u}.yaml"))]
        runs += [(s, out / f"{u}_{s}", out / f"{u}_{s}" / "config.yaml")
                 for s in sc["scenarios"]]
        for scen, d, cpath in runs:
            cfg = load_config(str(cpath))
            run = cs.load_run(d)
            tables.append(cs.strategy_table(run, u, scen, sc["n_boot"], seed))
            for r in cs.audit_costs(run, cfg, run["returns"].index):
                audit.append({"universe": u, "scenario": scen, **r})
            if u == sc["universes"][0]:
                assum.append(cs.assumptions(cfg, scen))
    tab = pd.concat(tables, ignore_index=True)
    aud = pd.DataFrame(audit)
    pd.DataFrame(assum).to_csv(out / "assumptions.csv", index=False)
    tab.to_csv(out / "cost_sensitivity.csv", index=False)
    aud.to_csv(out / "cost_audit.csv", index=False)

    pd.set_option("display.width", 200)
    print("=== assumptions (bp of traded notional) ===")
    print(pd.DataFrame(assum).drop(columns="note").to_string(index=False))
    f = lambda x: f"{x:.4f}"  # noqa: E731
    for u in sc["universes"]:
        t = tab[tab["universe"] == u]
        print(f"\n=== {u}: strategy performance by cost scenario ===")
        piv = t[t["strategy"] != "ALL_SIGNALS_cf"].pivot_table(
            index="strategy", columns="scenario", values=["sharpe", "ann_return", "max_drawdown"],
            sort=False)
        print(piv.to_string(float_format=f))
        g = t[t["strategy"].isin(cs.GATED + ("ALL_SIGNALS_cf", "A0_zscore"))]
        print(g[["scenario", "strategy", "n_trades", "win_rate", "avg_trade_return",
                 "profit_factor", "trade_p_gt0", "placebo_pct", "sel_diff", "sel_ci_low",
                 "sel_ci_high"]].to_string(index=False, float_format=f))
    print("\n=== cost audit ===")
    print(aud.to_string(index=False))
    return 0 if aud["ok"].all() else 1


if __name__ == "__main__":
    sys.exit(main())
