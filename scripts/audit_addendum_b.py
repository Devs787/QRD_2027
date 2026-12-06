"""Steps 1 + 7: independent audit of Addendum B and the Regime-ACI confidence values.

    python scripts/audit_addendum_b.py

Writes results/research_30y/addendum_b/audit.csv and prints every check. Exit code 1 if
any check fails.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from racspt import audit_b as au  # noqa: E402


def main() -> int:
    allc = yaml.safe_load(Path("configs/history_audit.yaml").read_text())
    rc, bc = allc["reliability"], allc["addendum_b"]
    out = Path("results/research_30y/addendum_b")
    saved = pd.read_csv(out / "verdict.csv")
    rows, recomputed = [], []
    for r in bc["runs"]:
        d = Path("results") / r
        cfg = yaml.safe_load((d / "config.yaml").read_text())
        ev = pd.read_csv(d / "events.csv")
        fc = pd.read_csv(d / "forecasts.csv")
        win = pd.read_csv(d / "windows.csv")
        cal = au.trading_calendar(fc)
        rt = 2 * cfg["trade"]["c_leg"] + cfg["trade"]["c_slip"]
        emb = int(cfg["trade"]["max_hold"]) + int(rc["profit"]["embargo_extra_bdays"])
        for lab in bc["labels"]:
            pred = pd.read_csv(out / f"pred_{lab}_{r}.csv")
            tag = f"{r} {lab}"
            for x in (au.audit_duplicates(pred, tag)
                      + au.audit_labels(pred, ev, bc["strategy"], lab, rt)
                      + au.audit_embargo(pred, ev, win, bc["strategy"], emb, cal)
                      + au.audit_decisions(pred)):
                rows.append({"run": r, "label": lab, **x})
            v = au.recompute_b_verdict(pred, rc["n_bins"], rc["h4_p_max"])
            recomputed.append({"run": r, "label": lab, **v})
            for b in ("B1", "B2"):
                sv = saved[(saved["hypothesis"] == f"{b} {lab}") & (saved["run"] == r)]
                rows.append({"run": r, "label": lab,
                             "check": f"{b} verdict recomputed == saved",
                             "ok": bool(sv["pass"].iloc[0] == v[b]),
                             "detail": f"saved {bool(sv['pass'].iloc[0])}, recomputed {v[b]}"})
        conf = pd.read_csv(out / f"confidence_all_signals_{r}.csv")
        rows += [{"run": r, "label": "regime_aci_confidence", **x} for x in
                 au.audit_duplicates(conf, f"{r} confidence")
                 + au.audit_regime_confidence(conf, fc, ev, bc["strategy"],
                                              int(cfg["features"]["horizon"]),
                                              sample=300, seed=int(cfg["seed"]))]
    a = pd.DataFrame(rows)
    a.to_csv(out / "audit.csv", index=False)
    rv = pd.DataFrame(recomputed)
    rv.to_csv(out / "audit_recomputed_verdict.csv", index=False)
    pd.set_option("display.width", 220, "display.max_colwidth", 80)
    print(a.to_string(index=False))
    print("\n-- B1/B2 recomputed independently --")
    print(rv.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    n_bad = int((~a["ok"]).sum())
    print(f"\n{len(a) - n_bad}/{len(a)} checks passed")
    return 1 if n_bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
