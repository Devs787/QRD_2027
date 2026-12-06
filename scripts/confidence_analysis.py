"""Phases 6-9: confidence vs trading outcome, crash behaviour, calibration, P(profit).

    python scripts/confidence_analysis.py --results results/us_30y results/us_30y_pit

Reads finished walk-forward folders only; writes <folder>/confidence/phase*.csv.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from racspt import confidence_analysis as ca  # noqa: E402
from racspt.data import load_panel  # noqa: E402

F = lambda x: f"{x:.4f}"  # noqa: E731


def show(title: str, df: pd.DataFrame) -> None:
    print(f"\n-- {title} --")
    print(df.to_string(index=False, float_format=F))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", nargs="+", required=True)
    ap.add_argument("--config", default="configs/history_audit.yaml")
    a = ap.parse_args()
    cc = yaml.safe_load(Path(a.config).read_text())["confidence_analysis"]
    pop = cc["pop"]
    pd.set_option("display.width", 220)

    for d in map(Path, a.results):
        run = yaml.safe_load((d / "config.yaml").read_text())
        out = d / "confidence"; out.mkdir(exist_ok=True)
        ev = pd.read_csv(d / "events.csv")
        fc = pd.read_csv(d / "forecasts.csv")
        win = pd.read_csv(d / "windows.csv")
        sig = ca.signal_table(ev, fc, cc["strategy"], cc["mode"])
        print(f"\n################ {d}: {len(sig)} gate-ruled signals ################")

        # Phase 6
        g = ca.gate_investigation(sig, cc["n_bins"])
        print("\n======== PHASE 6: confidence gate vs after-cost outcome ========")
        for k, t in g.items():
            t.to_csv(out / f"phase6_{k}.csv", index=False)
            show(k, t)

        # Phase 7
        idx_path = run["data"]["cache"].replace(".csv", "_index.csv")
        index = load_panel(idx_path).iloc[:, 0]
        cr = ca.crash_profile(fc, index, cc["mode"], *cc["crash_window"], cc["vol_window"])
        cr.to_csv(out / "phase7_crash_weekly.csv")
        print("\n======== PHASE 7: crash window, weekly (C2 ACI) ========")
        print(cr.to_string(float_format=F))

        # Phase 8
        print("\n======== PHASE 8: interval calibration ========")
        for mode in ("split", "aci", "regime_aci"):
            r = ca.interval_reliability(fc, mode, cc["n_bins"], cc["scale_grid"])
            for k, t in r.items():
                t.to_csv(out / f"phase8_{mode}_{k}.csv", index=False)
            show(f"{mode}: coverage by interval-width quintile", r["by_width"])
            show(f"{mode}: coverage when interval is scaled by k", r["scaled"])

        # Phase 9
        embargo = int(run["trade"]["max_hold"]) + int(pop["embargo_extra_bdays"])
        pred = ca.walk_forward_pop(sig, win, embargo, pop["min_train"], pop["C"],
                                   int(run["seed"]), pop["calibrations"], pop["cv_splits"])
        pred.to_csv(out / "phase9_pop_predictions.csv", index=False)
        print(f"\n======== PHASE 9: P(net profit), walk-forward, embargo {embargo} bdays "
              f"========")
        if pred.empty:
            print("no window had enough closed training signals")
            continue
        print(f"out-of-sample signals scored: {len(pred)} in {pred['window'].nunique()} "
              f"windows (first {pred['date'].min().date()})")
        cols = [f"p_{c}" for c in pop["calibrations"]]
        s = ca.pop_scores(pred, cols, cc["n_bins"], pop["threshold"])
        for k, t in s.items():
            t.to_csv(out / f"phase9_{k}.csv", index=False)
            show(k, t)
        dec = ca.decisions(pred, cols[-1], pop["threshold"])
        dec.to_csv(out / "phase9_decisions.csv", index=False)
        show(f"last 10 signals: decision from {cols[-1]}", dec.tail(10))


if __name__ == "__main__":
    main()
