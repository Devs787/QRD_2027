"""Confidence values from finished walk-forward folders (exploratory, 30-year branch).

    python scripts/confidence_report.py --results results/us_30y results/us_30y_pit

Prints and writes, per folder: coverage by period and by regime for C1 (split),
C2 (ACI) and C3 (regime ACI); the latest interval per pair; and gate selection value.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from racspt import confidence as cf  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", nargs="+", required=True)
    ap.add_argument("--config", default="configs/history_audit.yaml")
    a = ap.parse_args()
    rc = yaml.safe_load(Path(a.config).read_text())["confidence_report"]
    pd.set_option("display.width", 200)
    f = lambda x: f"{x:.4f}"  # noqa: E731

    for d in map(Path, a.results):
        run_cfg = yaml.safe_load((d / "config.yaml").read_text())
        alpha = run_cfg["conformal"]["alpha"]
        fc = pd.read_csv(d / "forecasts.csv")
        ev = pd.read_csv(d / "events.csv")
        out = d / "confidence"; out.mkdir(exist_ok=True)

        per = cf.coverage_by_period(fc, rc["periods"], alpha)
        reg = cf.coverage_by_regime(fc, alpha)
        lat = cf.latest_intervals(fc, "aci")
        sel = cf.selection_value(ev, rc["gate_strategy"])
        per.to_csv(out / "coverage_by_period.csv", index=False)
        reg.to_csv(out / "coverage_by_regime.csv", index=False)
        lat.to_csv(out / "latest_intervals_aci.csv", index=False)
        sel.to_csv(out / "selection_value.csv", header=["value"])

        print(f"\n################ {d}  (nominal coverage {1 - alpha:.2f}) ################")
        print("\n-- coverage by period (only matured forecasts) --")
        print(per.pivot(index="period", columns="mode", values="coverage")
              .reindex(list(rc["periods"])).to_string(float_format=f))
        print("\n-- mean interval width by period --")
        print(per.pivot(index="period", columns="mode", values="mean_width")
              .reindex(list(rc["periods"])).to_string(float_format=f))
        print("\n-- by regime --")
        print(reg.to_string(index=False, float_format=f))
        print(f"\n-- gate selection value ({rc['gate_strategy']}) --")
        print(sel.to_string(float_format=f))
        print("\n-- latest C2 (ACI) intervals, 10 most recent pairs --")
        print(lat.head(10).to_string(index=False, float_format=f))
        print(f"\nwrote {out}/")


if __name__ == "__main__":
    main()
