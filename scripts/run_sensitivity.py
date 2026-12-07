#!/usr/bin/env python
"""M7: the RQ4 sensitivity grid (spec Section 2, RQ4; Section 10, M7).

Sweeps one dimension at a time around the headline configuration and reports what moves.

**The headline configuration does not change, whatever the sweep shows** (spec M7's
acceptance criterion). This script exists to bound how much each judgement call matters,
not to choose one. Several of the dimensions swept here are parameters this project
already moved -- `alpha_gate`, the forecaster, the sticky prior, the horizon -- so the
sweep is also the honest accounting for those decisions: it converts hidden researcher
degrees of freedom into visible, reported ones.

Pair selection is reused across every variant. Pairs depend only on the formation window
and the `pairs:` block, none of which is swept, so re-running Engle-Granger per variant
would cost hours and change nothing.

Usage:
    python scripts/run_sensitivity.py --config configs/india.yaml
    python scripts/run_sensitivity.py --config configs/india.yaml --only horizon alpha_gate
"""

from __future__ import annotations

import argparse
import dataclasses
import logging
import sys
import time
import warnings
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from racspt.config import Config, load_config  # noqa: E402
from racspt.data import load_market  # noqa: E402
from racspt.metrics import (  # noqa: E402
    calibration_metrics,
    forecast_skill,
    performance_metrics,
    placebo_percentile,
    post_switch_coverage,
    selection_metrics,
)
from racspt.walkforward import load_pair_tables, make_windows, run_walkforward  # noqa: E402

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.ERROR, format="%(levelname)s %(message)s")


def variants(base: Config) -> List[Tuple[str, str, Any, Config]]:
    """Build the grid: ``(dimension, label, value, config)`` per arm.

    ``dataclasses.replace`` is how a frozen config is varied: it returns a NEW config
    with one field changed, so the base object can never be mutated by accident and each
    arm is provably identical to the headline except in the swept dimension.
    """
    out: List[Tuple[str, str, Any, Config]] = []

    def add(dim: str, value: Any, cfg: Config) -> None:
        out.append((dim, f"{dim}={value}", value, cfg))

    # --- forecast horizon (and max_hold with it: spec 5.9 ties them) ----------------
    for h in (1, 5, 10, 21):
        add("horizon", h, dataclasses.replace(
            base,
            features=dataclasses.replace(base.features, horizon=h),
            trade=dataclasses.replace(base.trade, max_hold=max(h, base.trade.max_hold)
                                      if h < base.trade.max_hold else h),
        ))

    # --- the gate's decision level --------------------------------------------------
    for a in (0.10, 0.30, 0.50, 0.70):
        add("alpha_gate", a, dataclasses.replace(
            base, conformal=dataclasses.replace(base.conformal, alpha_gate=a)))

    # --- transaction costs ----------------------------------------------------------
    for mult in (0.5, 1.0, 2.0, 3.0):
        add("cost_multiple", mult, dataclasses.replace(
            base, trade=dataclasses.replace(
                base.trade, c_leg=base.trade.c_leg * mult, c_slip=base.trade.c_slip * mult)))

    # --- calibration window (spec RQ4: 63/126/252) ------------------------------------
    # Only the rolling set changes: the forecaster and the 126-row formation block are
    # identical across arms (see forecast.make_train_split). 252 starts with the 126
    # block residuals and grows as trading residuals mature (never full in a window).
    for n in (63, 126, 252):
        add("cal_window", n, dataclasses.replace(
            base, conformal=dataclasses.replace(base.conformal, cal_window=n)))

    # --- ACI learning rate ----------------------------------------------------------
    for g in (0.005, 0.01, 0.05):
        add("gamma", g, dataclasses.replace(
            base, conformal=dataclasses.replace(base.conformal, gamma=g)))

    # --- entry threshold ------------------------------------------------------------
    for z in (1.5, 2.0, 2.5):
        add("z_entry", z, dataclasses.replace(
            base, trade=dataclasses.replace(base.trade, z_entry=z)))

    # --- exit threshold and time stop (added for the reviewer audit, 2026-12-07) -------
    for z in (0.0, 0.5, 1.0):
        add("z_exit", z, dataclasses.replace(
            base, trade=dataclasses.replace(base.trade, z_exit=z)))
    for mh in (5, 10, 20):
        add("max_hold", mh, dataclasses.replace(
            base, trade=dataclasses.replace(base.trade, max_hold=mh)))

    # --- forecaster -----------------------------------------------------------------
    for mt, shrink in (("ols_z", True), ("ols_z", False), ("rf", False), ("ridge", False)):
        add("model", f"{mt}{'+shrink' if shrink else ''}", dataclasses.replace(
            base, model=dataclasses.replace(base.model, type=mt, shrink=shrink)))

    # --- HMM stickiness (0 reproduces spec 5.6's uniform prior) ---------------------
    for sp in (0.0, 100.0):
        add("sticky_prior", sp, dataclasses.replace(
            base, regime=dataclasses.replace(base.regime, sticky_prior=sp)))

    return out


def headline_metrics(cfg: Config, res: Dict[str, Any]) -> Dict[str, float]:
    """The handful of numbers each arm is judged on."""
    row: Dict[str, float] = {}
    returns, events = res["returns"], res["events"]

    for key in ("A0_zscore", "A3_cp_aci", "A5_racspt"):
        if key in returns:
            m = performance_metrics(returns[key].dropna())
            row[f"sharpe_{key}"] = m["sharpe"]
            row[f"maxdd_{key}"] = m["max_drawdown"]
            row[f"ddvm_{key}"] = m["max_drawdown_volmatched"]

    if len(events):
        ev = events[(events["strategy"] == "A3_cp_aci") & events["gate_ruled"]]
        ev = ev.assign(cluster=ev["window"].astype(str))
        s = selection_metrics(ev, n_boot=2000, seed=cfg.seed, cluster_col="cluster")
        row.update({
            "n_events": s.get("n_events", np.nan),
            "accept_rate": s.get("acceptance_rate", np.nan),
            "mean_accepted": s.get("mean_accepted", np.nan),
            "mean_rejected": s.get("mean_rejected", np.nan),
            "rq0_ci_cluster_low": s.get("diff_ci_cluster_low", np.nan),
            "rq0_ci_cluster_high": s.get("diff_ci_cluster_high", np.nan),
            "rq0_difference": s.get("mean_difference", np.nan),
            "rq0_ci_low": s.get("diff_ci_low", np.nan),
            "rq0_ci_high": s.get("diff_ci_high", np.nan),
            "rq0_p": s.get("mannwhitney_p", np.nan),
        })

    fc = res["forecasts"]
    if len(fc) and "mode" in fc:
        for mode, tag in (("split", "C1"), ("aci", "C2"), ("regime_aci", "C3")):
            sub = fc[fc["mode"] == mode]
            if not len(sub):
                continue
            c = calibration_metrics(sub, alpha=cfg.conformal.alpha)
            if len(c):
                row[f"picp_{tag}"] = float(c["picp"].iloc[0])
                row[f"cov_err_{tag}"] = float(c["coverage_error"].iloc[0])
                row[f"mpiw_{tag}"] = float(c["mpiw"].iloc[0])
                row[f"iscore_{tag}"] = float(c["interval_score"].iloc[0])
            if mode != "split":
                ps = post_switch_coverage(sub, window=20, alpha=cfg.conformal.alpha)
                row[f"postswitch_err_{tag}"] = ps["coverage_error"]
        # Point-forecast skill. The forecaster is the same in every mode, so read it off
        # the C2 rows; it moves only when the model, features or horizon change.
        skill = forecast_skill(fc[fc["mode"] == "aci"])
        row["oos_r2"], row["sign_accuracy"] = skill["oos_r2"], skill["sign_accuracy"]

    if len(res["placebo_sharpes"]) and "sharpe_A3_cp_aci" in row:
        row["placebo_pct"] = placebo_percentile(row["sharpe_A3_cp_aci"],
                                                res["placebo_sharpes"])
    return row


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True)
    ap.add_argument("--only", nargs="*", default=None, help="restrict to these dimensions")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    base = load_config(args.config)
    market = load_market(base)
    out = Path(args.out or f"results/sensitivity/{base.name}")
    out.mkdir(parents=True, exist_ok=True)

    windows = make_windows(market.panel.index, base)
    pair_dir = Path("results/pairs") / base.name
    # Every arm shares the base config's pairs: block, so tables are keyed against it.
    tables, problems = load_pair_tables(base, market.panel, windows, pair_dir)
    if problems:
        print(f"{base.name}: pair tables not usable for window(s) {problems} in {pair_dir}; "
              f"run: python scripts/pairs_report.py --config {args.config}")
        return 2

    grid = variants(base)
    if args.only:
        grid = [g for g in grid if g[0] in set(args.only)]

    # Reduce the placebo count: 200 seeds per arm would dominate the runtime and the
    # placebo is not what the sweep is about.
    print(f"=== {base.name}: {len(grid)} sensitivity arms ===")
    rows = []
    t0 = time.time()
    for i, (dim, label, value, cfg) in enumerate(grid, 1):
        cfg = dataclasses.replace(cfg, placebo=dataclasses.replace(cfg.placebo, n_seeds=25))
        try:
            res = run_walkforward(cfg, market, tables)
            row = headline_metrics(cfg, res)
        except Exception as exc:  # noqa: BLE001
            print(f"  [{i:2d}/{len(grid)}] {label:28s} FAILED: {type(exc).__name__}: {exc}")
            row = {"error": f"{type(exc).__name__}: {exc}"}
        row.update({"dimension": dim, "label": label, "value": str(value)})
        rows.append(row)
        print(f"  [{i:2d}/{len(grid)}] {label:28s} "
              f"A0 {row.get('sharpe_A0_zscore', float('nan')):+.3f}  "
              f"A3 {row.get('sharpe_A3_cp_aci', float('nan')):+.3f}  "
              f"RQ0 {row.get('rq0_difference', float('nan')):+.5f}  "
              f"covC2 {row.get('cov_err_C2', float('nan')):+.4f}  "
              f"[{time.time() - t0:5.0f}s]", flush=True)

    df = pd.DataFrame(rows)
    cols = ["dimension", "label", "value"] + [c for c in df.columns
                                              if c not in ("dimension", "label", "value")]
    df = df[cols]
    df.to_csv(out / "sensitivity.csv", index=False)

    print(f"\n--- {base.name}: one table per RQ4 dimension ---")
    show = ["label", "picp_C1", "picp_C2", "picp_C3", "mpiw_C2", "iscore_C2", "oos_r2",
            "sign_accuracy", "sharpe_A3_cp_aci", "maxdd_A3_cp_aci", "accept_rate",
            "rq0_difference", "rq0_ci_low", "rq0_ci_high"]
    for dim in df["dimension"].unique():
        sub = df[df["dimension"] == dim]
        print(f"\n[{dim}]")
        print(sub[[c for c in show if c in sub]].to_string(
            index=False, float_format=lambda x: f"{x:.4f}"))

    print(f"\nwrote {out}/sensitivity.csv  ({time.time() - t0:.0f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
