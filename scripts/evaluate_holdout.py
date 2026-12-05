#!/usr/bin/env python
"""M8: evaluate the hold-out windows of ``results/holdout/<market>/``. Read-only.

For each market separately: C1/C2/C3 coverage (pair-window CI), MPIW, interval score,
OOS R2 and sign accuracy, return / Sharpe / max drawdown per strategy, accepted vs
rejected counterfactual return (trade CI and window-cluster CI), drop-top-3/5, A3 vs a
placebo over the hold-out dates, and performance by filtered regime. Then the M5 rule
(spec Section 10) applied to the hold-out, pooled over markets.

First it checks that the development windows of the hold-out run reproduce
``results/<market>/`` exactly: the hold-out run must differ only by having more windows.

Writes ``results/holdout/<market>/eval/*.csv``.

Usage:
    python scripts/evaluate_holdout.py --markets india us
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from racspt.config import load_config  # noqa: E402
from racspt.holdout import (  # noqa: E402
    evaluate,
    holdout_span,
    holdout_window_ids,
    slice_tables,
)
from racspt.metrics import gate_verdict, selection_metrics  # noqa: E402

warnings.filterwarnings("ignore")
pd.set_option("display.width", 160)
F = lambda x: f"{x:.4f}"  # noqa: E731


def load(d: Path) -> dict:
    t = {"returns": pd.read_csv(d / "returns.csv", index_col=0, parse_dates=True),
         "events": pd.read_csv(d / "events.csv"),
         "trades": pd.read_csv(d / "trades.csv"),
         "forecasts": pd.read_csv(d / "forecasts.csv")}
    p = d / "placebo_returns.csv"
    t["placebo_returns"] = (pd.read_csv(p, index_col=0, parse_dates=True)
                            if p.exists() else pd.DataFrame())
    return t


def dev_reproduction(full: dict, dev_dir: Path, start: pd.Timestamp) -> None:
    """Development dates of the hold-out run vs the development run: must be identical."""
    dev = pd.read_csv(dev_dir / "returns.csv", index_col=0, parse_dates=True)
    ho = full["returns"][full["returns"].index < start]
    same_idx = ho.index.equals(dev.index)
    diff = float(np.nanmax(np.abs(ho.reindex(dev.index).to_numpy() - dev.to_numpy()))) \
        if same_idx else float("nan")
    print(f"  dev windows reproduce results/{dev_dir.name}: dates "
          f"{'identical' if same_idx else 'DIFFER'}, max |return diff| {diff:.2e}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--markets", nargs="+", default=["india", "us"])
    ap.add_argument("--n-boot", type=int, default=10_000)
    args = ap.parse_args()

    per, pooled_ev = {}, []
    for mk in args.markets:
        cfg = load_config(f"configs/{mk}.yaml")
        d = Path("results/holdout") / mk
        if not (d / "returns.csv").exists():
            print(f"{mk}: no hold-out run in {d}; run scripts/run_holdout.py")
            return 2
        windows = pd.read_csv(d / "windows.csv")
        ids = holdout_window_ids(windows, cfg.windows.holdout_windows)
        # Independent check: the hold-out windows are exactly those the development run
        # (holdout: true) never saw.
        dev_ids = set(pd.read_csv(Path("results") / mk / "windows.csv")["window"])
        unseen = sorted(set(windows["window"]) - dev_ids)
        if unseen != ids:
            print(f"{mk}: hold-out ids {ids} != windows absent from development {unseen}")
            return 2
        start, end = holdout_span(windows, ids)
        full = load(d)
        print(f"\n{'=' * 78}\n{mk.upper()} HOLD-OUT  windows {ids}  "
              f"{start.date()}..{end.date()}\n{'=' * 78}")
        dev_reproduction(full, Path("results") / mk, start)

        res = evaluate(slice_tables(full, ids, start, end), mk, cfg.conformal.alpha,
                       args.n_boot, cfg.seed)
        per[mk] = res
        pooled_ev.append(res["gate_events"])
        out = d / "eval"
        out.mkdir(exist_ok=True)

        cal = res["calibration"]
        cal.to_csv(out / "calibration.csv", index=False)
        print(f"\n[calibration] nominal {1 - cfg.conformal.alpha:.2f}")
        print(cal[["variant", "slice", "n", "picp", "ci_low", "ci_high", "coverage_error",
                   "mpiw", "interval_score", "share_infinite"]].to_string(
            index=False, float_format=F))

        sk = res["skill"]
        print(f"\n[forecast] OOS R2 {sk['oos_r2']:+.4f}  sign accuracy "
              f"{sk['sign_accuracy']:.4f}  n {int(sk['n_forecasts'])}")

        perf = res["performance"]
        perf.to_csv(out / "performance.csv")
        print("\n[performance]")
        print(perf[["total_return", "ann_return", "ann_vol", "sharpe", "max_drawdown",
                    "max_drawdown_volmatched", "n_trades", "win_rate"]].to_string(
            float_format=F))

        s = res["selection"]
        print(f"\n[selection] A3 gate-ruled events {int(s['n_events'])}, accepted "
              f"{int(s['n_accepted'])}, rejected {int(s['n_rejected'])}")
        print(f"  mean accepted {s['mean_accepted']:+.5f}  rejected {s['mean_rejected']:+.5f}"
              f"  diff {s['mean_difference']:+.5f}")
        print(f"  trade CI [{s['diff_ci_low']:+.5f}, {s['diff_ci_high']:+.5f}]  "
              f"cluster CI [{s.get('diff_ci_cluster_low', np.nan):+.5f}, "
              f"{s.get('diff_ci_cluster_high', np.nan):+.5f}] "
              f"({int(s.get('n_clusters', 0))} windows)  MW p {s['mannwhitney_p']:.4f}")
        print(f"  drop top 3 {s.get('diff_drop_top3', np.nan):+.5f}  "
              f"drop top 5 {s.get('diff_drop_top5', np.nan):+.5f}")
        sr = res["selection_by_regime"]
        sr.to_csv(out / "selection_by_regime.csv", index=False)
        if len(sr):
            print(sr[[c for c in ("regime", "n_events", "n_accepted", "mean_accepted",
                                  "mean_rejected", "mean_difference") if c in sr]]
                  .to_string(index=False, float_format=lambda x: f"{x:+.5f}"))

        pl = res["placebo"]
        print(f"\n[placebo, hold-out dates only] A3 Sharpe {pl.get('a3_sharpe', np.nan):+.4f}"
              f"  placebo median {pl.get('placebo_median', np.nan):+.4f} "
              f"[{pl.get('placebo_p05', np.nan):+.4f}, {pl.get('placebo_p95', np.nan):+.4f}]"
              f"  percentile {pl['placebo_pct']:.1f}  ({int(pl['n_seeds'])} seeds)")

        rp = res["regime_performance"]
        rp.to_csv(out / "regime_performance.csv", index=False)
        print("\n[by filtered regime] Sharpe (n_days)")
        piv = rp.pivot(index="strategy", columns="regime", values="sharpe")
        days = rp.groupby("regime")["n_days"].first()
        piv.columns = [f"{c} ({int(days[c])}d)" for c in piv.columns]
        print(piv.to_string(float_format=lambda x: f"{x:+.3f}"))

        (out / "summary.json").write_text(json.dumps(
            {"windows": ids, "start": str(start.date()), "end": str(end.date()),
             "skill": sk, "selection": {k: float(v) for k, v in s.items()},
             "placebo": pl}, indent=2), encoding="utf-8")

    if len(per) < 2:
        return 0
    cfg = load_config(f"configs/{args.markets[0]}.yaml")
    pm = selection_metrics(pd.concat(pooled_ev, ignore_index=True), n_boot=args.n_boot,
                           seed=cfg.seed, cluster_col="cluster")
    diffs = [per[m]["selection"]["mean_difference"] for m in per]
    above = all(per[m]["placebo"]["placebo_pct"] > 50.0 for m in per)
    verdict = gate_verdict(diffs, bool(pm["diff_ci_excludes_zero"]), above)
    print(f"\n{'=' * 78}\nPOOLED HOLD-OUT (M5 rule, spec Section 10)\n{'=' * 78}")
    print(f"  events {int(pm['n_events'])}  diff {pm['mean_difference']:+.5f}  trade CI "
          f"[{pm['diff_ci_low']:+.5f}, {pm['diff_ci_high']:+.5f}]  cluster CI "
          f"[{pm['diff_ci_cluster_low']:+.5f}, {pm['diff_ci_cluster_high']:+.5f}] "
          f"({int(pm['n_clusters'])} windows)")
    print("  per market diff: " + ", ".join(f"{m} {d:+.5f}" for m, d in zip(per, diffs)))
    print(f"  A3 above placebo median in every market: {'YES' if above else 'no'}")
    print(f"  >>> hold-out verdict: {verdict}")
    Path("results/holdout/pooled.json").write_text(json.dumps(
        {"verdict": verdict, **{k: float(v) for k, v in pm.items()}}, indent=2),
        encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
