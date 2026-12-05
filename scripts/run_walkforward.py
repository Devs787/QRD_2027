#!/usr/bin/env python
"""M5: run the full walk-forward for one market and write results/<market>/.

Writes returns.csv, events.csv, trades.csv, forecasts.csv, windows.csv, summary.csv,
placebo_returns.csv (one daily column per placebo seed),
coverage.csv, placebo.csv, config.yaml and commit.txt -- the last two so a results folder
can always be traced back to the exact code and settings that produced it
(spec Section 11).

Usage:
    python scripts/run_walkforward.py --config configs/india.yaml
"""

from __future__ import annotations

import argparse
import logging
import shutil
import subprocess
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from racspt.config import load_config  # noqa: E402
from racspt.data import load_market  # noqa: E402
from racspt.metrics import (  # noqa: E402
    calibration_metrics,
    performance_metrics,
    placebo_percentile,
    post_switch_coverage,
    sharpe,
)
from racspt.walkforward import (  # noqa: E402
    load_pair_tables,
    make_windows,
    run_walkforward,
)

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")


def git_commit() -> str:
    """HEAD's hash, suffixed ``-dirty`` if tracked files had uncommitted edits.

    Without the suffix, a results folder produced from modified code would claim a
    commit that cannot reproduce it. Untracked files (data/, results/) are ignored.
    """
    try:
        head = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True,
                              text=True, check=False).stdout.strip() or "unknown"
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"],
                               capture_output=True, text=True, check=False).stdout.strip()
        return head + ("-dirty" if dirty else "")
    except Exception:  # noqa: BLE001
        return "unknown"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    cfg = load_config(args.config)
    market = load_market(cfg)
    out = Path(args.out or f"results/{cfg.name}")
    out.mkdir(parents=True, exist_ok=True)

    windows = make_windows(market.panel.index, cfg)
    pair_dir = Path("results/pairs") / cfg.name
    # Only tables whose key matches the current data + pairs: config are accepted.
    tables, problems = load_pair_tables(cfg, market.panel, windows, pair_dir)
    if problems:
        missing = sorted(i for i, s in problems.items() if s == "missing")
        stale = sorted(i for i, s in problems.items() if s == "stale")
        print(f"{cfg.name}: {len(problems)} of {len(windows)} pair tables in {pair_dir} "
              f"cannot be used")
        if missing:
            print(f"  missing window(s): {missing}  (a partial run would drop those periods)")
        if stale:
            print(f"  stale window(s)  : {stale}  (built from other data or another "
                  f"pairs: config)")
        print(f"Run:\n  python scripts/pairs_report.py --config {args.config}")
        return 2

    print(f"=== {cfg.name}: {len(windows)} windows, h={cfg.features.horizon}, "
          f"model={cfg.model.type}{'+shrink' if cfg.model.shrink else ''}, "
          f"alpha_gate={cfg.conformal.alpha_gate} ===")
    t0 = time.time()

    def progress(w, n_pairs):
        print(f"  W{w.idx:02d} {w.trade_start_date.date()}..{w.trade_end_date.date()} "
              f"{n_pairs:2d} pairs   [{time.time() - t0:5.0f}s]", flush=True)

    res = run_walkforward(cfg, market, tables, progress=progress)

    res["returns"].to_csv(out / "returns.csv")
    res["events"].to_csv(out / "events.csv", index=False)
    res["trades"].to_csv(out / "trades.csv", index=False)
    res["forecasts"].to_csv(out / "forecasts.csv")
    res["windows"].to_csv(out / "windows.csv", index=False)
    pd.Series(res["placebo_sharpes"], name="sharpe").to_csv(out / "placebo.csv", index=False)
    # One column per placebo seed, daily: lets a sub-period (the M8 hold-out) be compared
    # with its own placebo distribution instead of the whole-sample one.
    if len(res.get("placebo_returns", [])):
        res["placebo_returns"].to_csv(out / "placebo_returns.csv")
    if len(res.get("state_stats", [])):
        res["state_stats"].to_csv(out / "regime_states.csv", index=False)
    shutil.copy(args.config, out / "config.yaml")
    (out / "commit.txt").write_text(git_commit() + "\n", encoding="utf-8")
    # Which bytes produced this folder: the README checksums can change after a
    # re-download, so record them here, next to the results they explain.
    (out / "data_sha.txt").write_text(
        f"{cfg.data.cache} {market.panel_sha}\n{cfg.data.index_cache} {market.index_sha}\n",
        encoding="utf-8")

    # ---- per-strategy summary ------------------------------------------------------
    rows = []
    events, trades = res["events"], res["trades"]
    for key in res["returns"].columns:
        r = res["returns"][key].dropna()
        tr = trades[trades["strategy"] == key] if len(trades) else pd.DataFrame()
        m = performance_metrics(r, tr)
        m["strategy"] = key
        if len(events):
            ev = events[events["strategy"] == key]
            ruled = int(ev["gate_ruled"].sum())
            m["n_events"] = float(len(ev))
            m["n_accepted"] = float(ev["accepted"].sum())
            m["signal_rejection_rate"] = (
                float((ruled - ev["accepted"].sum()) / ruled) if ruled else np.nan)
        rows.append(m)
    summary = pd.DataFrame(rows).set_index("strategy")
    summary.to_csv(out / "summary.csv")

    # ---- calibration: C1 vs C2 vs C3, overall / per regime / post-switch -----------
    fc = res["forecasts"]
    mode_label = {"split": "C1_split", "aci": "C2_aci", "regime_aci": "C3_regime_aci"}
    blocks = []
    for mode, label in mode_label.items():
        sub = fc[fc["mode"] == mode] if "mode" in fc else pd.DataFrame()
        if not len(sub):
            continue
        overall = calibration_metrics(sub, alpha=cfg.conformal.alpha)
        overall.insert(0, "variant", label)
        overall.insert(1, "slice", "overall")
        blocks.append(overall)
        if "regime" in sub and sub["regime"].notna().any():
            per = calibration_metrics(sub, alpha=cfg.conformal.alpha, by="regime")
            per.insert(0, "variant", label)
            per.insert(1, "slice", "regime:" + per["regime"].astype(str))
            blocks.append(per.drop(columns=["regime"]))
            ps = post_switch_coverage(sub, window=20, alpha=cfg.conformal.alpha)
            blocks.append(pd.DataFrame([{"variant": label, "slice": "post_switch_20d",
                                         **ps}]))
    cov = pd.concat(blocks, ignore_index=True) if blocks else pd.DataFrame()
    cov.to_csv(out / "coverage.csv", index=False)

    print(f"\n--- {cfg.name}: strategy summary ---")
    cols = ["sharpe", "ann_return", "ann_vol", "max_drawdown", "max_drawdown_volmatched",
            "n_trades", "win_rate", "profit_factor", "signal_rejection_rate"]
    print(summary[[c for c in cols if c in summary]].to_string(
        float_format=lambda x: f"{x:.4f}"))

    if len(res["placebo_sharpes"]):
        a3 = summary.loc["A3_cp_aci", "sharpe"] if "A3_cp_aci" in summary.index else np.nan
        p = res["placebo_sharpes"]
        pct = placebo_percentile(a3, p)
        print(f"\n--- placebo ({len(p)} seeds) ---")
        print(f"  A3 Sharpe {a3:+.4f}  vs placebo median {np.median(p):+.4f} "
              f"[{np.quantile(p, 0.05):+.4f}, {np.quantile(p, 0.95):+.4f}]")
        print(f"  A3 percentile within the placebo distribution: {pct:.1f}")

    st = res.get("state_stats", pd.DataFrame())
    if len(st):
        print("\n--- regime states (mean across windows; spec 5.6 asks for these) ---")
        agg = st.groupby("name")[["ann_return", "realised_vol_ann", "persistence"]].mean()
        agg["share_of_windows"] = st.groupby("name").size() / st["window"].nunique()
        print(agg.reindex(["bear", "sideways", "bull"]).to_string(
            float_format=lambda x: f"{x:.4f}"))

    if len(cov):
        print(f"\n--- calibration: C1 vs C2 vs C3 (nominal {1 - cfg.conformal.alpha:.2f}) ---")
        show = [c for c in ("variant", "slice", "n", "picp", "coverage_error", "mpiw",
                            "share_infinite", "interval_score", "n_switches") if c in cov]
        print(cov[show].to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    print(f"\nwrote {out}/  ({time.time() - t0:.0f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
