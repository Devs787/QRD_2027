#!/usr/bin/env python
"""M2 report: how many pairs each walk-forward window selects, and why not more.

Spec M2 asks for: pairs selected per window for both markets (min / median / max) and
the windows with fewer than K pairs.

Caching: the full candidate table for each window is written to
``results/pairs/<market>/W<nn>.csv`` (spec 5.2, "cache results per window"). Selection is
the slowest step in the pipeline — an Engle-Granger test per surviving candidate pair —
and it is completely deterministic given the formation window, so later milestones read
the cache instead of recomputing.

Each W<nn>.csv has a sidecar W<nn>.key: a SHA-256 of the window's formation prices, the
`pairs:` config block and the selection-code version (racspt.pairs.pair_cache_key). A
cached table is reused only when its key matches; otherwise it is recomputed. Before keys
existed, changing min_corr and re-running silently reused the old pairs.

Usage:
    python scripts/pairs_report.py --config configs/india.yaml
    python scripts/pairs_report.py --config configs/synthetic.yaml --no-cache
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
import warnings
from collections import Counter
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from racspt.config import load_config  # noqa: E402
from racspt.data import load_market  # noqa: E402
from racspt.pairs import (  # noqa: E402
    pair_cache_key,
    read_cached_pair_table,
    select_pairs,
    selected_pairs,
    write_cached_pair_table,
)
from racspt.walkforward import formation_slice, make_windows  # noqa: E402

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
LOG = logging.getLogger("pairs_report")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True)
    ap.add_argument("--no-cache", action="store_true", help="recompute even if cached")
    ap.add_argument("--max-windows", type=int, default=0, help="0 = all")
    args = ap.parse_args()

    cfg = load_config(args.config)
    # load_market is the SINGLE entry point for a market: read the cache, clean it,
    # then trim panel and index to their shared calendar. Pair selection never looks
    # at the index, but the window grid must be cut on the same calendar every other
    # milestone uses -- otherwise M2 selects pairs for windows the backtest never
    # trades. India's panel is 1 row longer than ^NSEI's history, which is exactly
    # enough to shift every window by a day.
    market = load_market(cfg)
    panel = market.panel
    print(market.describe())
    windows = make_windows(panel.index, cfg)
    if args.max_windows:
        windows = windows[: args.max_windows]

    out_dir = Path("results/pairs") / cfg.name
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"=== {cfg.name}: {len(windows)} visible windows, "
          f"{panel.shape[1]} tickers, K={cfg.pairs.K} ===")
    print(f"{'window':<6} {'trade period':<24} {'sel':>4} {'elig':>6} {'corr_pass':>10} "
          f"{'cand':>7} {'med_HL':>7} {'med_rho':>8} {'secs':>6}")

    rows: List[dict] = []
    reasons: Counter = Counter()

    n_stale = 0
    for w in windows:
        cache = out_dir / f"W{w.idx:02d}.csv"
        t0 = time.time()
        formation = formation_slice(panel, w)
        key = pair_cache_key(formation, cfg)
        table, status = (None, "forced") if args.no_cache else read_cached_pair_table(cache, key)
        if status == "ok":
            took = 0.0
        else:
            if status == "stale":
                n_stale += 1
                LOG.info("W%02d: cached table is stale (data or pairs: config changed) "
                         "-> recomputing", w.idx)
            table = select_pairs(formation, cfg, w.label())
            write_cached_pair_table(cache, table, key)
            took = time.time() - t0

        sel = selected_pairs(table)
        # A selected row keeps reject_reason == "", so `elig` already contains the
        # selected pairs: counting len(elig) + len(sel) would double-count them.
        elig = table[table["reject_reason"].fillna("") == ""]
        n_corr = len(table)                       # pairs that cleared the corr pre-filter
        n_cand = panel.shape[1] * (panel.shape[1] - 1) // 2   # all (i, j) combinations
        reasons.update(table["reject_reason"].fillna("").replace("", "ELIGIBLE").tolist())

        rows.append({
            "window": w.idx,
            "trade_start": w.trade_start_date.date(),
            "trade_end": w.trade_end_date.date(),
            "n_selected": len(sel),
            "n_eligible": len(elig),
            "n_corr_pass": n_corr,
            "n_candidates": n_cand,
            "shortfall": max(0, cfg.pairs.K - len(sel)),
            "median_half_life": float(sel["half_life"].median()) if len(sel) else np.nan,
            "median_corr": float(sel["correlation"].median()) if len(sel) else np.nan,
            "median_beta": float(sel["beta"].median()) if len(sel) else np.nan,
            "max_pvalue": float(sel["coint_pvalue"].max()) if len(sel) else np.nan,
            "max_qvalue": float(sel["coint_qvalue"].max()) if len(sel) else np.nan,
        })
        r = rows[-1]
        print(f"W{w.idx:<5d} {str(r['trade_start']) + '..' + str(r['trade_end']):<24} "
              f"{r['n_selected']:>4} {r['n_eligible']:>6} {n_corr:>10} "
              f"{n_cand:>7} {r['median_half_life']:>7.1f} {r['median_corr']:>8.2f} "
              f"{took:>6.1f}")

    summary = pd.DataFrame(rows)
    summary.to_csv(out_dir / "summary.csv", index=False)

    n = summary["n_selected"]
    print(f"\n--- pairs selected per window ({cfg.name}) ---")
    print(f"min / median / max : {n.min()} / {n.median():.1f} / {n.max()}   (K={cfg.pairs.K})")
    short = summary[summary["shortfall"] > 0]
    print(f"windows below K    : {len(short)} of {len(summary)}")
    for _, r in short.iterrows():
        print(f"    W{int(r['window']):02d} {r['trade_start']}..{r['trade_end']}: "
              f"{int(r['n_selected'])}/{cfg.pairs.K}")
    print(f"median half-life   : {summary['median_half_life'].median():.1f} d")
    print(f"median correlation : {summary['median_corr'].median():.2f}")
    print(f"median beta        : {summary['median_beta'].median():.2f}")
    print(f"worst p-value used : {summary['max_pvalue'].max():.4f}  "
          f"(BH q: {summary['max_qvalue'].max():.4f})")

    print("\n--- why candidates were rejected (pooled over windows) ---")
    total = sum(reasons.values())
    for reason, count in reasons.most_common(10):
        print(f"    {reason:<36s} {count:>8,} ({count / total:5.1%})")
    if n_stale:
        print(f"\nrecomputed {n_stale} stale table(s): data or the pairs: config changed")
    print(f"\ntables -> {out_dir}/W*.csv, summary -> {out_dir}/summary.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
