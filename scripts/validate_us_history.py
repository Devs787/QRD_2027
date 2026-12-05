"""Validate US 1996-2026 Yahoo history: survivorship, overlap, jumps -> exclusion list.

    python scripts/validate_us_history.py --config configs/history_audit.yaml

Run scripts/audit_history.py first (it builds the 30-year US cache). Exploratory; writes
only under results/historical_30y/ and data/raw/historical_30y/.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from racspt.data import download_prices, load_panel, save_panel, sha256_file
from racspt.data_audit import ticker_quality
from racspt import us_validation as uv


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/history_audit.yaml")
    cfg = yaml.safe_load(Path(ap.parse_args().config).read_text())
    v, chk = cfg["us_validation"], cfg["checks"]
    out = Path(cfg["out_dir"]); out.mkdir(parents=True, exist_ok=True)
    us = yaml.safe_load(Path(cfg["markets"]["us"]).read_text())["data"]
    full = load_panel(Path(cfg["cache_dir"]) / "us.csv")
    index, panel = full[us["index"]], full.drop(columns=[us["index"]])
    cal = pd.DatetimeIndex(index.dropna().index)
    # First TRADING day, not cfg start: 1996-01-01 is a holiday and nobody is a member
    # "on" it in the membership file, which would report 0 members at start.
    start = cal[0]

    # ---- 1. survivorship -------------------------------------------------------
    m = uv.load_membership(v["membership_file"])
    print(f"membership file sha256 {sha256_file(v['membership_file'])[:16]}...")
    um = uv.universe_membership(m, us["tickers"], start)
    um.to_csv(out / "us_universe_membership.csv")
    dep = uv.departed_members(m, start)
    cache = Path(v["departed_cache"])
    if cache.exists():
        dpanel = load_panel(cache)
    else:
        dpanel = download_prices(sorted(set(dep["ticker"])), cfg["start"], cfg["end"])
        save_panel(dpanel, cache)
    cov = uv.classify_coverage(dep, dpanel, v["departed_min_frac"])
    cov.to_csv(out / "us_departed_coverage.csv", index=False)

    print("\n===== 1. SURVIVORSHIP =====")
    print(f"our 95 tickers: S&P 500 member on {start.date()}: {um['member_at_start'].sum()}, "
          f"joined later: {(~um['member_at_start'] & um['in_membership_file']).sum()}, "
          f"not in file: {(~um['in_membership_file']).sum()} "
          f"{list(um.index[~um['in_membership_file']])}")
    print(f"S&P 500 spells that ended {start.date()}..{cfg['end']} for companies not in "
          f"the index today: {len(dep)}")
    print(cov["verdict"].value_counts().to_string())
    yrs = cov.groupby(cov["end_date"].dt.year)["verdict"].apply(
        lambda s: f"{(s == 'covered').sum()}/{len(s)}")
    print("covered/departed by exit year: " + "  ".join(f"{y}:{x}" for y, x in yrs.items()))

    # ---- 2. overlap with frozen cache -------------------------------------------
    frozen = load_panel(v["frozen_cache"])
    ov = uv.overlap_consistency(panel, frozen, v["overlap_tol_logret"])
    ov.to_csv(out / "us_overlap_consistency.csv")
    print("\n===== 2. OVERLAP vs FROZEN 2014-2026 CACHE =====")
    print(f"tickers compared: {len(ov)}, total days: {int(ov['n_days'].sum())}, "
          f"tickers with any mismatch > {v['overlap_tol_logret']}: {(ov['n_mismatch'] > 0).sum()}")
    if (ov["n_mismatch"] > 0).any():
        print(ov[ov["n_mismatch"] > 0].sort_values("n_mismatch", ascending=False)
              .head(10).to_string())

    # ---- 3. jumps vs splits -----------------------------------------------------
    q = ticker_quality(panel, cal, chk["jump_abs_logret"], chk["flat_run_days"])
    jumpy = list(q.index[q["n_jumps"] > 0])
    import yfinance as yf
    splits = {t: yf.Ticker(t).splits for t in jumpy}
    jm = uv.classify_jumps(panel[jumpy], index, splits, chk["jump_abs_logret"],
                           v["split_window_days"])
    jm.to_csv(out / "us_jumps.csv", index=False)
    print("\n===== 3. JUMPS (|log ret| > %.3f) =====" % chk["jump_abs_logret"])
    print(jm.to_string(index=False, float_format=lambda x: f"{x:+.3f}"))

    # ---- exclusions -------------------------------------------------------------
    ex = uv.exclusions(q, jm, ov, v["max_missing_frac"], v["max_flat_runs"])
    pd.Series(ex, name="reason", dtype=str).rename_axis("ticker").to_csv(
        out / "us_exclusions.csv")
    print("\n===== EXCLUSIONS =====")
    print("\n".join(f"  {t:<6s} {r}" for t, r in sorted(ex.items())) or "  none")
    keep = [t for t in us["tickers"] if t not in ex]
    print(f"kept {len(keep)}/{len(us['tickers'])}; "
          f">= 30y history among kept: {(q.loc[keep, 'years'] >= 30).sum()}")


if __name__ == "__main__":
    main()
