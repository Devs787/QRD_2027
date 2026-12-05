"""Audit how much long-run price history exists for each market's universe.

    python scripts/audit_history.py --config configs/history_audit.yaml

Exploratory (research/30y-historical-data). Downloads to its own cache folder, so the
frozen caches in data/raw/*.csv and every result under results/ stay untouched.

Note: this deliberately does NOT go through racspt.data.load_market: load_market cleans
and trims (drops late listers), which would hide exactly what this audit must measure.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from racspt.data import download_prices, load_panel, save_panel
from racspt.data_audit import coverage_by_year, ticker_quality


def fetch(tickers, index, start, end, cache: Path) -> tuple[pd.DataFrame, pd.Series]:
    if cache.exists():
        panel = load_panel(cache)
    else:
        panel = download_prices(list(tickers) + [index], start=start, end=end)
        save_panel(panel, cache)
    return panel.drop(columns=[index]), panel[index]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/history_audit.yaml")
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    chk = cfg["checks"]
    out = Path(cfg["out_dir"]); out.mkdir(parents=True, exist_ok=True)
    Path(cfg["cache_dir"]).mkdir(parents=True, exist_ok=True)

    for market, mcfg_path in cfg["markets"].items():
        m = yaml.safe_load(Path(mcfg_path).read_text())["data"]
        panel, index = fetch(m["tickers"], m["index"], cfg["start"], cfg["end"],
                             Path(cfg["cache_dir"]) / f"{market}.csv")
        calendar = pd.DatetimeIndex(index.dropna().index)

        q = ticker_quality(panel, calendar, chk["jump_abs_logret"], chk["flat_run_days"])
        yc = coverage_by_year(panel, calendar, chk["year_coverage_min"])
        q.sort_values("first_date").to_csv(out / f"{market}_ticker_quality.csv")
        yc.to_csv(out / f"{market}_coverage_by_year.csv")

        print(f"\n===== {market.upper()}  ({len(panel.columns)} tickers requested) =====")
        print(f"index {m['index']}: {calendar.min().date()} -> {calendar.max().date()} "
              f"({len(calendar)} days, {(calendar.max()-calendar.min()).days/365.25:.1f} y)")
        got = q["first_date"].notna().sum()
        print(f"tickers with any data: {got}/{len(q)}")
        for yrs in (30, 25, 20, 15, 13):
            print(f"  >= {yrs:>2} years history: {(q['years'] >= yrs).sum():>3}")
        print("tickers covered per year (>= "
              f"{chk['year_coverage_min']:.0%} of index days):")
        print("  " + "  ".join(f"{y}:{n}" for y, n in yc.items()))
        sus = q[(q["n_jumps"] > 0) | (q["n_flat_runs"] > 0) | (q["nonpositive_prices"] > 0)]
        print(f"tickers with suspicious jumps/flat runs/<=0 prices: {len(sus)}")
        print(sus[["first_date", "n_jumps", "worst_jump_date", "worst_jump_logret",
                   "n_flat_runs"]].sort_values("n_jumps", ascending=False)
              .head(15).to_string())


if __name__ == "__main__":
    main()
