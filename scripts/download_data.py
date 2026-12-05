#!/usr/bin/env python
"""M1: download, cache, clean and checksum one market's prices.

Acceptance (spec M1): both market CSVs and both index series cached; shapes, date range,
dropped tickers and SHA-256 printed; no NaNs after cleaning.

Note on what is cached vs what is cleaned. The *raw* download is what gets written to
``data/raw/<market>.csv`` and hashed — the cache must be the unmodified input, so that
changing a cleaning rule later does not silently change the recorded SHA-256. Cleaning
runs on the way out, every time, and is cheap.

Usage:
    python scripts/download_data.py --config configs/india.yaml
    python scripts/download_data.py --config configs/us.yaml --force     # re-download
"""

from __future__ import annotations

import argparse
import logging
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from racspt.config import load_config  # noqa: E402
from racspt.data import (  # noqa: E402
    clean_panel,
    describe_panel,
    load_or_download,
    load_or_download_index,
)

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True)
    ap.add_argument("--force", action="store_true", help="ignore the cache and re-download")
    args = ap.parse_args()

    cfg = load_config(args.config)
    if not cfg.data.tickers:
        print(f"{args.config}: data.tickers is empty — run scripts/build_universe.py first.")
        return 2

    print(f"=== {cfg.name}: {len(cfg.data.tickers)} tickers, "
          f"{cfg.data.start} .. {cfg.data.end} ===")

    panel, sha, cached = load_or_download(
        cfg.data.tickers, cfg.data.start, cfg.data.end, cfg.data.cache, force=args.force
    )
    print(f"\n[stocks] {'cache hit' if cached else 'downloaded'} -> {cfg.data.cache}")
    print(describe_panel(panel, "raw     "))
    print(f"sha256  : {sha}")

    clean, report = clean_panel(
        panel,
        max_missing_frac=cfg.data.max_missing_frac,
        ffill_limit=cfg.data.ffill_limit,
    )
    print(describe_panel(clean, "cleaned "))
    print(report.to_text())
    assert clean.isna().sum().sum() == 0, "NaNs survived cleaning"

    index, sha_i, cached_i = load_or_download_index(
        cfg.data.index, cfg.data.start, cfg.data.end, cfg.data.index_cache, force=args.force
    )
    print(f"\n[index ] {cfg.data.index}: {'cache hit' if cached_i else 'downloaded'} "
          f"-> {cfg.data.index_cache}")
    print(describe_panel(index.to_frame(), "index   "))
    print(f"sha256  : {sha_i}")

    print("\n--- README checksum rows (paste into README.md) ---")
    print(f"| `{cfg.data.cache}` | {len(panel)} | "
          f"{panel.index[0].date()} .. {panel.index[-1].date()} | `{sha}` |")
    print(f"| `{cfg.data.index_cache}` | {len(index)} | "
          f"{index.index[0].date()} .. {index.index[-1].date()} | `{sha_i}` |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
