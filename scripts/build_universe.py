#!/usr/bin/env python
"""M1: build and VERIFY the NIFTY 100 and S&P 100 ticker universes.

Spec Section 9 ("Universe-building"): take current constituents, keep tickers with
>= 98% of trading days since the config start date, log and drop the failures, and
**verify by downloading, not from memory** (Yahoo symbols such as ``BRK-B`` and
``M&M.NS`` need care).

Sources (constituents as published today -> survivorship bias, disclosed in the paper):
  * NIFTY 100 : NSE index archive CSV (authoritative, machine-readable).
  * S&P 100   : Wikipedia "S&P 100" page, the components table.

Both need an explicit User-Agent or they answer 403. The UA is a generic client name on
purpose — no personal or project-identifying details are sent to these services.

The verified list is written back into ``data.tickers`` of the target YAML by a line
substitution, so the config file stays the single source of truth (spec rule 4) and
keeps its comments.

Usage:
    python scripts/build_universe.py --market india --config configs/india.yaml
    python scripts/build_universe.py --market us    --config configs/us.yaml
"""

from __future__ import annotations

import argparse
import datetime as dt
import io
import json
import logging
import re
import sys
import time
import warnings
from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from racspt.config import load_config  # noqa: E402
from racspt.data import download_prices  # noqa: E402

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
LOG = logging.getLogger("build_universe")

UA = {
    "User-Agent": "racspt-research/1.0 (academic backtest; batch data fetch)",
    "Accept": "text/csv,text/html,*/*",
    "Accept-Language": "en",
}
NSE_NIFTY100 = "https://nsearchives.nseindia.com/content/indices/ind_nifty100list.csv"
NSE_HOME = "https://www.nseindia.com/"
WIKI_SP100 = "https://en.wikipedia.org/wiki/S%26P_100"
WIKI_NIFTY50 = "https://en.wikipedia.org/wiki/NIFTY_50"
WIKI_NIFTY_NEXT50 = "https://en.wikipedia.org/wiki/NIFTY_Next_50"

CONSTITUENT_CACHE = Path("data/raw")

#: Additional universes added 2026-12-02 for the cross-market replication. Each entry is
#: (wikipedia url, column name hint, yahoo suffix). A suffix of "" means the published
#: ticker already carries one (DAX and CAC list e.g. "ADS.DE"/"AIR.PA" directly, because
#: those indices contain cross-listed members).
EXTRA_MARKETS = {
    "ftse":  ("https://en.wikipedia.org/wiki/FTSE_100_Index", "ticker", ".L"),
    "tsx":   ("https://en.wikipedia.org/wiki/S%26P/TSX_60", "symbol", ".TO"),
    "dax":   ("https://en.wikipedia.org/wiki/DAX", "ticker", ""),
    "asx":   ("https://en.wikipedia.org/wiki/S%26P/ASX_200", "code", ".AX"),
    "cac":   ("https://en.wikipedia.org/wiki/CAC_40", "ticker", ""),
}


def fetch_extra(market: str) -> Tuple[List[str], str]:
    """Constituents for one of EXTRA_MARKETS, with the Yahoo suffix applied.

    ASX codes come through as plain strings that pandas may have read as integers
    ("360" -> 360), so everything is coerced back to str before the suffix is added.
    """
    url, hint, suffix = EXTRA_MARKETS[market]
    syms = _wiki_symbols(url, column_hint=hint, min_rows=30)
    out = []
    for s in syms:
        s = str(s).strip()
        if not s or s.lower() == "nan":
            continue
        out.append(s if (suffix == "" or s.endswith(suffix)) else f"{s}{suffix}")
    return list(dict.fromkeys(out)), f"Wikipedia {market.upper()} constituents"


def _get(url: str, session: requests.Session | None = None, timeout: int = 45,
         attempts: int = 3) -> str:
    """GET with a generic UA and bounded retries.

    Retries exist because the NSE archive is behind a CDN that rate-limits and
    cookie-gates non-browser clients: the same URL answered 200 once and then timed out
    on every later request. `attempts` with linear backoff turns a transient failure
    into a slow success instead of a crashed run.
    """
    sess = session or requests
    last: Exception | None = None
    for i in range(attempts):
        try:
            r = sess.get(url, headers=UA, timeout=timeout)
            r.raise_for_status()
            return r.text
        except Exception as exc:          # noqa: BLE001 - any network error is retryable
            last = exc
            LOG.warning("GET %s failed (%s/%s): %s", url, i + 1, attempts,
                        type(exc).__name__)
            time.sleep(2.0 * (i + 1))
    raise RuntimeError(f"GET {url} failed after {attempts} attempts") from last


def _wiki_symbols(url: str, column_hint: str = "symbol", min_rows: int = 40) -> List[str]:
    """Pull the first wiki table that has a Symbol/Ticker column and enough rows."""
    html = _get(url)
    for t in pd.read_html(io.StringIO(html)):
        cols = {str(c).strip().lower(): c for c in t.columns}
        match = next((orig for low, orig in cols.items() if column_hint in low), None)
        if match is not None and len(t) >= min_rows:
            syms = [str(s).strip() for s in t[match].tolist()]
            return [s for s in syms if s and s.lower() != "nan"]
    raise RuntimeError(f"no constituents table with a '{column_hint}' column at {url}")


def fetch_nifty100() -> Tuple[List[str], str]:
    """NSE symbols + the Yahoo suffix ``.NS``. Returns ``(tickers, source)``.

    Primary source is the NSE index archive CSV (authoritative). When NSE refuses (it
    often does), fall back to Wikipedia's NIFTY 50 and NIFTY Next 50 constituent tables:
    the NIFTY 100 *is* by definition the union of those two indices, so the fallback is
    the same universe from a different publisher, not an approximation.

    A ``list`` (ordered) rather than a ``set``: order comes from the index publisher, and
    keeping it makes two runs of this script produce byte-identical configs, which a
    set's arbitrary iteration order would not. De-duplication still uses dict.fromkeys,
    which preserves first-seen order.
    """
    try:
        session = requests.Session()
        session.headers.update(UA)
        try:
            session.get(NSE_HOME, headers=UA, timeout=20)   # cookie bootstrap
        except Exception:                                    # noqa: BLE001
            LOG.warning("NSE cookie bootstrap failed; trying the archive directly")
        text = _get(NSE_NIFTY100, session=session, attempts=2)
        df = pd.read_csv(io.StringIO(text))
        syms = [str(s).strip() for s in df["Symbol"].tolist()]
        source = "NSE ind_nifty100list.csv"
    except Exception as exc:                                 # noqa: BLE001
        LOG.warning("NSE unavailable (%s); falling back to Wikipedia NIFTY 50 + Next 50",
                    type(exc).__name__)
        syms = _wiki_symbols(WIKI_NIFTY50) + _wiki_symbols(WIKI_NIFTY_NEXT50)
        source = "Wikipedia NIFTY 50 + NIFTY Next 50 (union = NIFTY 100)"
    syms = list(dict.fromkeys(syms))
    return [f"{s}.NS" for s in syms], source


def fetch_sp100() -> Tuple[List[str], str]:
    """S&P 100 tickers from Wikipedia, with Yahoo's class-share spelling.

    Yahoo writes class shares with a hyphen (``BRK-B``) where the index uses a dot
    (``BRK.B``), so the dot is translated. Exactly the kind of detail the spec says to
    verify by downloading rather than trusting to memory.
    """
    syms = _wiki_symbols(WIKI_SP100)
    syms = [s.replace(".", "-") for s in dict.fromkeys(syms)]
    return syms, "Wikipedia S&P 100 components"


def fetch_candidates(market: str, refresh: bool = False) -> Tuple[List[str], str]:
    """Cache-first constituent fetch.

    The list is cached to ``data/raw/constituents_<market>.json`` so a flaky publisher
    cannot block a re-run, and so the exact universe used for the paper is archived
    rather than re-fetched (constituents change over time).
    """
    CONSTITUENT_CACHE.mkdir(parents=True, exist_ok=True)
    cache = CONSTITUENT_CACHE / f"constituents_{market}.json"
    if cache.exists() and not refresh:
        blob = json.loads(cache.read_text(encoding="utf-8"))
        LOG.info("constituents from cache %s (%s)", cache, blob["source"])
        return list(blob["tickers"]), blob["source"] + " [cached]"
    if market == "india":
        tickers, source = fetch_nifty100()
    elif market == "us":
        tickers, source = fetch_sp100()
    else:
        tickers, source = fetch_extra(market)
    cache.write_text(
        json.dumps({"market": market, "source": source, "fetched": str(dt.date.today()),
                    "tickers": tickers}, indent=2),
        encoding="utf-8",
    )
    LOG.info("constituents fetched from %s -> %s", source, cache)
    return tickers, source


def verify(
    tickers: List[str], start: str, end: str, min_coverage: float = 0.98
) -> Tuple[List[str], Dict[str, str]]:
    """Download everything once and keep tickers with >= ``min_coverage`` of days.

    Coverage is measured against the *modal* trading calendar: the number of dates on
    which at least half the universe traded. Measuring against the raw union of dates
    would punish every ticker for one exchange holiday that Yahoo reports for a single
    symbol.
    """
    panel = download_prices(tickers, start=start, end=end)
    traded = panel.notna().sum(axis=1)
    calendar = panel.index[traded >= 0.5 * panel.shape[1]]
    LOG.info("modal trading calendar: %d days (%s .. %s)",
             len(calendar), calendar[0].date(), calendar[-1].date())

    kept: List[str] = []
    dropped: Dict[str, str] = {}
    on_cal = panel.reindex(calendar)
    for t in tickers:
        if t not in on_cal.columns:
            dropped[t] = "no data returned by Yahoo (bad symbol?)"
            continue
        cov = float(on_cal[t].notna().mean())
        if cov >= min_coverage:
            kept.append(t)
        else:
            dropped[t] = f"coverage {cov:.2%} < {min_coverage:.0%}"
    return kept, dropped


def write_tickers_into_yaml(path: Path, tickers: List[str]) -> None:
    """Replace the ``tickers:`` line inside ``data:`` with a flow-style list.

    A regex substitution instead of load-then-dump: PyYAML's dumper would discard every
    comment in the file, and those comments are the documentation of each parameter.
    """
    text = path.read_text(encoding="utf-8")
    flow = "[" + ", ".join(f'"{t}"' for t in tickers) + "]"
    new, n = re.subn(
        r"(?m)^(\s*)tickers:.*$",
        lambda m: f"{m.group(1)}tickers: {flow}",
        text,
        count=1,
    )
    if n != 1:
        raise RuntimeError(f"{path}: could not find a 'tickers:' line to replace")
    path.write_text(new, encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--market", required=True,
                    choices=["india", "us"] + sorted(EXTRA_MARKETS))
    ap.add_argument("--config", required=True)
    ap.add_argument("--min-coverage", type=float, default=0.98)
    ap.add_argument("--refresh", action="store_true",
                    help="re-fetch the constituent list instead of using the cache")
    ap.add_argument("--dry-run", action="store_true", help="verify but do not edit the YAML")
    args = ap.parse_args()

    cfg = load_config(args.config)
    candidates, source = fetch_candidates(args.market, refresh=args.refresh)
    LOG.info("%s: %d candidate constituents from %s", args.market, len(candidates), source)

    kept, dropped = verify(candidates, cfg.data.start, cfg.data.end, args.min_coverage)

    print(f"\n=== {args.market}: universe verification ===")
    print(f"source     : {source}")
    print(f"candidates : {len(candidates)}")
    print(f"kept       : {len(kept)}")
    print(f"dropped    : {len(dropped)}")
    for t, why in sorted(dropped.items()):
        print(f"    {t:<16s} {why}")

    log_dir = Path("results/universe")
    log_dir.mkdir(parents=True, exist_ok=True)
    (log_dir / f"{args.market}.json").write_text(
        json.dumps(
            {"source": source, "candidates": candidates, "kept": kept, "dropped": dropped,
             "min_coverage": args.min_coverage, "start": cfg.data.start, "end": cfg.data.end},
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\ndrop log -> {log_dir / (args.market + '.json')}")

    if args.dry_run:
        print("(dry run: YAML not modified)")
    else:
        write_tickers_into_yaml(Path(args.config), kept)
        print(f"wrote {len(kept)} tickers into {args.config}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
