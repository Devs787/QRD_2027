"""Record every finished US session that is not yet in the paper ledger, oldest first.

Thin scheduler wrapper around the FROZEN ``~/QRD_paper/scripts/paper_daily.py``; it adds
no trading logic and changes no frozen file. Meant for cron (see docs/PAPER_SCHEDULE.md):

    python scripts/paper_run_pending.py                # run what is due
    python scripts/paper_run_pending.py --dry-run      # only list the due days

Why a wrapper instead of ``paper_daily.py --asof yesterday`` in cron:
  * catch-up: if the machine was off, the missed sessions are recorded in order later;
  * holidays: the session list comes from the index's own price history, so a US market
    holiday is never attempted (it would fail validation and block every later day);
  * no partial bars: a session counts as finished only once New York time is past
    ``--settle`` (default 17:00 ET), so a live intraday price is never recorded.
The first failure stops the loop (the ledger must stay in date order); the next cron
run retries, and every attempt's snapshot is kept by paper_daily.py itself.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import warnings
from datetime import datetime, time
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

PAPER = Path.home() / "QRD_paper"
CONFIG = "configs/paper/paper_v1.yaml"


def finished_sessions(index_ticker: str, after: pd.Timestamp, settle: time) -> list:
    """Trading dates of ``index_ticker`` after ``after`` whose close is final."""
    import yfinance as yf
    warnings.filterwarnings("ignore")
    start = (after - pd.Timedelta(days=10)).date()
    px = yf.download(index_ticker, start=str(start), auto_adjust=True, progress=False)
    if px.empty:
        raise RuntimeError(f"no index data for {index_ticker}")
    now_ny = datetime.now(ZoneInfo("America/New_York"))
    today_ny = pd.Timestamp(now_ny.date())
    days = [pd.Timestamp(d).normalize() for d in px.index]
    done = [d for d in days if d < today_ny or (d == today_ny and now_ny.time() >= settle)]
    return [d for d in done if d > after]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--settle", default="17:00", help="ET time after which a close is final")
    a = ap.parse_args()

    sys.path.insert(0, str(PAPER / "src"))
    from racspt import paper as pp
    pc = pp.load_paper_cfg(str(PAPER / CONFIG))
    root = PAPER / pc["ledger_dir"]
    manifest = json.loads((root / "MANIFEST.json").read_text())
    last = pp.Ledger(root).last_date()
    after = last if last is not None else pd.Timestamp(pc["start_date"]) - pd.Timedelta(days=1)

    hh, mm = map(int, a.settle.split(":"))
    due = finished_sessions(manifest["index"], after, time(hh, mm))
    stamp = datetime.now().isoformat(timespec="seconds")
    print(f"[{stamp}] last ledger day: {last.date() if last is not None else 'none'}; "
          f"due: {[str(d.date()) for d in due] or 'nothing'}")
    if a.dry_run:
        return 0
    for d in due:
        cmd = [sys.executable, "scripts/paper_daily.py", "--asof", str(d.date())]
        r = subprocess.run(cmd, cwd=PAPER)
        print(f"[{datetime.now().isoformat(timespec='seconds')}] {d.date()} exit {r.returncode}")
        if r.returncode != 0:
            print("stopping: ledger days must be written in order; next run retries")
            return r.returncode
    return 0


if __name__ == "__main__":
    sys.exit(main())
