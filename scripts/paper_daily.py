"""Step 9: one paper-trading day (manual; nothing is scheduled; no orders are placed).

    python scripts/paper_daily.py --asof 2026-12-07
    python scripts/paper_daily.py --asof 2026-12-07 --prices p.csv --index i.csv   # offline

Order: manifest check -> data snapshot -> validation -> pairs (selected once per window,
on formation data only) -> forecasts / regimes / decisions -> write-once ledger day.
Any validation error writes nothing and exits 1.
"""

from __future__ import annotations

import argparse
import io
import json
import logging
import sys
import warnings
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from racspt import paper as pp  # noqa: E402
from racspt.pairs import select_pairs  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--asof", required=True)
    ap.add_argument("--paper-config", default="configs/paper/paper_v1.yaml")
    ap.add_argument("--prices", help="offline price snapshot CSV (else download)")
    ap.add_argument("--index", help="offline index snapshot CSV")
    a = ap.parse_args()
    warnings.filterwarnings("ignore")
    asof = pd.Timestamp(a.asof)

    buf = io.StringIO()
    log = logging.getLogger("racspt")
    log.setLevel(logging.INFO)
    for h in (logging.StreamHandler(buf), logging.StreamHandler(sys.stdout)):
        h.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
        log.addHandler(h)

    pc = pp.load_paper_cfg(a.paper_config)
    root = Path(pc["ledger_dir"])
    manifest = json.loads((root / "MANIFEST.json").read_text())
    bad = pp.check_manifest(manifest, Path(a.paper_config), ROOT / "src" / "racspt")
    if bad:
        log.error("REFUSED: %s", "; ".join(bad))
        return 1
    ledger = pp.Ledger(root)
    problems = ledger.verify()
    if problems:
        log.error("REFUSED: ledger integrity: %s", problems)
        return 1
    fz = pp.load_frozen(pc, root)
    cfg = fz.cfg
    tickers = manifest["universe"]

    last = ledger.last_date()
    if last is not None and asof <= last:
        log.error("REFUSED: %s is not after the last ledger day %s", asof.date(), last.date())
        return 1

    # ---- snapshot: one numbered file per ATTEMPT (a failed validation can be retried
    # later, e.g. when the vendor publishes the close; every attempt is kept) -----------
    snap = root / "snapshots"
    snap.mkdir(parents=True, exist_ok=True)
    n_try = len(list(snap.glob(f"{asof.date()}_a*_prices.csv"))) + 1
    sp = snap / f"{asof.date()}_a{n_try}_prices.csv"
    si = snap / f"{asof.date()}_a{n_try}_index.csv"
    if a.prices:
        raw = pd.read_csv(a.prices, index_col=0, parse_dates=True)
        idx_raw = pd.read_csv(a.index, index_col=0, parse_dates=True).iloc[:, 0]
    else:
        from racspt.data import download_index, download_prices
        end = str((asof + pd.Timedelta(days=1)).date())
        raw = download_prices(tickers, start=pc["data_start"], end=end)
        idx_raw = download_index(manifest["index"], start=pc["data_start"], end=end)
    raw = raw.loc[:asof]
    idx_raw = idx_raw.loc[:asof]
    raw.to_csv(sp)
    idx_raw.to_frame().to_csv(si)
    log.info("snapshot attempt %d %s sha %s; index sha %s", n_try, sp.name,
             pp.sha256_path(sp), pp.sha256_path(si))

    panel, index, issues = pp.prepare_snapshot(raw, idx_raw, tickers, cfg.data.ffill_limit)
    prev_files = sorted(p for p in snap.glob("*_prices.csv") if p.name[:10] < str(asof.date()))
    prev = None
    if prev_files:
        pr = pd.read_csv(prev_files[-1], index_col=0, parse_dates=True)
        prev = pr[tickers].dropna(how="any")
    from racspt.features import MAX_LOOKBACK
    need = cfg.windows.formation_days + MAX_LOOKBACK + 1
    if not issues:
        issues = pp.validate_snapshot(panel, index, asof, ledger.last_date(), need, prev,
                                      pc["validation"])
    for i in issues:
        log.info("validation %-8s %s %s", i["severity"], i["check"], i["detail"])
    if any(i["severity"] == "error" for i in issues):
        log.error("REFUSED: validation failed; nothing written to the ledger")
        return 1

    # ---- pairs: selected once, on the first day of each window -------------------------
    w = pp.paper_window(panel.index, pd.Timestamp(pc["start_date"]), asof, cfg)
    pdir = root / "pairs"
    pdir.mkdir(exist_ok=True)
    pf = pdir / f"W{w.idx:02d}.csv"
    if pf.exists():
        table = pd.read_csv(pf)
    else:
        table = select_pairs(panel.iloc[w.form_start:w.form_end], cfg, f"paper W{w.idx}")
        table.to_csv(pf, index=False)
        pf.chmod(0o444)
        log.info("selected pairs for paper window %d on formation %s..%s: %s", w.idx,
                 w.form_start_date.date(), w.form_end_date.date(),
                 ", ".join(table[table["selected"].astype(bool)]
                           .apply(lambda r: f"{r.stock_a}-{r.stock_b}", axis=1)))
    log.info("pair table %s sha %s", pf.name, pp.sha256_path(pf))

    out = pp.run_day(panel, index, asof, pd.Timestamp(pc["start_date"]), table, fz,
                     past_intervals=ledger.read_all("interval_outcomes"))
    p = out["predictions"]
    log.info("window %d day %d: %d pairs, decisions %s", w.idx,
             w.trade_end - w.trade_start, len(p), p["decision"].value_counts().to_dict())
    link = ledger.write_day(asof, out, buf.getvalue())
    print(p[["pair", "zscore", "y_hat", "lower_90", "upper_90", "regime", "alpha_t",
             "status", "decision", "position_after_close", "p_profit"]].to_string(index=False))
    print(f"ledger day {asof.date()} written, chain link {link[:16]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
