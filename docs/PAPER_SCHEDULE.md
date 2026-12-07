# Paper trading v1: daily schedule

Forward evidence for A5 + Regime-ACI (US, 69 names, base costs, 1-day delay), frozen in
`~/QRD_paper` (branch `paper/v1-ledger`, ledger `paper_ledger/v1`, start 2026-12-07).
**Paper only: no orders are placed anywhere.**

## What runs
A user crontab (installed 2026-12-07) runs `scripts/paper_run_pending.py` at 04:17, 07:47,
12:17 and 19:47 IST every day. Each run:
1. reads the last day in the ledger;
2. lists US sessions after it whose close is final (from `^GSPC` history, after 17:00 New York
   time), so holidays are skipped and a live intraday price is never recorded;
3. calls the frozen `paper_daily.py --asof <day>` for each, oldest first, and stops at the
   first failure (the next run retries).
Repeat runs are harmless: nothing due means nothing written. If the laptop was off, missed
sessions are filled in order at the next run.

## Check it
```bash
tail -30 ~/QRD_paper_logs/cron.log                       # what ran, exit codes
ls ~/QRD_paper/paper_ledger/v1/days/                     # one folder per recorded session
python scripts/paper_run_pending.py --dry-run            # what is due now
```

## Monthly summary
A fifth cron line runs `scripts/paper_summary.py` at 08:23 IST on the 1st of each month
(read-only): sessions recorded, decisions, open positions, closed trades (win rate, net,
costs, net/K) and 90% interval coverage by regime. Saved to
`results/paper_forward/summary_<last day>.md`, log in `~/QRD_paper_logs/summary.log`.
Run it any time with `python scripts/paper_summary.py`.

## Stop / change
`crontab -e` and delete the four `paper_run_pending.py` lines (and the `paper_summary.py` line). Do not edit the ledger or the
frozen files by hand: `paper_daily.py` refuses to run if the manifest hashes change.

## Evidence timeline
One session per weekday. The gated strategy trades on roughly 6-8% of days, so a few weeks
give only a handful of trades; several months are needed before forward results can be
summarised. Until then report paper trading as "started 2026-12-07, evidence pending".
