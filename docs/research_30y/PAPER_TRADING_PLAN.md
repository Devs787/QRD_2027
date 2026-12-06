# Step 9 — Paper-trading plan (PROPOSAL, not started)

Status: design only. Nothing here runs, places orders, or connects to a broker.
Implementation starts only after the owner approves this plan and the open decisions
at the bottom.

## 0. What paper trading can and cannot tell us

The frozen A5 strategy took **73 trades in 28 years** (~2.6 a year) on us_30y. Six
months of paper trading will therefore produce about **1–2 trades**. That is far too few
to say anything about profitability, in either direction. What it *can* test is
calibration, because every pair produces a forecast every day: 10 pairs × 126 days ≈
1,260 interval forecasts per window. The primary paper-trading question is therefore:

> Do the frozen Regime-ACI 90% intervals cover ~90% out of sample, overall and per
> regime, on data that did not exist when the strategy was frozen?

Profitability results are recorded and reported, but must not be interpreted until the
pre-registered minimum sample (Section 6) is reached.

## 1. Freeze

| Item | Frozen value |
|---|---|
| Strategy | `A5_racspt`, conformal mode `regime_aci` |
| Config | `configs/paper/us_30y_pt_v1.yaml` = verbatim copy of `configs/us_30y_xbase.yaml` (Step 5 base costs, 1-day delay) |
| Code | the git commit tagged `paper-v1` |
| Manifest | `ledger/MANIFEST.json`: sha256 of the config, git commit, data-source description, start date. Written once. |

The daily job recomputes the config hash and the commit, and **refuses to run** if either
differs from the manifest. Any change to code or config means a new version (`v2`) with
a new ledger, and the v1 ledger is closed, not edited.

**No retraining on the evaluation period.** The frozen protocol refits pairs, forecast
model, conformal calibration and HMM every 126 trading days on the preceding 504 days.
Paper trading follows exactly that schedule with the same code. That is the strategy
as specified, not tuning. Nothing is refit off-schedule, and no setting is changed in
response to paper results. ACI's alpha update and the rolling z-score are part of the
frozen model and run daily as they do in the backtest.

## 2. Daily cycle (after the US close, one run per trading day t)

1. **Fetch** adjusted closes for the universe and `^GSPC` up to t. Save the raw
   download as `ledger/snapshots/t.csv` with its sha256.
2. **Validate** (Section 4). Any failure: log it, write no predictions, exit non-zero.
3. **Forecast** for each active pair, with data up to t only: z, ŷ, 90% interval,
   gate interval, filtered regime and probabilities, α_t, past-only regime coverage.
4. **Decide** BUY_SPREAD / SELL_SPREAD / NO_TRADE with the frozen rule and record the
   reason (no signal, gate rejected, in position, blocked after stop, ...).
5. **Append** one row per (t, pair), *including every NO_TRADE*, to the predictions
   ledger.
6. **Settle** earlier records whose information is now known: a fill at t's close for
   decisions taken at t−1 (1-day delay), exits, and interval targets maturing at t
   (h = 5). These go to the separate fills and outcomes ledgers; prediction rows are
   never touched.

## 3. Records (append-only)

`predictions` (one row per date × pair, written at t, never changed):
`prediction_id, date, window, pair, beta, z, y_hat, lower_90, upper_90, gate_lower,
gate_upper, regime, p_bull, p_sideways, p_bear, alpha_t, regime_past_coverage,
regime_past_n, p_profit, expected_net_return, est_cost_round_trip, est_borrow,
decision, reason, config_sha, commit, snapshot_sha`

`fills` (written at t+1): `prediction_id, fill_date, side, weight, price_a, price_b,
cost_side`. The hypothetical fill is the close of t+1, the same as the backtest's
1-day delay.

`outcomes` (written when known): `prediction_id, matured_date, target, covered`
(interval outcome, h = 5), and for trades `exit_decision_date, exit_fill_date,
exit_price_a, exit_price_b, gross_return, cost_trading, cost_borrow, net_return,
exit_reason`.

`p_profit` is recorded for transparency, but it **is not better than the base rate**
(H3a/H4 failed). The plan does not claim it is informative.

## 4. Validation, duplicates, immutability

- **Data checks:** t is a NYSE trading day; t is after the last ledger date; no
  missing closes; no |daily return| > the audit threshold without a recorded corporate
  action; history up to t−1 matches the previous snapshot (a vendor revision is logged
  and flagged, and the past is never silently rewritten).
- **Duplicates:** `(date, pair)` is unique in predictions; `prediction_id` is unique in
  fills and outcomes; a second run for the same t is refused, not merged.
- **Immutability:** each day writes new files only (`ledger/predictions/t.csv`) and
  sets them read-only. A hash chain (`ledger/chain.csv`: date, file sha256, previous
  link's sha256) makes any later edit detectable. The ledger is committed to git daily
  on a dedicated branch, so the history is externally timestamped.
- **Logging:** `ledger/logs/t.log` holds every step, counts, validation results and
  hashes.

## 5. Tests (before the first live day)

1. **Replay equivalence:** run the daily job day by day over a historical window and
   require its predictions to equal the walk-forward `forecasts.csv` / `events.csv` for
   the same dates (identical z, ŷ, interval, regime, α_t, decision). This proves the
   daily path and the backtest are the same strategy.
2. **No look-ahead:** truncate data at t; the predictions for t must not change when
   later data is appended.
3. **Determinism:** two runs on the same snapshot give byte-identical files.
4. **Immutability:** writing an existing day fails; editing a sealed file breaks the
   hash-chain check.
5. **Duplicates and validation:** planted duplicate rows, missing prices, a holiday
   date and a back-dated run are each rejected.
6. `pytest` and `check_foundation.py` stay green.

## 6. Pre-registered evaluation (fixed before day 1)

- Minimum run: one full trading window (126 trading days) before any interim look at
  P&L; coverage may be monitored for data errors only.
- Primary: PICP of the 90% interval, overall and per regime, with a binomial CI.
- Secondary: realised net return of BUY/SELL decisions vs 0 and vs all signals; Brier
  score of P(profit) vs base rate. Reported with n, and flagged as underpowered while n
  is under 30 trades.
- Nothing in the paper period may be used to change v1.

## 7. Explicitly out of scope

Live orders, broker APIs, real capital, intraday data, and any automatic scheduling
until the owner enables it.

## Open decisions for the owner

1. Universe: `us_30y` (69 names, survivorship-biased) or `us_30y_pit` (56)?
2. Cost scenario for the decision rule: base (recommended) or high?
3. Start date, and the first window boundary to align with.
4. Data source: Yahoo (as in research) or a paid feed; Yahoo revises history.
5. Where the job runs (this machine via cron, or manually each evening).
