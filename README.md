# RAC-SPT — Regime-Aware Conformal Selective Pairs Trading

QRD 2027 (IIT Bombay) contributed paper. Spec: [RAC-IMPLEMENTATION.MD](RAC-IMPLEMENTATION.MD).

Uncertainty-gated execution for pairs trading: an ML model forecasts the h-day spread
change, adaptive conformal prediction wraps it in a calibrated interval, and a trade is
taken only if the whole interval clears the transaction-cost buffer in the
mean-reversion direction. Positions are sized by interval width and market regime.

## Setup
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pytest                              # 72 tests
python scripts/check_foundation.py  # 11 end-to-end invariant checks
```

`check_foundation.py` is the gate to run **before and after any change to
`src/racspt/`**. It verifies that configs parse, cached data still matches the SHA-256
recorded below, cleaning leaves no NaNs, the panel and index share one calendar, the
window grid tiles correctly with full warm-up, the calibration block matures inside the
formation window, forecasts are immune to future price perturbations, two identical runs
agree bit for bit, ACI adapts while split does not, and the prototype is never imported.

## Progress log
| Date | Milestone | Status |
|---|---|---|
| 2026-12-01 | M0 — setup | done |
| 2026-12-02 | M1 — data | done |
| 2026-12-02 | M2 — pairs per window | done |
| 2026-12-02 | M3 — features / forecaster / conformal C1,C2 | done |
| 2026-12-02 | M4 — strategy / backtest / metrics | done |
| 2026-12-02 | M5 — walk-forward + RQ0 gate | **done — NO-GO**, see [results/M5_GATE_VERDICT.md](results/M5_GATE_VERDICT.md) |
| 2026-12-02 | M6 — regime, C3, A5 | done — RQ1 positive, RQ3 negative; see [results/M6_REGIME_RESULTS.md](results/M6_REGIME_RESULTS.md) |
| 2026-12-05 | M7 — sensitivity & statistics | done — 22 pre-registered predictions, 16 supported / 6 falsified; see [paper/c2_coverage_investigation.md](paper/c2_coverage_investigation.md) |
| 2026-12-05 | M8 — freeze, hold-out, figures | code frozen at tag `v1.0-frozen` ([paper/FREEZE.md](paper/FREEZE.md)); hold-out: `scripts/run_holdout.py` then `scripts/evaluate_holdout.py` |

## Data

### Universes (spec Section 9)
Current index constituents, kept only if they cover >= 98% of the modal trading calendar
since 2014-01-01. **Survivorship bias is therefore present and is disclosed in the
paper**; so is listing-date bias, which is what every drop below actually is.

| Market | Source | Candidates | Kept | Dropped |
|---|---|---|---|---|
| India | Wikipedia NIFTY 50 + NIFTY Next 50 (union = NIFTY 100)* | 100 | **79** | 21 |
| US | Wikipedia "S&P 100" components table | 101 | **95** | 6 |

\* The authoritative source is NSE's `ind_nifty100list.csv`; its CDN rate-limits
non-browser clients and timed out repeatedly, so `scripts/build_universe.py` falls back
to the two Wikipedia tables whose union *is* the NIFTY 100 by definition. Full drop logs:
`results/universe/{india,us}.json`.

Reproduce with:
```bash
python scripts/build_universe.py --market india --config configs/india.yaml
python scripts/build_universe.py --market us    --config configs/us.yaml
python scripts/download_data.py  --config configs/india.yaml
python scripts/download_data.py  --config configs/us.yaml
python scripts/make_synthetic.py --config configs/synthetic.yaml
```

### Checksums
Yahoo restates history, so results are reproduced from these cached bytes, not re-fetched.

**Baseline re-downloaded 2026-12-05.** The 2026-12-02 cache was not available on this
machine, so `india.csv` and `us.csv` were downloaded again. Shapes and date ranges are
identical, but Yahoo had restated adjusted closes, so the hashes changed (old: `1504f066…`
and `aea2d08b…`). The index and synthetic files matched the old hashes exactly. Any result
produced before this date came from the old bytes and is not directly comparable.

**Reproducibility verified 2026-12-05.** After the pair-cache fix, every pair table
(india 18, us 19, india_5y 3, us_5y 3 windows) was rebuilt from scratch and all four
walk-forwards rerun. All 43 pair tables and all 32 walk-forward output files were
bit-identical to the previous run. Hold-out windows stayed untouched (no pair tables, no
result dates inside them).

| File | Rows | Cols | Date range | SHA-256 |
|---|---|---|---|---|
| `data/raw/india.csv` | 3183 | 79 | 2014-01-01 .. 2026-11-27 | `d1a1ea9d41265bdcaeb449c00bc6cd0309658307e238c8fbbb77293711a23a19` |
| `data/raw/india_index.csv` | 3170 | 1 | 2014-01-02 .. 2026-11-27 | `7584f87dcb1b6b5b6e8e68c4fe58fde50febb607086058baf488b5ea2721204d` |
| `data/raw/us.csv` | 3246 | 95 | 2014-01-02 .. 2026-11-27 | `7d45d1bbf1ac1c4d5beb9fd6940e8dcb2317f92b129cb3e7222e532065f6f07c` |
| `data/raw/us_index.csv` | 3246 | 1 | 2014-01-02 .. 2026-11-27 | `dd45df4bd291b5910f1b0088b8d8a1566111e75e472dcb340d96d6ac293ab6ef` |
| `data/raw/synthetic.csv` | 3000 | 18 | 2014-01-01 .. 2025-07-01 | `e66665a3c9be59ca5156ba95cfc16967332c39de067bc125da01676c56785461` |
| `data/raw/synthetic_index.csv` | 3000 | 1 | 2014-01-01 .. 2025-07-01 | `785b9307ea692620d076816c8384e0b9541f16d3e805c2e5d03c1f1565076d80` |

### Known data quirks
* `^NSEI` is missing **13 days** on which NIFTY constituents traded (2014-01-01, some
  special sessions). `racspt.data.align_index_to_panel` reindexes the index onto the
  panel calendar and forward-fills: the last published level is what an observer had at
  that close, so this is past information, not look-ahead. `^GSPC` aligns exactly.
* Cleaning forward-fills only NaN runs of length <= 3 (`_ffill_short_gaps`), and **never**
  back-fills. India needed 2 filled cells; the US panel needed none.


## Window grid

| Market | Windows | Visible (holdout hidden) | First trading day |
|---|---|---|---|
| India | 20 | 18 | 2016-05-24 |
| US | 21 | 19 | 2016-04-29 |
| Synthetic | 19 | 19 | 2016-03-30 |

The first formation window starts at row 81, not row 0, so that every window has the full
81-day feature warm-up behind it. Without that reservation the first window trains on
~425 rows instead of 504 (-16%) and its metrics are not comparable with the rest. Cost:
one window per market.

## Deviations from the spec (all made before any strategy results existed)

1. **`min_corr` 0.5 -> 0.3** (`configs/*.yaml`, approved 2026-12-02). Indian daily-return
   correlations are low (median 0.21-0.34 per window), so rho >= 0.5 admitted only 81 of
   3081 candidates and India selected a median of **3** pairs against K=10, with one
   window selecting **none**. Spec 5.2 describes correlation as a speed pre-filter ahead
   of the cointegration test, not part of the claim. `beta_cv_max` stays at the written
   0.30. Final result on the corrected window grid: **India median 8.5 (min 4), US median
   10.0 (min 9)**.

2. **`beta_stability_cv` denominator.** Now the full-window beta, which is spec 5.2.5's
   literal `CV = std(beta_blocks) / |beta|`. The first implementation used the mean of the
   block betas. The fix alone took India W00 from 1 to 7 eligible pairs. `ddof=1`
   (sample std) is used; with 4 blocks that is 1.155x the population figure, so the
   choice is disclosed rather than silent.

3. **Calibration block shifted `h` rows earlier** (`src/racspt/forecast.py`). Spec 5.4
   says the block is "the last 126 rows of F", but the last row's target is
   `s_508 - s_503` and row 508 is in the **trading** window: `h` calibration residuals
   would be computed from prices that did not exist at the end of F. The repo's
   no-look-ahead test fails on the literal reading. Spec 5.4's own clause "only rows
   whose targets mature inside F" and the maturity rule of 5.5 both say those rows are
   not yet scorable. Split is now train 368 / gap 5 / calibrate 126 / drop 5; the
   calibration set keeps its full size and 5 training rows are given up.

4. **First window starts after the feature warm-up** (approved 2026-12-02), costing one
   window per market. See the window-grid table above.

5. **The gate's confidence level is separate from the calibration level** (approved
   2026-12-02). `conformal.alpha` = 0.10 still drives RQ1/RQ3 coverage, unchanged. The
   trading rule now reads the *same* residuals at `conformal.alpha_gate` = 0.50.
   Measured reason: at alpha = 0.10 the conformal half-width q is ~0.070 in log-spread
   units against a cost buffer C of ~0.004 (18x) and a largest-ever forecast of ~0.052,
   so the gate required the forecast to exceed the model's own 90% uncertainty band and
   accepted **0%** of India's signals and **1.1%** of the US's. At a 50% interval,
   acceptance is 10% (India) / 21% (US). The decision-relevant confidence level is an
   economic choice, not a statistical convention -- Lekeufack et al.'s conformal decision
   theory calibrates its threshold to a loss target for the same reason. alpha_gate is
   swept over {0.1, 0.3, 0.5, 0.7} in RQ4.

6. **A z-signal event is a crossing, and the event universe is strategy-independent**
   (2026-12-02, bug fix). Events were logged only while a pair was flat, so the set
   depended on the strategy: A0 held positions and saw 180 events while A3 abstained,
   stayed flat and saw 323. Rejection rates had different denominators, and spec Section
   7's placebo ("accept with probability = A3's acceptance rate") was undefined across
   two different event sets. An event is now a **crossing** (today `|z| >= z_entry`,
   yesterday below), computed from z alone, and every strategy records a status per
   event: `accepted`, `rejected_gate`, `in_position` or `blocked_stop`. All strategies
   now see an identical 202 events on the India test windows. Side effect: a pair that
   exits on `max_hold` while still stretched no longer re-enters the next day -- it must
   cross the threshold again. "Crossing" is the spec's own word (6.4), and this also
   stops one long divergence being counted as many events.

## Bugs found and fixed during the foundation pass

* **Formation/trading boundary resolved by count, not date.** A pair frame starts
  `MAX_LOOKBACK` rows before its formation window for feature warm-up, so slicing
  `frame.iloc[:n_formation_rows]` slid the whole split backwards and the backtest traded
  days the model had trained on (2 days on synthetic; up to 81 where more history
  exists). `pair_window_positions` now resolves the boundary by date and asserts the
  first and last traded day equal the window's own dates.
* **Calibration residuals leaked `h` future targets.** See deviation 3.
* **Panel and index calendars could disagree.** `pairs_report.py` cut its window grid on
  3183 India rows while the foundation check cut its on 3182, so M2 would have selected
  pairs for windows the backtest never traded. `data.load_market` is now the single entry
  point (read cache -> clean -> trim to shared calendar) and every script uses it.
* **The M2 planted-pairs test asserted 100% recall** and passed only by luck on one
  window. It now asserts what is actually true and must hold: **precision = 1.0** (0
  false positives in 76 selections across 19 windows) plus monotonically decreasing
  recall with half-life (19, 18, 15, 12, 8, 4 of 19 windows for half-lives 4.3 -> 34.3
  days).
* Minor: dead `min_rows` parameter removed; a mutable `{}` dataclass default that would
  have been shared across markets replaced with `default_factory`; the hidden 60/5/10-day
  feature windows given names (spec rule 4); `MAX_LOOKBACK` now derived rather than
  hardcoded.

## M2 results (final window grid)

| Market | Windows | Pairs/window min-median-max | Windows below K=10 | Median half-life | Median beta |
|---|---|---|---|---|---|
| India | 18 | 4 / **8.5** / 10 | 10 of 18 | 11.6 d | 0.90 |
| US | 19 | 9 / **10.0** / 10 | 1 of 19 | 11.7 d | 1.03 |

Where candidates die (pooled): cointegration p > 0.05 ~80%, beta <= 0 12-16%,
beta-CV > 0.30 4-6%.

Median half-life of traded pairs is ~11.6 days against a forecast horizon h = 5 and
`max_hold` = 5, so most positions exit on the time stop with the spread only partly
reverted: only **26%** of z-signals converge to |z| <= 0.5 within 5 days (55% within 10,
median 9 days). The RQ4 sweep over h in {1, 5, 10} addresses this; the headline stays at
the pre-registered h = 5. Separately, `z_stop` = 4.0 fires on **0.0-0.1%** of events, so
the stop-loss is effectively inactive and should not be presented as risk management.

## Prior art

See [paper/prior_art.md](paper/prior_art.md). Headline: the interval-clears-threshold
**gate itself is prior art** (Lekeufack et al. 2023 abstain when the interval contains
zero), and **interval-width position sizing has been pre-registered and found not to beat
naive leverage** (Ryan 2026, arXiv:2608.01494) -- which is exactly the A3 -> A4 step. The
novelty claim has been narrowed accordingly; the revised sentence is in that file.

## Notes for the paper's method section

* Engle-Granger loses power as the spread slows. On the synthetic universe the planted
  pairs with half-lives of 23 and 34 days (phi = 0.97, 0.98) frequently fail at p <= 0.05
  over a 504-day window, while those with half-lives of 4-10 days always pass. Detection
  is therefore biased toward fast-reverting pairs.
* The selected pairs do **not** survive FDR control: the worst BH q-value among traded
  pairs is 0.995 (India) with `use_bh: false`, as the spec's default intends. This must be
  stated, with the BH-filtered variant reported as the spec's sensitivity check.

### M7 — cross-market replication + RQ4 sensitivity (2026-12-02)

Six markets (india, us, ftse, tsx, dax, asx), 19 windows each, hold-out sealed.
Full write-up: `results/M7_CROSSMARKET_SENSITIVITY.md`.

- **RQ0 NO-GO replicates.** Pooled 5,646 events, difference -0.000508, p = 0.809;
  4/6 markets positive (sign test p = 0.688). Synthetic positive control gives
  +0.0050, p = 0.0002, so the test has power.
- **RQ1 partly positive.** C2 (ACI) reduces |coverage error| in 4/6 markets, mean
  0.0101 -> 0.0079, but intervals are wider in 6/6 and C1 wins on interval score in 6/6.
- **RQ3 negative.** C3 (regime-ACI) beats C2 in 1/6 markets. Sample starvation:
  median cell n 79-82 vs 126, and `n_min_regime=30` < the 49 that alpha=0.10 requires.
- **RQ4.** RQ0 is never significantly positive in any of 48 arms (min p = 0.070, and that
  arm is negative). A3's Sharpe sign flips across arms. `alpha_gate=0.5` and
  `ols_z+shrink` are each best-in-grid — both were chosen post-hoc, now disclosed as arms.
  Coverage error degrades monotonically in h. `sticky_prior` changes nothing but C3.

**Bug fixed (reporting only):** `P_random` showed `n_trades=0` in all markets while
carrying non-zero returns — the placebo branch never appended its trade ledger. All
Sharpes bit-identical after the fix.

### M7b — feasibility condition (2026-12-02)

Post-hoc derivation explaining the RQ0 null. `src/racspt/feasibility.py`,
`scripts/run_feasibility.py`, write-up `results/M7b_FEASIBILITY.md`,
figure `paper/figures/fig_feasibility.png`.

The gate accepts when `|yhat| > q + C`. Writing the barrier in residual-scale units
gives `tau = z + C/sigma_e`, and the skill needed for a kappa-sigma forecast to clear it
is `R^2_req = tau^2 / (kappa^2 + tau^2)`.

- **Required R^2 = 0.063-0.071** (kappa=3) across all six markets, vs an attainable
  ceiling of 0.0006 (**112x short**) and our best model's 0.0123 (**5x short**).
- tau varies only 0.777-0.828 across six markets because it is dominated by z, a
  constant of the method — which is why the null replicated everywhere.
- **Costs are 13-19% of the barrier**; the conformal width is the rest. A frictionless
  market would not fix this.
- At attainable skill the gate should accept ~1e-219 of signals; it accepts 1.7-4.7%.
  So acceptance is driven by low volatility (narrow intervals), not skill —
  **the gate is a volatility filter**, confirming the independently measured
  corr(accept, width) = -0.12 to -0.18.

Caveat: 5x against our best forecaster is a quantified gap, not an impossibility proof.
The claim is scoped to 5-day equity pair spreads at these parameters.
