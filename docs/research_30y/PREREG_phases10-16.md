# Pre-registration: 30-year phases 10–16 (prediction + profit reliability)

Written and committed **2026-12-06, before any phase 10–16 result exists**.
Branch `research/30y-historical-data`. Exploratory: not part of the frozen study
(RAC-IMPLEMENTATION.MD Sections 5–9 are untouched; every change is a new, default-off
option used only by new configs).

What is already known (phases 6–9, `us_30y` and `us_30y_pit`), and therefore NOT
evidence for anything below:
- C2 ACI coverage 0.894 overall, but 0.848 in the narrowest-interval quintile and
  0.930 in the widest.
- Forecast direction hit 0.52, corr(signed forecast, net return) 0.04.
- The logistic P(profit) did not beat the base rate (Brier 0.2525 vs 0.2506).
- Wider intervals / more volatile spreads had better after-cost outcomes.

Honest limitation: the same 1996–2026 data was used for phases 6–9, so there is no
untouched period left. Protection against data snooping comes from (1) fixing every variant,
metric and threshold here before running, (2) requiring every claim to hold on BOTH
universes (`us_30y`, 69 names, and `us_30y_pit`, 56 names that were S&P 500 members in 1996),
and (3) reporting every variant, including the ones that fail.

## Variants (walk-forward reruns; all other settings = frozen `us.yaml`)

| id | config | conformal score | forecaster |
|---|---|---|---|
| V0 | `us_30y` (exists) | abs residual | ols_z + shrink |
| V1 | `us_30y_vn` | **vol-normalised** | ols_z + shrink |
| V2 | `us_30y_vn_ridge` | vol-normalised | ridge + shrink |
| V3 | `us_30y_vn_rf` | vol-normalised | rf + shrink |
| V1p | `us_30y_pit_vn` | vol-normalised | ols_z + shrink |
| Vbp | `us_30y_pit_vn_<best>` | vol-normalised | best of V1–V3 by H2 on us_30y, only if not ols_z |

Vol-normalised score: `r = |y − ŷ| / σ_t`, where `σ_t` = the trailing 20-day standard deviation
of daily spread changes at the forecast origin (`spread_volatility`, already computed from
data up to t). Interval: `ŷ ± q·σ_t`, where `q` is the same finite-sample ACI quantile of the
normalised scores. The gate uses the same scale. No new parameter.

## H1: prediction-interval reliability (phase 11)
Measured on C2 ACI over all matured trading-window forecasts.
- **H1a** overall coverage in [0.885, 0.915].
- **H1b** conditional-coverage spread = max − min coverage across quintiles of
  `spread_volatility` (a binning variable that is the same for every variant) is at most
  **half** of V0's spread on the same universe.
- Reported without a criterion: coverage per regime, per period, and in the COVID crash
  (2020-02-19..2020-03-23); mean width.
H1 passes only if H1a and H1b both hold for V1 on `us_30y` AND for V1p on `us_30y_pit`.

## H2: forecast skill (phase 10)
On matured trading-window forecasts (the point forecast is the same in every conformal mode):
- out-of-sample R² against the zero forecast, `1 − Σ(y−ŷ)² / Σy²`;
- direction hit rate (rows with ŷ ≠ 0) with a one-sided binomial test against 0.5;
- MAE.
**H2 passes** for a forecaster if OOS R² > 0 AND the hit rate is > 0.5 with p < 0.05, on both
universes. "Best" = highest OOS R² on `us_30y`.

## H3: profit reliability (phases 12–13)
Unit: every gate-ruled z-signal of strategy A3 in a run. Label: counterfactual net
(after-cost) return > 0. Features (known at signal time only): |z|, signed forecast, gate
margin, interval width, cost buffer, alpha_t, spread volatility, volatility/cost ratio,
width/cost ratio, regime dummies, and the pair's formation statistics (half-life,
correlation, cointegration p-value, beta, beta CV).

Walk-forward: the model scoring window w is trained on signals dated before
`trade_start(w) − (max_hold + 2)` business days, so every training outcome was known.
Candidates: logistic regression, random forest, histogram gradient boosting, each with
sigmoid and with isotonic calibration (6 models; fixed hyper-parameters in
`configs/history_audit.yaml`, never tuned). **Primary model = nested selection**: in each
window, the candidate with the lowest Brier on the most recent 30% of the training signals
(fitted on the earlier 70%, with the same embargo between them) is refitted on all training
signals and used. All 6 candidates are also reported.
- **H3a** Brier skill score of the primary model against the training base rate > 0.
- **H3b** realised win rate in the top quintile of predicted P > realised win rate in the
  bottom quintile.
H3 passes only if H3a and H3b both hold on V1 and on V1p.

## H4: decision engine (phase 14)
For each signal: **TRADE** (BUY_SPREAD for a long-spread signal, SELL_SPREAD for a short-spread
signal) only if all three hold, otherwise **NO_TRADE**:
1. P(profit) from the primary model > 0.50;
2. expected net return > 0, from a histogram gradient-boosting regressor fitted the same
   walk-forward, embargoed way;
3. the forecast does not contradict the trade: signed ŷ ≥ 0.

- **H4** the mean net return of TRADE signals is > 0 with a one-sided t-test p < 0.05, AND it
  is above the mean over all signals, on both V1 and V1p.
Compared against: all signals (A0-like), the A3 conformal gate, and P > 0.5 alone.

Per-pair ("two-stock") reliability: for every pair with at least 20 out-of-sample signals,
report n, the realised win rate, Brier and the base-rate Brier. Descriptive only; no pair is
selected from this table.

## What happens with the result
- Every hypothesis is reported pass or fail, with the numbers.
- If H3 or H4 fails, the system's honest output is NO_TRADE, and the paper reports that
  profit reliability is not achievable with these features.
- Nothing in this file is changed after the first phase 10–16 result is printed. Any
  later idea is a new, separately dated pre-registration.

---

## Addendum A (2026-12-06, written before ANY phase 10–16 result was printed)

**Question (from the user):** does using 30 years hurt reliability, and would 15 years give a
more reliable confidence value?

**Fact that frames it:** pair selection, the forecaster and the HMM are always fitted on the
last 504 trading days, and conformal calibration on the last 126, so no model sees 30 years
at once. The only component trained on the whole past is the P(profit) model, which uses
every earlier closed signal.

**Variant 15Y:** identical to the primary profit model, except each window's training signals
are restricted to the last 15 calendar years before the embargo cutoff
(`profit.train_years: 15`).

**Evaluation (A1):** both the expanding ("30Y") and the 15Y models are scored on the SAME
signals: those dated on or after **2011-09-09**, the start of window W26, which is the
trading-window start nearest to 15 years before the last window end (2026-09-22). The H3a,
H3b and H4 criteria apply unchanged.

- **A1 passes** if 15Y has a higher Brier skill score than 30Y on that common test set on
  BOTH V1 and V1p, AND 15Y itself passes H3a. Otherwise the answer is "a shorter history does
  not make the profit probability more reliable".
- Reported alongside, without a criterion: C2 coverage and conditional spread restricted to
  the same last 15 years for every variant.

The test period is fixed here and is not moved after seeing results.

---

## Addendum B (2026-12-06, before any Addendum B result exists)

**Question (from the user):** does a more meaningful profit label make P(profit) reliable,
and what are the Regime-ACI (C3) confidence values per signal?

Known before writing this (used only to design the rule, not to choose labels by their
returns): for A5 signals in `us_30y`, 25.9% of counterfactual trades exit by convergence,
71.1% by max_hold, 3.0% at window end.

**Runs:** V0, the abs-score runs `us_30y` (69 names) and `us_30y_pit` (56 names). V1 is not
used because vol-normalisation failed H1b. **Signals:** gate-ruled z-signals of
**A5_racspt** (the full RAC-SPT). **Interval / alpha features:** from the **regime_aci (C3)**
forecasts. Everything else (features, 6 candidates, nested selection, embargo, regressor)
is unchanged from H3/H4.

**Labels** (each a separate model, both reported):
- **L1 meaningful profit:** counterfactual net return > one extra round-trip cost,
  `2*c_leg + c_slip` = 0.0012 (from the run config). The trade must earn its cost twice.
- **L2 convergence:** the counterfactual trade exits because the z-score converged
  (`counterfactual_exit == "convergence"`), not by time-out or stop.

**Decision rule (per label):** TRADE (BUY_SPREAD / SELL_SPREAD by signal side) only if
P(label) > the training base rate of that label (known at the window start), AND the
expected net return > 0, AND signed ŷ ≥ 0. Otherwise NO_TRADE.

**Hypotheses** (each must hold on BOTH universes):
- **B1 (per label)** Brier skill score of the primary model vs the training base rate > 0, AND
  win rate of the label in the top predicted-P quintile > the bottom quintile.
- **B2 (per label)** TRADE signals: mean net return > 0 with a one-sided t-test p < 0.05, AND
  above the mean over all signals.

The labels and the 0.0012 margin are fixed here. If both labels fail, P(profit) is
reported as not reliable, the decision stays NO_TRADE, and no further label is tried on
this data without a new dated addendum.

**Regime-ACI confidence value per signal** (reported for every signal, no criterion):
- the C3 90% interval issued that day;
- alpha_t of the signal's regime group;
- the C3 coverage in that regime over all forecasts that had **matured before** the signal
  date (expanding, strictly past data), and its count n.
