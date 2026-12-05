# Why C2 (ACI) undercovers: investigation and RQ4.1 hypotheses

*Written 2026-12-05, before any γ-sensitivity result existed. Sections 1–4 describe the
baseline. Section 5 states the RQ4.1 predictions and is committed before the sweep runs,
so the git history shows they were not fitted to its results.*

**Inputs:** `results/india/`, `results/us/` produced at commit `b0aa6cf` (13-year baseline,
`configs/india.yaml` and `configs/us.yaml` unchanged; data SHA-256 in `data_sha.txt`).
**Reproduce:** `python scripts/c2_coverage.py --markets india us` (read-only; output in
`results/diagnostics/c2_coverage.txt`).

## 1. The question

Over the development windows, C2 (ACI, α = 0.10, γ = 0.01) covers 89.2% (India) and
88.9% (US) of matured 5-day spread changes, against a nominal 90%. C2 beats C1 (split:
88.7%, 88.4%) but does not reach the target. Before any parameter is varied, we ask
whether this is a bug, noise or a property of the setting.

## 2. Method

All checks use the saved `forecasts.csv`: one row per (pair, window, trading day,
interval mode), restricted to rows whose target has matured. Nothing is re-run.

| # | Check | How |
|---|---|---|
| 1 | Is coverage computed correctly? | Recompute `lower ≤ target ≤ upper` and compare with the stored flag |
| 2 | Is undercoverage concentrated in some windows? | Coverage per walk-forward window, C1 vs C2 |
| 3 | Is it regime-specific? | Coverage by filtered regime label at the forecast origin |
| 4 | Does α follow the ACI rule? | For each step, check α_{t+1} = clip(α_t + γ(α − err_{t−h}), α_min, α_max), where err is the miss of the forecast maturing that day |
| 5 | Is the calibration set full? | Distribution of `cal_n`; share of infinite intervals |
| 6 | Is the shortfall statistically real? | 95% CI of coverage by resampling whole pair-windows (10,000 draws, config seed). Daily 5-day targets overlap, so rows are not independent |
| + | Where in the window does it happen? | Coverage by days since the window opened |
| + | Has the error scale shifted? | Per pair-window: realised 90th percentile of \|error\| in trading ÷ the calibration quantile q on day 0 |

## 3. Findings

| # | India | US | Reading |
|---|---|---|---|
| 1 | 0 mismatches in 17,666 rows | 0 in 22,869 | Coverage computation is correct |
| 2 | C2 < 90% in 13/18 windows; C2 ≥ C1 in 12/18 | 15/19; 9/19 | Broad, not a few bad windows |
| 3 | bear 89.4, bull 89.6, sideways 88.7% | 88.6, 89.8, 88.3% | Present in every regime; worst in sideways |
| 4 | 100% of 16,936 steps match the rule | 100% of 21,924 | ACI is implemented exactly as specified |
| 5 | `cal_n` = 126 always; 0% infinite | same | The calibration set is always full |
| 6 | C2 CI [88.7, 89.7]% | [88.4, 89.4]% | **90% lies outside the CI: the shortfall is real.** C1 and C3 CIs also exclude 90% |

**Mechanism, part 1: the baseline (C1) is not exchangeable.** Under exchangeability, the
finite-sample quantile used here (k = ⌈(n+1)(1−α)⌉ with n = 126) guarantees coverage of at
least 115/127 = 90.55%. C1 achieves 88.7% / 88.4%, about 2 points short. So the residuals
in the calibration block (the last 126 formation days) are not a representative sample of
trading-window errors:

- **India:** realised trading errors exceed the calibration quantile, with a median ratio
  of 1.049. 55% of 146 pair-windows have a ratio above 1.
- **US:** the median ratio is 0.984 with no level shift, but the ratio scatters across
  pair-windows. Coverage is concave in the scale ratio near the 90% point, so a
  mismatch in either direction lowers average coverage even when it is unbiased.

**Mechanism, part 2: ACI corrects in the right direction, but too slowly to matter.**
With a miss rate of about 11%, the expected α drift is γ(α − miss) ≈ −0.0001 per step,
i.e. −0.010 (India) / −0.014 (US) over a whole 126-day window. α starts at 0.10 in every
pair-window, and feedback is delayed h = 5 steps. The effect is visible but small:

- In India the C2 − C1 gap opens only after day 50 (by then mean α ≈ 0.092) and reaches
  +1.4 points in days 50–74.
- Over the whole sample C2 recovers about 0.5 points of the roughly 2-point shortfall.

**Theory agrees.** The ACI long-run bound (Gibbs & Candès, 2021),
|miss rate − α| ≤ (max(α, 1−α) + γ)/(γT), equals 0.75 for T = 121 steps. Because every
pair-window restarts the procedure, ACI's asymptotic guarantee never applies in this
design.

## 4. Conclusions for RQ1/RQ3

1. Coverage is computed correctly and ACI is implemented exactly as specified (checks 1, 4, 5).
2. The undercoverage is statistically real (check 6). It is caused by non-exchangeability
   between the formation calibration block and the trading window, not by the ACI update.
3. C2 improves on C1 consistently in direction but modestly in size (+0.5 points).
   Within 126-step runs, γ = 0.01 is too small to close a 2-point gap.
4. C3 (regime-conditional) does not improve on C2 overall. It helps in US bear regimes
   (88.6 → 89.2%) and hurts in bull regimes (89.8 → 88.8%).
5. Nominal 90% is a marginal (overall) target. Per-window and per-regime coverage
   fluctuate around it (window standard deviation 1.5–2.2 points), as expected.

**Limitations.** The two mechanisms are diagnosed, not proven: the scale-ratio check uses
day-0 q and an in-sample realised quantile. The analysis covers the 13-year development
windows only; the hold-out is untouched.

## 5. RQ4.1 (γ sensitivity): predictions stated before the run

**Design (spec Section 2, RQ4, unchanged):** γ ∈ {0.005, 0.01, 0.05}, everything else at
the Section 9 defaults, the same pair tables, both markets. The headline stays γ = 0.01
whatever the sweep shows. The sweep is sensitivity only and is never used to choose a
configuration. Results go to `results/sensitivity/<market>/`.

Predictions, derived from Section 3 (the α drift is proportional to γ):

| ID | Prediction | Falsified if |
|---|---|---|
| G1 | C2 \|coverage error\| decreases as γ increases, in both markets: \|err(0.05)\| < \|err(0.01)\| < \|err(0.005)\| | The ordering fails in either market |
| G2 | C2 MPIW increases with γ (faster widening after misses) | MPIW at γ = 0.05 ≤ MPIW at γ = 0.01 in either market |
| G3 | C1 (split) metrics are identical across all γ (control: γ does not enter C1) | Any C1 number differs |
| G4 | At γ = 0.05 C2 still does not fully reach 90% within a window (drift ≈ 0.05 × −0.01 × 121 ≈ −0.06 in α, which the 5-day delay and the restart blunt). C2 coverage error stays negative | C2 coverage ≥ 90% at γ = 0.05 in either market |
| G5 | The RQ0 selection result does not become significant at any γ: the forecast is unchanged and only interval widths move | The trade-level CI excludes zero at any γ |

No prediction is made for the interval score (it trades width against misses in a way
the diagnostics do not pin down). It will be reported as exploratory.

## 6. RQ4.1 results (added after the run; Section 5 is unchanged)

**Run:** `python scripts/run_sensitivity.py --config configs/<market>.yaml --only gamma
--out results/sensitivity/<market>_gamma` at commit `a5599c6`, same pair tables, placebo
reduced to 25 seeds per arm (as for every RQ4 arm). **Integrity check:** the γ = 0.01 arm
reproduces the baseline exactly (India C2 0.8921, A3 Sharpe 0.3166; US C2 0.8885).

| | γ = 0.005 | **γ = 0.01** | γ = 0.05 |
|---|---|---|---|
| **India** C1 / C2 / C3 PICP | 0.887 / 0.889 / 0.885 | 0.887 / **0.892** / 0.888 | 0.887 / 0.873 / 0.875 |
| India C2 MPIW · interval score | 0.152 · 0.215 | 0.156 · 0.217 | 0.149 · 0.219 |
| India A3 Sharpe · accept rate | 0.10 · 1.8% | 0.32 · 3.3% | 0.15 · 18.0% |
| India RQ0 diff [trade CI] | +0.20% [−0.68, +1.13] | +0.39% [−0.30, +1.06] | +0.11% [−0.25, +0.49] |
| **US** C1 / C2 / C3 PICP | 0.884 / 0.887 / 0.884 | 0.884 / **0.889** / 0.885 | 0.884 / 0.866 / 0.871 |
| US C2 MPIW · interval score | 0.127 · 0.189 | 0.132 · 0.191 | 0.126 · 0.195 |
| US A3 Sharpe · accept rate | −0.18 · 1.2% | 0.12 · 2.8% | −0.12 · 16.6% |
| US RQ0 diff [trade CI] | −0.34% [−1.62, +0.78] | +0.16% [−0.47, +0.69] | −0.02% [−0.27, +0.26] |
| OOS R² · sign accuracy (India / US) | −0.015 · 0.514 / −0.017 · 0.500 | same | same |

### Prediction scorecard

| ID | Outcome | Evidence |
|---|---|---|
| G1 | **Falsified** | Coverage error is not monotone in γ: \|err\| is 1.06 / 0.79 / 2.75 points (India) and 1.34 / 1.15 / 3.42 (US) at 0.005 / 0.01 / 0.05. γ = 0.05 is the worst arm, not the best |
| G2 | **Falsified** | MPIW at γ = 0.05 is *below* γ = 0.01 in both markets (0.149 < 0.156; 0.126 < 0.132) |
| G3 | Held | C1 PICP, OOS R² and sign accuracy are identical across arms |
| G4 | Held, for the wrong reason | C2 stays below 90% at γ = 0.05, but because coverage *fell*, not because the correction was too slow |
| G5 | Held | The trade-level CI includes zero at every γ in both markets |

### Why G1 and G2 failed

A diagnostic rerun of India at γ = 0.05 (a copy of `configs/india.yaml` with only `gamma`
changed, run with `run_walkforward.py --out` into a scratch folder, nothing committed)
shows the mechanism:

| India C2 | γ = 0.01 | γ = 0.05 |
|---|---|---|
| mean α_t | 0.096 | **0.121** |
| days with α_t > 0.15 (coverage there 0.76–0.81) | 4.3% | **30.1%** |
| days at the α_min = 0.02 floor | 0.3% | 4.7% |
| lag-1 autocorrelation of misses | 0.52 | 0.53 |

The predictions assumed ACI's long-run property (miss rate → α). Two features of this
setting break it at large γ:

1. **Misses cluster, and feedback is late.** Daily 5-day targets overlap, so misses are
   strongly autocorrelated (0.52). In a calm spell α climbs by γα per step (+0.005 at
   γ = 0.05) and the intervals narrow. When a cluster of misses arrives, the first five
   are not yet known, so they all occur at the high α.
2. **The clip is asymmetric.** A miss moves α down by γ(1 − α) ≈ 0.045 at γ = 0.05, so two
   misses from 0.10 reach the 0.02 floor and the rest of the step is lost. Upward moves
   rarely hit the 0.40 ceiling. The truncation pushes mean α above 0.10, which narrows
   the intervals (lower MPIW) and lowers coverage.

### What RQ4.1 shows

- **Calibration:** γ = 0.01 gives the best C2 coverage of the three spec values in both
  markets. Larger γ is not "faster adaptation" here: with overlapping targets, delayed
  feedback and 126-step restarts, it amplifies noise. The C2 > C1 improvement exists only
  at γ ≤ 0.01.
- **Trading:** A3's Sharpe is fragile in γ (India 0.10 to 0.32; US −0.18 to +0.12, changing
  sign). γ = 0.01, the pre-registered default, happens to be the best arm for A3 in both
  markets. This is reported as a robustness caveat: the headline A3 numbers are not
  stable across this judgement call.
- **Forecast skill is essentially nil:** OOS R² is −0.015 (India) and −0.017 (US), and sign
  accuracy is 0.514 / 0.500. This is the most direct explanation for RQ0. The gate can
  only select by the sign of a forecast that carries almost no information about the
  5-day spread change.
- The headline stays γ = 0.01 (spec RQ4: sensitivity only).

## 7. RQ4.2 (calibration window) and RQ4.4 (forecaster): predictions stated before the run

### 7.1 Why RQ4.2 needed a code fix first, and why 252 was missing

`make_train_split` used to size the formation calibration block from `cal_window`, so
the number of training rows was 504 − cal_window − 2h:

- The old `cal_window = 63` arm also retrained the forecaster on 431 rows instead of 368.
  OOS R² moved (−0.0198 vs −0.0153), so its coverage change mixed two causes.
- `cal_window = 252` was rejected by config validation (the block cannot exceed the
  126-row trading window) and had been dropped from the grid, although spec RQ4 lists
  63/126/252.

Spec 5.4 fixes the block at the last 126 rows of F, and spec 5.5 defines `cal_window` as
the size of the *rolling* set. Commit `8bb4262` implements exactly that. The block is
`windows.trading_days` rows and `cal_window` sizes the rolling set:

- 63 keeps the latest 63 residuals.
- 252 starts with the 126 block residuals and grows as trading residuals mature. It
  never fills within one window, so in practice "252" means *never evict*.

The baseline is bit-identical (all 32 output files), and a test pins that forecasts are
identical across arms. The old 63-arm number is discarded as confounded.

### 7.2 RQ4.2 predictions (grid 63 / 126 / 252)

| ID | Prediction | Falsified if |
|---|---|---|
| W1 | OOS R², sign accuracy and C1/C2/C3 inputs from the forecaster are identical across arms (control) | Any forecast metric differs |
| W2 | C1 coverage is highest at 63: it evicts formation residuals soonest, so trading-window errors (larger in India, Section 3) enter the quantile fastest | C1 PICP(63) < PICP(126) in either market |
| W3 | C1 coverage at 252 ≤ at 126: never evicting keeps the stale formation residuals | C1 PICP(252) > PICP(126) in either market |
| W4 | RQ0 stays insignificant: the trade-level CI includes zero in every arm | Any CI excludes zero |

### 7.3 RQ4.4 predictions (forecasters: ols_z+shrink [headline], ols_z, rf, ridge)

| ID | Prediction | Falsified if |
|---|---|---|
| F1 | No forecaster has useful skill: OOS R² ≤ 0.01 and sign accuracy ≤ 0.53 for every model in both markets | Any model exceeds either bound in either market |
| F2 | RF has the worst OOS R² (forecast.py records R² ≈ −0.55 for RF in an earlier diagnostic: high-variance predictions with no signal) | Another model has a lower OOS R² than RF in either market |
| F3 | C1 coverage stays within ±1.5 points of the headline for every model (conformal coverage does not depend on forecast quality, only on exchangeability), while MPIW is largest for RF (bigger residuals) | Either part fails in either market |
| F4 | RQ0 stays insignificant for every model | Any trade-level CI excludes zero |

## 8. RQ4.2 and RQ4.4 results (added after the run; Section 7 is unchanged)

**Runs:** `run_sensitivity.py --only cal_window` and `--only model` at commit `106d2a8`
(`results/sensitivity/<market>_{cal_window,model}/`). Window-wise coverage, α paths and
prediction correlations come from full walk-forward reruns of each arm. These used
scratch copies of the market config with only that one setting changed, and were
exploratory. Their output and scripts are in `results/diagnostics/rq42_rq44_arms.txt`,
`arms_analysis.py` and `ridge_check.py`. The baseline arms reproduce the baseline exactly.

### 8.1 RQ4.2: calibration window

| | 63 | **126** | 252 |
|---|---|---|---|
| **India** C1 / C2 / C3 PICP | 0.886 / 0.890 / 0.889 | 0.887 / **0.892** / 0.888 | 0.880 / 0.890 / 0.885 |
| India C2 MPIW · interval score | 0.165 · 0.223 | 0.156 · 0.217 | 0.152 · 0.214 |
| India C2 per-window SD · min | 0.010 · 0.876 | 0.015 · 0.864 | 0.022 · 0.846 |
| India A3 Sharpe | 0.14 | 0.32 | 0.27 |
| **US** C1 / C2 / C3 PICP | 0.882 / 0.887 / 0.884 | 0.884 / **0.889** / 0.885 | 0.878 / 0.888 / 0.885 |
| US C2 MPIW · interval score | 0.141 · 0.199 | 0.132 · 0.191 | 0.127 · 0.188 |
| US C2 per-window SD · min | 0.013 · 0.849 | 0.022 · 0.837 | 0.028 · 0.826 |
| US A3 Sharpe | −0.08 | 0.12 | 0.10 |

- **Pooled coverage barely moves** (≤ 0.3 points for C2). The window size is not what
  limits calibration.
- **The window size trades stability for width.** At 63, coverage is much more even
  across windows (C2 per-window SD 0.010 vs 0.015 in India, 0.013 vs 0.022 in US) and C1
  per-window SD falls by a third, but intervals are wider. At 252, intervals are
  narrowest and the interval score is best, but the worst windows are worse.
- **α adaptation:** mean α ≈ 0.095–0.097 in every arm. The share of days with α > 0.15
  falls at 63 (2.4% vs 4.3% India), because a short set absorbs recent errors directly,
  so ACI has less left to correct.

### 8.2 RQ4.4: forecaster

| | ols_z+shrink (headline) | ols_z | rf | ridge |
|---|---|---|---|---|
| India OOS R² · sign accuracy | −0.015 · 0.514 | −0.032 · 0.510 | −0.485 · 0.510 | **−1.395** · 0.505 |
| India pooled corr · median pair-window corr | 0.019 · 0.09 | 0.015 · 0.08 | 0.024 · 0.20 | 0.052 · 0.28 |
| India C1 / C2 PICP | 0.887 / 0.892 | 0.887 / 0.891 | 0.864 / 0.882 | **0.821** / 0.866 |
| India C2 MPIW | 0.156 | 0.158 | 0.179 | 0.204 |
| India A3 Sharpe · accept rate | 0.32 · 3.3% | −0.19 · 7.6% | −0.26 · 16.6% | −0.06 · 28.6% |
| India RQ0 diff [trade CI] | +0.39% [−0.30, +1.06] | −0.13% [−0.67, +0.36] | −0.09% [−0.46, +0.29] | −0.02% [−0.36, +0.32] |
| US OOS R² · sign accuracy | −0.017 · 0.500 | −0.029 · 0.499 | −0.439 · 0.504 | **−2.757** · 0.502 |
| US pooled corr · median pair-window corr | −0.013 · 0.07 | −0.007 · 0.04 | 0.000 · 0.17 | 0.021 · 0.26 |
| US C1 / C2 PICP | 0.884 / 0.889 | 0.884 / 0.889 | 0.856 / 0.875 | **0.791** / 0.851 |
| US C2 MPIW | 0.132 | 0.133 | 0.151 | 0.184 |
| US A3 Sharpe · accept rate | 0.12 · 2.8% | −0.36 · 7.5% | −0.24 · 18.1% | −0.15 · 30.6% |
| US RQ0 diff [trade CI] | +0.16% [−0.47, +0.69] | −0.19% [−0.55, +0.20] | −0.12% [−0.54, +0.24] | −0.05% [−0.35, +0.22] |

**Ridge's R² was checked, not assumed** (`ridge_check.py`, US, 28 pair-windows). It is
not a bug:

- The `spread` *level* feature shifts by a median of 1.47 formation SDs between formation
  and trading, because α and β are frozen while the spread level drifts. The linear
  model extrapolates on it.
- A few pair-windows dominate the pooled number (worst R² −24.6, median −0.70).
- RF and Ridge show higher *within* pair-window correlation (0.17–0.28) than OLS-Z, but
  the level bias makes their R² far worse, and sign accuracy stays at ~0.50. This is
  exploratory and is not claimed as signal.

### 8.3 Transaction costs (spec RQ4: ×0.5, 1, 2, 3)

| | ×0.5 | **×1** | ×2 | ×3 |
|---|---|---|---|---|
| India A0 · A3 · A5 Sharpe | 0.32 · 0.54 · 0.42 | −0.04 · 0.32 · 0.38 | −0.74 · −0.23 · 0.06 | −1.45 · 0.11 · −0.10 |
| India accept rate · RQ0 CI | 4.9% · [−0.05, +1.05] | 3.3% · [−0.30, +1.06] | 1.6% · [−0.88, +0.67] | 0.3% · **[+0.17, +1.50]** |
| US A0 · A3 · A5 Sharpe | −0.05 · −0.10 · −0.09 | −0.24 · 0.12 · −0.14 | −0.63 · 0.02 · 0.26 | −1.01 · −0.16 · 0.22 |
| US accept rate · RQ0 CI | 3.9% · [−0.62, +0.37] | 2.8% · [−0.47, +0.69] | 1.8% · [−0.62, +0.88] | 0.9% · [−1.61, +1.02] |

The A0 baseline loses money at every cost level above ×0.5. The gated strategies lose
less because they trade 1–5% of signals. **India ×3 is the only arm across all RQ4 runs
whose trade-level CI excludes zero. It rests on about 3 accepted trades (0.3% of ~1,000
events), and about 30 sensitivity CIs have been computed, so 1–2 such exclusions are
expected by chance at the 5% level. It is not evidence of selection value.**

## 9. Prediction scorecard (all RQ4 predictions so far)

| ID | Prediction | Actual | Supported? |
|---|---|---|---|
| G1 | Higher γ → C2 coverage closer to 90% | γ = 0.05 is the worst arm (C2 0.873 / 0.866) | **No** |
| G2 | Higher γ → wider intervals (MPIW) | MPIW at 0.05 < at 0.01 in both markets | **No** |
| G3 | C1 unaffected by γ (control) | Identical across arms | Yes |
| G4 | C2 still < 90% at γ = 0.05 | Yes, but because coverage fell, not because correction was slow | Yes (wrong mechanism) |
| G5 | RQ0 insignificant at every γ | All CIs include 0 | Yes |
| W1 | Forecasts identical across cal_window arms (control) | OOS R², sign accuracy, correlations identical | Yes |
| W2 | C1 coverage highest at cal_window = 63 | 63 < 126 in both (0.886 vs 0.887; 0.882 vs 0.884) | **No** (differences ≤ 0.2 points) |
| W3 | C1 coverage at 252 ≤ at 126 | 0.880 ≤ 0.887; 0.878 ≤ 0.884 | Yes |
| W4 | RQ0 insignificant in every cal_window arm | All CIs include 0 | Yes |
| F1 | No forecaster has skill (R² ≤ 0.01, sign accuracy ≤ 0.53) | Best R² −0.015, best sign accuracy 0.514 | Yes |
| F2 | RF has the worst OOS R² | Ridge is worse (−1.39 / −2.76 vs RF −0.49 / −0.44) | **No** |
| F3 | C1 within ±1.5 points for every model; MPIW largest for RF | Ridge C1 −6.5 / −9.3 points, RF −2.3 / −2.8; Ridge has the widest MPIW | **No** |
| F4 | RQ0 insignificant for every model | All CIs include 0 | Yes |

**The most informative failure is F3.** The prediction assumed that conformal coverage
does not depend on forecast quality. That holds only under exchangeability. A forecaster
that uses non-stationary inputs (the spread level) produces residuals whose scale shifts
between the calibration block and the trading window, so it *creates* the
non-exchangeability that breaks coverage. In this setting, conformal calibration is not
model-agnostic.

## 10. Consolidated statistical evaluation (13-year development windows)

| Question | Evidence | Answer |
|---|---|---|
| Does C2 calibrate better than C1? | C2 > C1 pooled in both markets at γ ≤ 0.01 and in every cal_window arm (+0.5 points); C2 ≥ C1 in 12/18 (India) and 9/19 (US) windows | Consistently better, but by a small margin. Nominal 90% is not reached (pair-window CI excludes 0.90) |
| Does C3 (regimes) improve on C2? | C3 < C2 pooled in every arm except γ = 0.05, where C2 itself degrades (C3 0.875 vs C2 0.873 India; 0.871 vs 0.866 US); helps US bear (+0.7 points), hurts US bull (−1.0) | No improvement at the headline or any γ ≤ 0.01 arm |
| Does the gate select better trades? | Trade-level CI includes 0 (India [−0.31, +1.05]%, US [−0.51, +0.68]%); window-cluster CI wider ([−0.57, +1.28]%, [−0.64, +0.62]%); A3 at the 89th / 61.5th placebo percentile | Point estimate positive, not significant. Official verdict WEAK (pre-registered CI) |
| Does it rest on a few trades? | Removing the best 5 (India) or 3 (US) of 34–36 accepted trades flips the sign | Yes, concentrated |
| Is it stable across settings? | A3 Sharpe changes sign across γ, cal_window, forecaster and cost arms; the headline arm is the best in most | No. The headline A3 numbers are fragile |
| India vs US (common period) | Same qualitative picture in both: C2 > C1 > nominal − 2 points, gate insignificant, A0 negative | Consistent |
| Forecast skill | OOS R² < 0 and sign accuracy ≤ 0.514 for every forecaster | Absent. This is the binding constraint: conformal intervals can be (nearly) calibrated around a forecast with no information, but they cannot create selection value that the forecast lacks |

Not yet run: the remaining spec RQ4 dimensions (horizon 1/5/10, z-entry 1.5/2.0/2.5,
and the alpha_gate and sticky_prior arms in the script) and the hold-out (spec M8).

## 11. Remaining RQ4 dimensions: predictions stated before the run

**Grid:** exactly as in `scripts/run_sensitivity.py` before this run. No values are added
after seeing results.

| Dimension | Values |
|---|---|
| horizon | 1, 5, 10, 21 (spec lists 1/5/10; 21 was moved into the grid on 2026-12-02 and is recorded in `india.yaml`) |
| z_entry | 1.5, 2.0, 2.5 |
| alpha_gate | 0.10, 0.30, 0.50, 0.70 |
| sticky_prior | 0, 100 |

| ID | Prediction | Falsified if |
|---|---|---|
| H1 | \|C2 coverage error\| grows with h over 1 → 5 → 10. Feedback is delayed h steps and longer overlapping targets cluster misses more (Section 6) | The ordering fails in either market |
| H2 | *Replication:* at h = 21, \|C2 coverage error\| > at h = 5. `india.yaml` records −6.5 vs −2.1 points from an earlier code/data state, so this is not a new prediction | Fails in either market |
| H3 | RQ0 trade-level CI includes zero at every h | Any CI excludes zero |
| Z1 | The number of z-signal events falls as z_entry rises (mechanical) | Not monotone in either market |
| Z2 | RQ0 trade-level CI includes zero at every z_entry | Any CI excludes zero |
| A1 | A3 acceptance rate rises with alpha_gate: a larger gate α gives a narrower gate interval, so more signals clear the cost buffer (mechanical) | Not monotone in either market |
| A2 | RQ0 trade-level CI includes zero at every alpha_gate | Any CI excludes zero |
| S1 | *Control:* C1, C2 and A3 are identical across sticky_prior (they do not use regimes); only C3 and A5 move | Any C1/C2/A3 number differs |
| S2 | C3 does not beat C2 at either sticky_prior | C3 PICP > C2 PICP in either market at either value |

## 12. Remaining RQ4 results (added after the run; Section 11 is unchanged)

All 8 market × dimension runs completed (exit 0). Each runs on the 13-year
development windows only, with 25 placebo seeds; all other settings are the baseline.
The baseline arm (h = 5, z = 2.0, alpha_gate = 0.50, sticky_prior = 100) reproduces the
headline numbers (India C2 0.892, US C2 0.889). Outputs:
`results/sensitivity/<market>_<dimension>/sensitivity.csv`. Percent figures below are
mean counterfactual net return per trade.

### Horizon

| h | India C1 / C2 / C3 | India C2 error | US C1 / C2 / C3 | US C2 error | RQ0 CI (India; US) | OOS R² (India; US) |
|---|---|---|---|---|---|---|
| 1 | 0.901 / 0.903 / 0.900 | +0.3 | 0.894 / 0.897 / 0.900 | −0.3 | none accepted; none accepted | −0.002; −0.003 |
| 5 | 0.887 / 0.892 / 0.888 | −0.8 | 0.884 / 0.889 / 0.885 | −1.2 | [−0.30, +1.06]; [−0.47, +0.69] | −0.015; −0.017 |
| 10 | 0.871 / 0.879 / 0.868 | −2.1 | 0.861 / 0.873 / 0.864 | −2.7 | [−0.56, +0.67]; [−0.53, +0.64] | −0.013; −0.030 |
| 21 | 0.823 / 0.835 / 0.817 | −6.5 | 0.803 / 0.819 / 0.800 | −8.1 | [−0.50, +0.70]; [−0.63, +0.34] | −0.006; −0.036 |

Coverage falls steadily with h in both markets: the C2 error at h = 21 is ~8× that at
h = 5. At h = 1 coverage is at nominal but the intervals are so narrow relative to costs
(MPIW 0.069 / 0.055) that the gate accepts **no** trade. Calibration and tradability pull
in opposite directions.

### z_entry, alpha_gate, sticky_prior

| Arm | India events / accept / RQ0 diff [trade CI] / A3 Sharpe | US events / accept / RQ0 diff [trade CI] / A3 Sharpe |
|---|---|---|
| z = 1.5 | 1887 / 1.8% / +0.66% **[+0.11, +1.21]** / 0.54 | 2378 / 1.5% / +0.01% [−0.62, +0.56] / −0.08 |
| z = 2.0 (base) | 1029 / 3.3% / +0.39% [−0.30, +1.06] / 0.32 | 1366 / 2.8% / +0.16% [−0.47, +0.69] / 0.12 |
| z = 2.5 | 378 / 5.6% / +0.54% [−0.37, +1.47] / 0.34 | 546 / 3.9% / −0.19% [−1.10, +0.62] / −0.26 |
| alpha_gate 0.10 | 1037 / 0% / – / – | 1375 / 0% / – / – |
| alpha_gate 0.30 | 1037 / 0.1% (1 trade) / +0.13% [−0.03, +0.28] / 0.04 | 1375 / 0% / – / – |
| alpha_gate 0.50 (base) | as z = 2.0 | as z = 2.0 |
| alpha_gate 0.70 | 998 / 20.1% / +0.14% [−0.20, +0.47] / 0.15 | 1319 / 16.7% / −0.13% [−0.41, +0.14] / −0.36 |
| sticky_prior 0 | C1/C2/A3 = base; C3 0.889; A5 0.18 | C1/C2/A3 = base; C3 0.887; A5 −0.42 |
| sticky_prior 100 (base) | C3 0.888; A5 0.38 | C3 0.885; A5 −0.14 |

**India z = 1.5 is one of only 2 of the 49 defined RQ0 trade-level CIs across all of
RQ4 that exclude zero.** The other is India cost×3 (Section 8). Three facts weigh against
reading either as evidence:
1. This arm's window-cluster CI includes zero (−0.02, +1.39%).
2. The same arm in the US gives +0.01%.
3. At the 5% level, about 2.5 of 49 CIs are expected to exclude zero by chance.

The baseline stays at z = 2.0 (pre-registered); the arm is not adopted. Similarly,
India's alpha_gate = 0.30 window-cluster CI excludes zero, but it rests on one accepted
trade. When alpha_gate is raised to 0.70, the gate accepts 6× more trades. The selection
difference then shrinks towards zero (India) or turns negative (US). The gate's small
apparent edge exists only when it accepts almost nothing.

## 13. Final RQ4 prediction scorecard (22 predictions, all stated before their runs)

| ID | Prediction | Outcome | Verdict |
|---|---|---|---|
| G1 | Higher γ → C2 coverage closer to 90% | γ = 0.05 is the worst arm | **Falsified** |
| G2 | Higher γ → wider MPIW | MPIW at 0.05 < at 0.01 | **Falsified** |
| G3 | C1 unaffected by γ | Identical | Supported |
| G4 | C2 still < 90% at γ = 0.05 | Yes (via a different mechanism, Section 6) | Supported |
| G5 | RQ0 insignificant at every γ | All CIs include 0 | Supported |
| W1 | Forecasts identical across cal_window | Identical | Supported |
| W2 | C1 coverage highest at cal_window 63 | 126 slightly higher | **Falsified** |
| W3 | C1 at 252 ≤ at 126 | Yes, both markets | Supported |
| W4 | RQ0 insignificant in every cal_window arm | All CIs include 0 | Supported |
| F1 | No forecaster has skill | Best R² −0.015, sign ≤ 0.514 | Supported |
| F2 | RF has the worst OOS R² | Ridge is worse | **Falsified** |
| F3 | C1 within ±1.5 points for every model | Ridge −6.5 / −9.3 points | **Falsified** |
| F4 | RQ0 insignificant for every model | All CIs include 0 | Supported |
| H1 | \|C2 error\| grows over h = 1 → 5 → 10 | 0.3 → 0.8 → 2.1 (India); 0.3 → 1.2 → 2.7 (US) | Supported |
| H2 | h = 21 error > h = 5 (replication) | 6.5 vs 0.8; 8.1 vs 1.2 | Supported |
| H3 | RQ0 insignificant at every h | Every defined CI includes 0 (h = 1: no accepted trades) | Supported |
| Z1 | Events fall as z_entry rises | Monotone in both | Supported |
| Z2 | RQ0 insignificant at every z_entry | India z = 1.5 excludes 0 | **Falsified** |
| A1 | Acceptance rises with alpha_gate | Monotone (US ties at 0 for 0.1 and 0.3) | Supported |
| A2 | RQ0 trade CI insignificant at every alpha_gate | Every defined CI includes 0 | Supported |
| S1 | C1/C2/A3 identical across sticky_prior | Identical | Supported |
| S2 | C3 does not beat C2 at either sticky_prior | C3 < C2 in all 4 cases | Supported |

**Tally.** The first round (G, W, F; 13 predictions): **8 supported, 5 falsified**. The
second round (H, Z, A, S; 9 predictions): 8 supported, 1 falsified. **Overall: 16 of 22
supported, 6 falsified.** The falsified predictions are kept above as written. Section 9
gives the same first-round verdicts. G4 counts as supported even though the mechanism
differed.

The falsifications fall into two groups:
- **Wrong mental model of the conformal machinery:** G1, G2, W2 and F3. The pattern is
  that larger adaptation steps, smaller calibration sets and weaker forecasters all
  interact with non-exchangeability in ways a textbook view of conformal prediction
  does not anticipate.
- **Wrong guesses about the forecaster and gate:** F2 (which model is worst) and Z2 (a
  single CI excluding zero, in one market).

None of the falsifications changes the headline conclusions in Section 10:
- C2 is slightly better calibrated than C1 but does not reach nominal coverage.
- C3 does not improve on C2.
- The gate's selection value is not statistically established.
- Calibration degrades sharply with the forecast horizon.

The RQ4 programme is complete. The hold-out (spec M8) follows the code freeze.
