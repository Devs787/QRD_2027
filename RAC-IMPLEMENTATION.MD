# RAC-SPT: Regime-Aware Conformal Selective Pairs Trading — Implementation Spec

> **Project:** QRD 2027 (IIT Bombay) contributed paper. Initial deadline **20 Dec 2026**; revised deadline **31 Jan 2027**; fallback poster abstract **10 Jan 2027**.
> **Team:** SGGSIE&T Nanded (CSE).
> **Supersedes:** the quantum pair-portfolio spec (`IMPLEMENTATION_SPEC.md`) and the GNN-baseline plan. Both were dropped on 1 Dec 2026.
> **Starting point:** the working prototype `prototype/rac_spt_prototype.py` (formerly `IIT_Bombay.txt`). **Port and extend it. Do not rewrite it from scratch.**
> **How to use this file:** put it in the repo root next to `CLAUDE.md`. Work **one milestone at a time** (Section 10) and do not start the next one until the current one's acceptance checks pass.

---

## 0. Instructions for Claude Code (read first)

1. **Explain from fundamentals.** For every file, explain what each function, class and object does, and *why* each data structure was chosen (list vs tuple vs dict vs set vs NumPy array vs DataFrame). The developer is strengthening his Python basics and rewrites every module himself.
2. **Small steps.** One milestone per session. Run the tests and show the real output after each.
3. **No look-ahead, ever.** Pair selection, model training, HMM fitting and any normalisation use formation-window data only. A conformal residual is usable only after its target has matured (h days after the forecast). Regime labels are **filtered** (data up to t), never Viterbi or smoothed.
4. **No hidden magic numbers.** Every setting comes from `configs/*.yaml`, including `seed`.
5. **Do not invent results.** If something fails or looks too good (out-of-sample Sharpe > 3, coverage exactly 0.900 everywhere, identical returns across strategies), say so and investigate.
6. **Ask before** adding dependencies not listed in Section 3, or changing any formula in Section 5 or the protocol in Section 6.

---

## 1. What we are building and what we claim

Conventional pairs trading opens a position whenever |z| ≥ 2. RAC-SPT adds a gate: an ML model forecasts the spread change over h days, adaptive conformal prediction wraps that forecast in a calibrated interval, and the trade is taken **only if the whole interval clears the transaction-cost buffer in the mean-reversion direction**. Positions are sized by interval width and by market regime. Calibration is conditioned on the regime.

**Pitch:** *uncertainty-gated execution for pairs trading.* It is not "ML predicts spreads better".

**We claim (each one has its own test):**
1. **Selection value (headline).** Trades the gate accepts earn more, net of costs, than trades it rejects. The gate also beats a **random-abstention placebo** with the same rejection rate (RQ0, RQ2).
2. **Calibration.** Adaptive conformal intervals keep empirical coverage near nominal on financial spreads. Regime-conditional calibration reduces the coverage drop after regime switches (RQ1, RQ3).
3. **Economic value.** Along an ablation ladder that adds one component at a time, risk-adjusted performance improves, with block-bootstrap confidence intervals and a volatility-matched drawdown comparison (RQ2).

**We do not claim:** conditional coverage guarantees (financial data is not exchangeable, so coverage is reported empirically), live tradability, or statistically significant Sharpe superiority if the CIs do not support it.

**Prior-art obligation (Day 2, before writing the intro).** Read these in full and write one sentence on what RAC-SPT does that they do not:
- Lekeufack et al. (2023), *Conformal Decision Theory*, arXiv:2310.05921. Has a stock-trading agent with a {−1, 0, +1} action (abstain included) calibrated by conformal control.
- *FinAbstain* (2026), arXiv:2607.24875. Conformal and selective abstention for financial forecasting with trading consequences.
- Kaya & Nguyen (2025), *Conformal Prediction for Reliable Stock Selections*, PMLR 266:781–783.
- Conformal Predictive Portfolio Selection, arXiv:2410.16333.
- Also run a proper database search (Scopus / IEEE Xplore / Scholar) for `("pairs trading" OR "statistical arbitrage") AND (conformal OR "prediction interval" OR "selective")`. Only a quick web check has been done so far.

Candidate novelty sentence (verify before using): *the first application of adaptive, regime-conditional conformal intervals to gate and size pairs-trading spread trades, evaluated walk-forward with costs on Indian and US equities against a random-abstention placebo.*

---

## 2. Research questions → required outputs

| RQ | Question | Required outputs |
|---|---|---|
| **RQ0 (gate)** | Do trades accepted by the conformal gate outperform trades it rejects? | Per z-signal event: accepted/rejected flag and counterfactual net return (traded with w = 1 under identical exit rules). Mean and median net return, accepted vs rejected; bootstrap CI on the difference; Mann–Whitney U p-value. Per market and pooled. **This is the primary GO/NO-GO (M5).** |
| RQ1 | Are the intervals calibrated? | PICP vs nominal (0.90), MPIW and mean interval score for split (C1) vs ACI (C2) vs regime-conditional ACI (C3); overall, per regime, per window |
| RQ2 | Does each component add value after costs? | Ablation ladder A0–A5 plus the random placebo (Section 7): Sharpe, Sortino, ann. return/vol, max drawdown at matched vol, trades, win rate, profit factor, signal rejection rate; block-bootstrap CI on daily return differences vs A0 and vs placebo |
| RQ3 | Does regime conditioning help where it should? | Coverage in the 20 trading days after each regime switch, C2 vs C3; regime-wise Sharpe for A4 vs A5 |
| RQ4 | Is it robust? | Sensitivity of A0, A3 and A5 to costs (×0.5, 1, 2, 3), calibration window (63/126/252), horizon h (1/5/10), γ (0.005/0.01/0.05), z-entry (1.5/2.0/2.5), forecaster (RF vs Ridge). **Reported as sensitivity only, never used to pick the headline configuration.** |

### 2.1 Why the headline is trade-level selection value, not Sharpe
About 20 walk-forward windows per market cannot support a strong Sharpe claim, and there are many strategy comparisons. The accepted-vs-rejected comparison works at the trade level (hundreds of events) and tests exactly what the method claims. **Rule:** never report a Sharpe comparison without the trade-level selection result and the placebo comparison next to it.

---

## 3. Environment

- Python 3.10+, virtual environment (`python -m venv .venv`).
- Core: `numpy`, `pandas`, `scipy`, `statsmodels`, `scikit-learn`, `hmmlearn`, `yfinance`, `pyyaml`, `matplotlib`.
- Dev: `pytest`.
- Pin versions in `requirements.txt` once everything runs (`pip freeze > requirements.txt`).
- `yfinance` needs internet access to Yahoo. Cache every download to CSV and record a SHA-256 so runs are reproducible offline.

---

## 4. Repository structure

```
racspt-qrd2027/
├── README.md                      # short readme: data checksums, progress log
├── CLAUDE.md
├── RAC-SPT_IMPLEMENTATION_SPEC.md # this file (pre-registered; do not edit after results exist)
├── requirements.txt
├── .gitignore                     # .venv/ __pycache__/ data/ results/ practice/ LaTeX aux, .env
├── pytest.ini                     # pythonpath = src
├── prototype/
│   └── rac_spt_prototype.py       # the original script, reference only, never imported
├── configs/
│   ├── india.yaml                 # NIFTY 100 universe (main)
│   ├── us.yaml                    # S&P 100 universe (main)
│   ├── synthetic.yaml             # offline smoke test
│   └── sensitivity/               # one YAML per RQ4 variant
├── src/racspt/
│   ├── __init__.py
│   ├── config.py                  # load YAML into a dataclass
│   ├── data.py                    # M1
│   ├── pairs.py                   # M2
│   ├── features.py                # M3
│   ├── forecast.py                # M3
│   ├── conformal.py               # M3 (C1, C2) + M6 (C3)
│   ├── regime.py                  # M6
│   ├── strategy.py                # M4: signal rules A0–A5 + placebo
│   ├── backtest.py                # M4
│   ├── metrics.py                 # M4 + M7
│   └── walkforward.py             # M5
├── scripts/
│   ├── download_data.py
│   ├── make_synthetic.py
│   ├── pairs_report.py            # M2
│   ├── run_walkforward.py         # M5
│   ├── selection_gate.py          # M5: RQ0 gate
│   ├── run_sensitivity.py         # M7
│   └── make_figures.py            # M8
├── tests/
│   ├── test_pairs.py
│   ├── test_conformal.py
│   ├── test_backtest.py
│   ├── test_regime.py
│   └── test_walkforward.py
├── notebooks/                     # exploration only
├── data/raw/                      # NOT committed
├── results/                       # NOT committed
└── paper/                         # LaTeX (main.tex, sections/, figures/, refs.bib)
```

### 4.1 Porting map (prototype → modules)

| Prototype function | Goes to | What changes |
|---|---|---|
| `download_prices` | `data.py` | add CSV cache, SHA-256, cleaning (forward-fill ≤ 3 days, never back-fill), index download |
| `benjamini_hochberg`, `select_pairs` | `pairs.py` | runs **per walk-forward window** (not once); adds half-life and β-stability filters; K = 10 |
| `build_pair_frame` | `features.py` | adds market features and (A5 only) regime one-hot |
| `make_rf` | `forecast.py` | adds Ridge for RQ4; training split per Section 5.4 |
| `finite_sample_conformal_quantile` | `conformal.py` | unchanged (already correct) |
| `walk_forward_conformal` | split across `forecast.py`, `conformal.py`, `strategy.py`, `walkforward.py` | one model per pair per window; calibration rolls across the window boundary (Section 5.5) |
| `make_baseline_results` | `strategy.py` (A0) | — |
| `backtest_one_pair` | `backtest.py` | adds stop-loss; trades log **every z-signal event**, including rejected ones with a counterfactual return |
| `performance_metrics`, `conformal_diagnostics` | `metrics.py` | rejection rate fixed (Section 8); adds bootstrap, vol-matching and coverage by regime |

**Known prototype issues this spec fixes:** pairs selected once and traded for 6 years with a stale β; 20-stock universe with ≤ 5 pairs; rejection rate measured over all days instead of z-signal days; drawdown comparison confounded by smaller position size; no ML-only baseline; no placebo; no regime component; no stop-loss.

---

## 5. Method (formulas the code must implement exactly)

### 5.1 Walk-forward windows
- Data: 2014-01-01 to 2026-11-30, daily adjusted closes.
- Formation window F = 504 trading days; trading window T = 126 days; step 126. This gives about 21 windows per market (19 for development plus 2 hold-out).
- In each window: select pairs on F, train on F, trade on T. Every parameter is frozen inside the window except the rolling conformal state.
- **Hold-out:** the last 2 trading windows (about 252 trading days, roughly Dec 2025 to Nov 2026) are excluded from all development runs (`holdout: true` in the config hides them). Run them **once**, after the results freeze (M8).

### 5.2 Pair selection (formation window only)
For stocks i, j with log prices a_t = ln P_i(t), b_t = ln P_j(t):
1. **Correlation filter:** Pearson ρ of daily log returns ≥ `min_corr` (0.5).
2. **Hedge ratio:** OLS a_t = α + β b_t + ε_t. Require β > 0.
3. **Cointegration:** Engle–Granger p-value (`statsmodels.tsa.stattools.coint`) ≤ 0.05. Also compute the BH-adjusted q-value, report it, and use it in a sensitivity check.
4. **Half-life:** regress Δs_t = λ s_{t−1} + c. If λ < 0, HL = −ln 2 / λ, else ∞. Require 2 ≤ HL ≤ 60 days.
5. **β-stability:** split F into 4 equal blocks, re-estimate β in each, and require CV = std(β_blocks) / |β| ≤ 0.30.
6. **Rank** by p-value (ascending), ties broken by ρ (descending). Walk down the ranking and keep pairs that do not reuse a ticker, until **K = 10**. If fewer than K remain, record the shortfall and do not crash.

Pre-filter by correlation before running the cointegration test (much faster). Cache results per window.

### 5.3 Spread, z-score, features, target
- Spread: s_t = a_t − β b_t − α, with α and β frozen from 5.2.
- z-score: z_t = (s_t − mean_W(s)) / std_W(s), rolling W = `z_window` (20) days, data up to t only.
- Features F_t (prototype list): zscore, spread, spread_change, spread_volatility (20-day std of Δs), zscore_change, momentum_5, momentum_10, volatility_ratio (20-day vol / its 60-day mean), correlation_20, return_a, return_b. Add **market features**: index 5-day log return and index 20-day realised volatility.
- A5 only: one-hot of the filtered regime label (Section 5.6).
- **Target:** Y_t = s_{t+h} − s_t with h = 5.

### 5.4 Forecaster
- Default: `RandomForestRegressor(n_estimators=250, max_depth=6, min_samples_leaf=5, max_features=0.8, random_state=seed)`. RQ4 robustness: `Ridge(alpha=1.0)` on standardised features (scaler fit on training rows only).
- **One model per pair per window**, trained once. Formation rows split in time order:
  - training rows: the first 504 − 126 − h rows of F (only rows whose targets mature inside F);
  - gap of h rows;
  - **calibration block:** the last 126 rows of F, predicted out-of-sample by the trained model.
- No refit inside the trading window (keeps the forecaster fixed, so every calibration residual comes from the same model).
- Rolling features need up to 70 days of history. Compute them from prices **before** F where available (past data, so no leak); drop any row that still has NaN features.

### 5.5 Conformal intervals
Nonconformity score: e_t = |Y_t − Ŷ_t|.

**Maturity rule:** the forecast made at close t has target s_{t+h} − s_t, which is known only at close t+h. At decision time t, the calibration set holds the latest n = `cal_window` (126) **matured** residuals. At the start of the trading window these come from the formation calibration block; then trading-window residuals roll in as they mature.

**Finite-sample quantile** (prototype function, unchanged): sort the n residuals; k = ⌈(n + 1)(1 − α_t)⌉; q_t = the k-th smallest; q_t = ∞ if k > n.

**Interval:** I_t = [L_t, U_t] = [Ŷ_t − q_t, Ŷ_t + q_t].

Variants:
- **C1, split:** α_t = α = 0.10 fixed.
- **C2, ACI** (Gibbs & Candès 2021, delayed feedback): at close t, the forecast made at t − h matures. err = 1{Y_{t−h} ∉ I_{t−h}}. Update
  α_{t+1} = clip(α_t + γ (α − err), α_min, α_max), with γ = 0.01, α_min = 0.02, α_max = 0.40.
  State in the paper that feedback is delayed by h steps.
- **C3, regime-conditional ACI (Mondrian):** each residual is tagged with the filtered regime label g at its forecast origin. At time t, with current regime g_t, use only residuals tagged g_t (latest n of them). If fewer than `n_min_regime` (30) exist, fall back to the pooled set and log the fallback. Keep a **separate α_g per regime**, updated only by matured forecasts whose origin was in g.

### 5.6 Regime detection (`regime.py`)
- Index: `^NSEI` (India), `^GSPC` (US).
- Observations: o_t = [daily log return, ln(20-day realised volatility)], standardised with **formation-window** mean and std.
- Model: `hmmlearn.hmm.GaussianHMM(n_components=3, covariance_type="diag", n_iter=200, random_state=seed)`, fit on the formation window only.
- **Filtered labels only.** Implement the forward recursion yourself (about 20 lines):
  p(g_t | o_{1..t}) ∝ N(o_t | μ_g, Σ_g) · Σ_{g'} p(g_{t−1} = g' | o_{1..t−1}) A_{g'g},
  using `startprob_`, `transmat_`, `means_`, `covars_`, normalised at each step (work in logs). Label g_t = argmax. **Do not use `model.predict()`**: it runs Viterbi over the whole sequence, which is look-ahead.
- **State naming:** sort states by the mean of the return feature: lowest = bear, highest = bull, middle = sideways. Report the state means and volatilities per window, since states often separate by volatility more than by direction. Say so in the paper.
- Risk multiplier (fixed a priori): r(bull) = 1.0, r(sideways) = 1.0, r(bear) = 0.5.

### 5.7 Decision rule (corrected eq. 16)
Normalised hedge weights: w_a = 1/(1+|β|), w_b = −β/(1+|β|). The long-spread position return is approximately (r_a − β r_b)/(1+|β|) = Δs/(1+|β|). The round-trip cost is 2·c_leg on gross exposure 1, so break-even requires Δs > 2·c_leg·(1+|β|).

**Cost buffer (spread units):** C = (2·c_leg + c_slip)·(1+|β|).

Decision at close t, for a pair that is **flat**:
- **Long spread** (buy i, short β·j) if z_t ≤ −z_entry **and** L_t > C.
- **Short spread** (short i, buy β·j) if z_t ≥ z_entry **and** U_t < −C.
- Otherwise **abstain**.

**Paper fix:** the current draft's eq. 16 has these signs reversed (long with U_t < −C_t). The prototype code is correct. Also rename the cost buffer (it currently clashes with the calibration set C_t) and the interval width (clashes with U_t).

### 5.8 Position sizing
- Normalised uncertainty: u_t = (U_t − L_t) / (2·σ_Δs,t·√h), where σ_Δs,t is the 20-day std of Δs.
- Weight: w_t = 1/(1 + u_t), clipped to [0, 1] (prototype form).
- A5: w_t^final = w_t · r(g_t).
- **Paper fix:** the draft's eq. 18, min(1, κ/(width + ε)), differs from the code. Use the formula above in the paper and drop κ.

### 5.9 Exits
Checked at each close while in a position, in this order:
1. **Stop-loss:** |z_t| ≥ z_stop (4.0) → exit, and block re-entry on this pair until |z| < z_entry.
2. **Convergence:** |z_t| ≤ z_exit (0.5) → exit.
3. **Time:** holding days ≥ max_hold (= h = 5) → exit.

On the last day of a trading window, flatten all positions.

---

## 6. Backtest protocol

1. **Timing:** a decision at close t earns returns from t+1: r_t^pair = pos_{t−1} · w · (w_a r_{a,t} + w_b r_{b,t}), using log returns (state the log/simple approximation in the paper).
2. **Costs:** c_leg · (|w_a| + |w_b|) · w is charged at the close where the position opens and again where it closes. Defaults: `c_leg` = 5 bps (US), 10 bps (India); `c_slip` = 2 bps. These are assumptions; RQ4 sweeps them.
3. **Portfolio:** K = 10 slots with equal capital. Daily portfolio return = (Σ pair returns) / K; empty slots earn 0.
4. **Event log (needed for RQ0):** every **z-signal event** (a flat pair crossing |z| ≥ z_entry) is logged with: date, pair, side, z, Ŷ, L, U, C, regime, w, accept flag **per strategy**, and its **counterfactual net return** (simulated with w = 1 under Section 5.9 exits, whether or not it was taken).
5. **Data hygiene:** forward-fill gaps ≤ 3 days, never back-fill; drop tickers missing more than 2% of days in a formation window.
6. **Disclosures for the paper:** survivorship bias (current index constituents); Indian overnight shorts need stock futures or SLB; close-to-close execution; no market impact or borrow fees.

---

## 7. Strategies compared (the ablation ladder)

All strategies use the same pairs, exits and costs. Only the gate and the sizing differ.

| Key | Gate | Size | What it isolates |
|---|---|---|---|
| `A0_zscore` | \|z\| ≥ z_entry | 1 | conventional baseline |
| `A1_ml_point` | z condition **and** Ŷ > C (long) / Ŷ < −C (short) | 1 | value of the point forecast alone |
| `A2_cp_split` | z **and** interval clears C (C1 intervals) | 1 | value of uncertainty (fixed α) |
| `A3_cp_aci` | z **and** interval clears C (C2 intervals) | 1 | value of adaptivity |
| `P_random` | z **and** accept with probability = A3's acceptance rate in that window; 200 seeds | 1 | **placebo:** is A3's selection better than random abstention? |
| `A4_cp_aci_sized` | as A3 | w_t | value of uncertainty sizing |
| `A5_racspt` | z **and** interval clears C (C3 intervals), regime feature in model | w_t · r(g_t) | full method |

**Volatility matching:** for drawdown and equity-curve plots, also report each strategy's returns rescaled to 10% annualised volatility (ex-post scale factor). Sharpe does not change; drawdown becomes comparable. A4 and A5 trade smaller positions, so without this their lower drawdown is partly mechanical.

---

## 8. Metrics (`metrics.py`)

- **Returns:** total return, CAGR, annualised volatility, Sharpe (√252, zero risk-free rate, stated), Sortino, max drawdown (raw and at matched volatility), trade count, win rate, profit factor, average trade return.
- **Calibration:** PICP = mean 1{Y ∈ I}; MPIW = mean(U − L); mean interval score (Winkler, as in the prototype); coverage error = PICP − 0.90. Report overall, per regime, per window, and in the 20 days after each regime switch.
- **Selection:** signal rejection rate = rejected z-signal events / all z-signal events (**not** over all days, as in the prototype). Accepted vs rejected counterfactual net return: mean, median, bootstrap CI on the difference (10,000 resamples), Mann–Whitney U.
- **Significance:** `block_bootstrap_ci(diff, block=21, n_boot=10_000, seed)` on daily return differences (A_k − A0, A3 − P_random, A5 − A4). For the placebo, report A3's percentile within the 200-seed Sharpe distribution.

---

## 9. Configuration (example `configs/india.yaml`)

```yaml
name: india
seed: 42
holdout: true                    # hide the last 2 trading windows until M8
data:
  start: "2014-01-01"
  end: "2026-11-30"
  index: "^NSEI"
  cache: data/raw/india.csv
  tickers: []                    # M1: NIFTY 100 current constituents (.NS), verified; document the method here
windows: {formation_days: 504, trading_days: 126, step_days: 126, holdout_windows: 2}
pairs: {K: 10, min_corr: 0.5, pvalue_max: 0.05, use_bh: false, half_life_range: [2, 60],
        beta_cv_max: 0.30, beta_blocks: 4}
features: {z_window: 20, horizon: 5}
model: {type: rf, n_estimators: 250, max_depth: 6, min_samples_leaf: 5, max_features: 0.8}
conformal: {alpha: 0.10, cal_window: 126, gamma: 0.01, alpha_min: 0.02, alpha_max: 0.40,
            n_min_regime: 30}
regime: {n_states: 3, vol_window: 20, n_iter: 200,
         risk_multiplier: {bull: 1.0, sideways: 1.0, bear: 0.5}}
trade: {z_entry: 2.0, z_exit: 0.5, z_stop: 4.0, max_hold: 5, c_leg: 0.0010, c_slip: 0.0002}
strategies: [A0_zscore, A1_ml_point, A2_cp_split, A3_cp_aci, P_random, A4_cp_aci_sized, A5_racspt]
placebo: {n_seeds: 200}
```
`us.yaml` is identical except for the S&P 100 tickers, `index: "^GSPC"` and `c_leg: 0.0005`.

**Universe-building (M1):** take current NIFTY 100 and S&P 100 constituents; keep tickers with ≥ 98% of trading days since 2014-01-01; log and drop failures. Disclose survivorship bias. Verify tickers by downloading them, not from memory (Yahoo symbols such as `BRK-B` and `M&M.NS` need care).

---

## 10. Milestones (in order; each has acceptance checks)

### M0 — Setup (½ h)
Repo structure (Section 4), venv, `requirements.txt`, `.gitignore`, `pytest.ini`, prototype copied into `prototype/`, first commit.
**Accept:** `pytest` exits cleanly with 0 tests; one commit on `main`.

### M1 — Data (1–2 h)
`data.py`, `config.py`, `scripts/download_data.py`, `scripts/make_synthetic.py` (synthetic universe: 6 planted cointegrated pairs with OU spreads, 6 noise stocks, an index whose volatility switches regime twice, ~3,000 business days).
**Accept:** both market CSVs and both index series cached; shapes, date range, dropped tickers and SHA-256 printed; no NaNs after cleaning; synthetic CSV written.

### M2 — Pairs per window (2–3 h)
`pairs.py` per Section 5.2; `scripts/pairs_report.py`.
**Accept (tests):** (1) planted synthetic pairs are selected and noise pairs are not; (2) half-life of an AR(1) spread with φ = 0.85 is within ±30% of the discrete truth −ln2/ln(0.85) = 4.27 days; (3) no selected set reuses a ticker. **Report:** pairs selected per window for both markets (min / median / max) and windows with fewer than K pairs.

### M3 — Features, forecaster, conformal C1 and C2 (½ day)
`features.py`, `forecast.py`, `conformal.py`.
**Accept (tests):**
1. Quantile: n = 9, α = 0.1 gives the maximum residual; n = 99, α = 0.1 gives the 90th smallest; k > n gives ∞.
2. i.i.d. Gaussian regression, 5,000 test points: C1 coverage within 0.90 ± 0.02.
3. Synthetic noise whose variance doubles halfway: C2's long-run coverage is closer to 0.90 than C1's.
4. **Maturity:** the residual from the forecast at t is not in the calibration set before t + h.
5. **No look-ahead:** changing all prices after day t leaves Ŷ, L, U at days ≤ t unchanged.

### M4 — Strategy, backtest, metrics (½–1 day; highest bug risk)
`strategy.py` (A0–A4 and placebo), `backtest.py`, `metrics.py`.
**Accept (tests):** (1) hand-built z and interval sequence gives the expected accept/abstain decisions, **long only when L > C and z ≤ −z_entry**; (2) cost timing: costs are charged on the entry and exit closes, and returns start at t+1; (3) a trade whose Δs exactly equals the buffer nets ≈ 0; (4) stop-loss blocks re-entry until |z| < z_entry; (5) the no-look-ahead price-perturbation test; (6) one trade's P&L checked by hand in the test docstring.

### M5 — Walk-forward + **RQ0 GATE** (½ day) ⚠️ PRIMARY GO / NO-GO (target: Dec 6)
`walkforward.py`, `scripts/run_walkforward.py`, `scripts/selection_gate.py`. Writes `results/<market>/{returns.csv, events.csv, forecasts.csv, windows.csv, summary.csv, coverage.csv, config.yaml, commit.txt}`.

`selection_gate.py` prints, per market and pooled: number of z-signal events, A3 acceptance rate, accepted vs rejected mean/median counterfactual net return with bootstrap CI, Mann–Whitney p, A3 vs placebo Sharpe percentile, and C2 coverage.
- **GO:** the accepted-minus-rejected mean is positive in both markets and the pooled CI excludes 0; A3 is above the placebo median. Continue to M6.
- **WEAK:** positive but the CI includes 0. Continue, and lead the paper with calibration (RQ1/RQ3) and drawdown at matched volatility.
- **NO-GO:** accepted ≈ rejected, or A3 ≤ placebo. The gate adds nothing. Switch to a calibration-study framing (what conformal coverage looks like on pair spreads across regimes) for the 10 Jan poster, or revisit the forecaster and features before Dec 9.

### M6 — Regime module, C3, A5 (1–1½ days)
`regime.py`, C3 in `conformal.py`, A5 in `strategy.py`.
**Accept (tests):** (1) **filtered, no look-ahead:** changing index data after t leaves g_t unchanged; (2) on synthetic data with two planted volatility regimes, filtered labels recover them with ≥ 80% accuracy after state naming; (3) C3 falls back to pooled residuals when a regime has fewer than 30, and logs it; (4) state means and volatilities are printed for each window.

### M7 — Sensitivity and statistics (1 day)
`scripts/run_sensitivity.py` covering the RQ4 grid; bootstrap CIs; regime-switch coverage (RQ3).
**Accept:** one table per RQ4 dimension; the headline configuration stays the Section 9 defaults no matter what the sweep shows.

### M8 — Freeze, hold-out run, figures (1 day; freeze Dec 13)
Commit the frozen code, then run once with `holdout: false`. `make_figures.py` writes to `paper/figures/`:
1. **(headline)** accepted vs rejected counterfactual trade returns (box or violin), per market;
2. A3 Sharpe against the placebo distribution;
3. ablation ladder bar chart: Sharpe and drawdown at matched volatility, with CIs;
4. coverage over time, C1 vs C2 vs C3, with regime shading;
5. coverage in the 20 days after a regime switch, C2 vs C3;
6. equity curves at matched volatility;
7. sensitivity panels (RQ4);
8. pipeline diagram (update Fig. 1 to match the code).
Tables: main results per market; calibration; selection; sensitivity; hold-out kept separate from development results.

---

## 11. Testing and reproducibility checklist

- [ ] `pytest` passes before every merge to `main`.
- [ ] Every results folder has the config copy and git commit hash.
- [ ] Data SHA-256 recorded in `README.md`.
- [ ] All seeds come from the config (RF, HMM, placebo, bootstrap).
- [ ] Defaults in Section 9 fixed before results; RQ4 is sensitivity only.
- [ ] Hold-out run exactly once, after the freeze; reported separately.
- [ ] No number typed by hand into the paper; all come from `results/` via scripts.
- [ ] Paper equations match the code (eq. 16 signs, eq. 18 sizing, notation clashes, regime in the calibration equations).

**Red flags to stop and investigate:** Sharpe > 3 out of sample; coverage exactly nominal in every window; identical returns for A2 and A3 in every window (ACI not updating); A1 identical to A0 (cost buffer never binds, check units); any regime label changing when future data changes; acceptance rate near 0% or 100%.

---

## 12. Ready-to-paste prompts for Claude Code

- **M0:** "Read RAC-SPT_IMPLEMENTATION_SPEC.md and CLAUDE.md. Do M0 only. Explain every file."
- **M1:** "Do M1. Port download_prices from prototype/rac_spt_prototype.py into data.py, add caching, cleaning and SHA-256, and build and verify the NIFTY 100 and S&P 100 ticker lists. Explain from fundamentals."
- **M2:** "Do M2: pairs.py per Section 5.2 (port select_pairs and add the half-life and β-stability filters), the three tests, and pairs_report.py. Show pairs per window for both markets."
- **M3:** "Do M3: features.py, forecast.py, conformal.py (C1 and C2) with the five tests. Explain the maturity rule with a worked example."
- **M4:** "Do M4: strategy.py (A0–A4 and the placebo), backtest.py and metrics.py with the six tests. Walk me through one trade's P&L and one rejected z-signal's counterfactual by hand."
- **M5:** "Do M5: walkforward.py, run_walkforward.py and selection_gate.py. Run India then US with holdout on, and tell me GO / WEAK / NO-GO per Section 10. Do not start M6 until I have seen the numbers."
- **M6:** "Do M6: regime.py with my own forward filter (no model.predict), C3 and A5, with the four tests. Show the state means per window."
- **M7:** "Do M7: the RQ4 sensitivity grid and the RQ3 post-switch coverage analysis."
- **M8:** "Freeze, run the hold-out once, and generate all figures and tables into paper/."

---

## 13. Timeline (team of 2–3, about 5 focused hours/day each)

| Date | Code | Writing |
|---|---|---|
| Dec 2 | M0, M1, M2 | prior-art reading (Section 1) |
| Dec 3–4 | M3 | intro + related work (with the new prior art), method section; fix eq. 16/18 and notation |
| Dec 5–6 | M4, M5 → **RQ0 gate (Dec 6)** | experimental setup section |
| Dec 7–9 | M6 (regime) | regime subsection |
| Dec 10–12 | M7 (sensitivity, statistics) | results as numbers arrive |
| **Dec 13** | **M8: freeze, hold-out, figures** | — |
| Dec 14–19 | bug fixes only | results, discussion, limitations; internal review; Dec 19 freeze |
| **Dec 20** | **Submit** | — |

Rules: writing starts Dec 3, not after results. If the gate fails on Dec 6, or the schedule slips past Dec 13, move to the 31 Jan revised deadline or the 10 Jan poster.

---

## 14. Key references
1. Gatev, Goetzmann & Rouwenhorst (2006), *Rev. Financial Studies* 19(3):797–827.
2. Engle & Granger (1987), *Econometrica* 55(2):251–276.
3. Krauss (2017), *J. Economic Surveys* 31(2):513–545.
4. Hamilton (1989), *Econometrica* 57(2):357–384.
5. Vovk, Gammerman & Shafer (2005), *Algorithmic Learning in a Random World*.
6. Gibbs & Candès (2021), Adaptive conformal inference under distribution shift, NeurIPS 34.
7. Zaffran et al. (2022), Adaptive conformal predictions for time series, ICML, PMLR 162.
8. Geifman & El-Yaniv (2017), Selective classification for deep neural networks, NeurIPS 30.
9. Lekeufack et al. (2023), Conformal Decision Theory, arXiv:2310.05921. **(prior art)**
10. FinAbstain (2026), arXiv:2607.24875. **(prior art; verify authors)**
11. Kaya & Nguyen (2025), Conformal Prediction for Reliable Stock Selections, PMLR 266. **(prior art)**
12. Conformal Predictive Portfolio Selection, arXiv:2410.16333. **(related; verify authors)**
13. Ivancevic, Nguyen & Luo (2026), Reliable VaR estimation with conformal prediction, *Risk Management* 28:59.
14. Chen, Chiu & Wong (2019), regime-switching cointegration pairs trading, *SIAM J. Financial Math*.
15. Han, He & Toh (2023); Liou, Liu & Cheng (2024); Guo et al. (2024): ML/RL pairs-trading references already in the draft.

---

## 15. Review risks (pre-empt them in the text)

1. **Prior art (highest).** Conformal plus abstention in trading exists (refs 9–11). The contribution must be pairs-specific, regime-conditional and placebo-tested. Write the novelty sentence on Day 2; if it cannot be written honestly, narrow the claim.
2. **"Smaller positions, smaller drawdown."** Answered by the volatility-matched comparison and by A3/A4 separating the gate from the sizing.
3. **"Any filter that trades less would help."** Answered by the random-abstention placebo.
4. **Statistical power.** Answered by the trade-level headline, bootstrap CIs and two markets. Do not claim Sharpe significance the CIs do not support.
5. **Exchangeability.** State plainly that coverage is empirical, not guaranteed, and show it per regime.
6. **Look-ahead in regimes.** Filtered labels only; the no-look-ahead test is in the repo.
7. **Survivorship and execution realism.** Disclose (Section 6.6); the hold-out window is the honest final number.