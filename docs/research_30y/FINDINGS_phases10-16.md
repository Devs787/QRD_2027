# Findings: phases 10–16 (2026-12-06)

Pre-registration: `PREREG_phases10-16.md` (commit e075d35; Addendum A 11c5ddb).
Numbers: `results/research_30y/phases10-16/` (regenerable: `scripts/reliability_report.py`).
Regression check: rerunning `us_30y` with the new code reproduced every output file
byte-for-byte, so the default-off `vol_norm` option leaves frozen behaviour untouched.

**Addendum A (15-year vs expanding history) was not run.** The user cancelled it while
the report was computing, and the process was stopped before any Addendum A output was
written or seen. It remains pre-registered and unrun.

## Verdict

| Hypothesis | 69 names (V1) | 56 names (V1p) | Result |
|---|---|---|---|
| H1a coverage in [0.885, 0.915] | 0.8946 ✓ | 0.8930 ✓ | pass |
| H1b vol-quintile spread ≤ 0.5 × V0 | 4.36 × V0 ✗ | 3.92 × V0 ✗ | **FAIL** |
| H2 forecast skill (OOS R² > 0, hit > 0.5) | R² −0.0085 ✗ | R² −0.0154 ✗ | **FAIL** (ridge −0.61, rf −0.15) |
| H3a P(profit) Brier skill > 0 | −0.0034 ✗ | −0.0050 ✗ | **FAIL** |
| H3b top-quintile win > bottom | +1.8pp ✓ | +2.0pp ✓ | pass |
| H4 engine mean > 0, p < 0.05 | +0.05%, p 0.25 ✗ | −0.15%, p 0.98 ✗ | **FAIL** |

## What it means
1. **Prediction intervals are honest on average** (89.3–89.5% vs 90%), with or without
   vol-normalisation. With abs scores, coverage across spread-volatility quintiles was
   already flat (0.883–0.909). Vol-normalisation over-corrects (0.83 in calm spreads, 0.94
   in volatile ones), so H1b fails. It does help in the crash: COVID coverage 0.58 → 0.79
   (69 names) and 0.62 → 0.82 (56 names). Phase 8's "narrow intervals under-cover" was a
   width effect (ACI's alpha over time), not a volatility effect.
2. **The point forecast has no usable skill.** All three forecasters lose to predicting
   zero. The 51.4% direction hit rate is statistically non-zero (n = 54k) but economically
   irrelevant.
3. **Profit probability is not reliable.** None of the 6 calibrated classifiers beats
   the historical base rate by a meaningful amount (best BSS +0.002). The nested-selected
   primary is slightly worse than the base rate. Signals ranked highest win only about 2
   percentage points more often than those ranked lowest.
4. **Decision engine:** not profitable after costs on either universe.
5. **Per pair (≥ 20 OOS signals):** no pair beats its base rate on both universes, and
   with n = 20–31 per pair the differences are noise.

## The confidence value the system should report
For every signal: the 90% interval (honest, ≈ 89.4% historical coverage), and
P(profit) ≈ the base rate (~0.50–0.51). That probability is **not** more informative than the
base rate. Per the pre-registration, the decision is **NO_TRADE** for every signal
(`confidence_card_us_30y_vn.csv`).

## Addendum B results (A5 signals, C3 Regime-ACI features, V0 runs)

| | 69 names | 56 names | Result |
|---|---|---|---|
| B1 L1 meaningful profit (BSS > 0, top > bottom) | BSS −0.0030 | BSS −0.0027, top = bottom | **FAIL** |
| B2 L1 engine profitable | +0.18%, p 0.075 | −0.15%, p 0.81 | **FAIL** |
| B1 L2 convergence | BSS +0.0038, top 27.3% vs bottom 19.6% | BSS +0.0010, 30.8% vs 19.1% | **PASS** |
| B2 L2 engine profitable | +0.05%, p 0.33 | −0.10%, p 0.81 | **FAIL** |

- **Convergence is the one predictable outcome.** Signals ranked in the top quintile converge
  8–12 percentage points more often than the bottom quintile. The skill is small: Brier skill
  scores are only +0.004 and +0.001.
- **Predicting convergence does not make money.** The trades selected by the L2 engine are not
  profitable after costs on either universe.
- **Regime-ACI (C3) confidence:** the past-only coverage in each regime is 0.885–0.894 on both
  universes (n ≈ 13k–19k matured forecasts). C3 intervals are honest per regime.
- Final decision per the pre-registration: **NO_TRADE** for every signal
  (`results/research_30y/addendum_b/regime_aci_confidence_card_*.csv`).

## Audit of Addendum B + Regime-ACI confidence (Steps 1 and 7), 2026-12-06

`scripts/audit_addendum_b.py` re-derives every number from the raw walk-forward files,
with code separate from `racspt.reliability`. **52/52 checks pass**
(`results/research_30y/addendum_b/audit.csv`).

- **Duplicates:** none in any prediction or confidence file.
- **Labels:** L1 and L2 recomputed from events.csv match every saved label, and the net
  returns match.
- **Embargo / leakage:** in every window, the latest exit among the re-derived training
  signals is before the test window starts. The smallest gap is 2 calendar days: no leak,
  but the margin is tight.
- **Decision rule:** re-applying the Addendum B rule reproduces every BUY_SPREAD /
  SELL_SPREAD / NO_TRADE decision.
- **Verdicts:** B1 and B2 recomputed independently match the saved verdicts for all four
  run/label pairs. The top-minus-bottom gap differs slightly for tied predictions
  (L1, 69 names: 0.0300 vs 0.0291), because ties are ranked differently; the verdict does
  not change.
- **Regime-ACI confidence:** interval, y_hat and alpha_t match forecasts.csv on the same
  date and pair. The regime matches the filtered label in both events.csv and
  forecasts.csv. Past-only coverage recomputed by brute force (300 random signals per run)
  matches, and no forecast maturing on or after the signal date was used.

**Found while auditing (affects Step 5):** the counterfactual net return deducts
`2*c_leg` only and does not deduct `c_slip` (`backtest._counterfactual_return`). Every
after-cost number based on counterfactuals (phases 6–9, H3/H4, B1/B2) is therefore about
2 bp per trade too optimistic. This does not change any verdict, because none of them
passed on profitability.

**Step 5 (explicit costs, 2026-12-06):** see `STEP5_COSTS.md`. The missing slippage is now
deducted, and explicit spread, borrow and a 1-day delay are modelled, with a 54/54 audit
and no double counting. Under realistic costs RAC-SPT is about break-even, not
significant, and at the placebo median in all scenarios. Verdict unchanged: NO_TRADE.
