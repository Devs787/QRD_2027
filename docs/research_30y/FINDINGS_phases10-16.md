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
