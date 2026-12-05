# M8 hold-out results (run once, 2026-12-05, from tag `v1.0-frozen`)

These results come from a single run of `scripts/run_holdout.py` at commit `cfbc1de`
(tag `v1.0-frozen`). No code, config or parameter was changed after seeing them. The
full output is in `results/holdout/evaluation.txt` and `results/holdout/<market>/eval/`.
The hold-out is reported separately from the development results (spec M8).

| | India | US |
|---|---|---|
| Hold-out windows | W18, W19 | W19, W20 |
| Dates | 2025-07-29 .. 2026-08-05 | 2025-11-05 .. 2026-11-05 |
| Pairs selected | 10, 7 (shortfall) | 10, 7 (shortfall) |
| Development windows reproduce `results/<market>/` | yes, max \|diff\| 0 | yes, max \|diff\| 0 |

## Calibration (nominal 0.90; CI resamples pair-windows)

| Variant | India PICP [95% CI] | India MPIW / IS | US PICP [95% CI] | US MPIW / IS |
|---|---|---|---|---|
| C1 split | 0.890 [0.870, 0.910] | 0.124 / 0.170 | 0.870 [0.849, 0.889] | 0.138 / 0.203 |
| C2 ACI | **0.891** [0.878, 0.905] | 0.129 / 0.172 | **0.888** [0.876, 0.899] | 0.154 / 0.210 |
| C3 regime ACI | 0.883 [0.869, 0.897] | 0.127 / 0.173 | 0.868 [0.851, 0.884] | 0.148 / 0.217 |

These replicate the development ordering out of sample: C2 ≥ C1 > C3 in both markets.
- In India the CIs of C1 and C2 include 0.90, so neither is distinguishable from nominal.
- In the US, C2 improves on C1 by 1.8 points; C1's CI excludes 0.90 and C2's upper bound
  is 0.899.
- C3 (regime-conditional) is again the worst variant.

## Forecast skill

| | India | US |
|---|---|---|
| OOS R² | −0.056 | −0.005 |
| Sign accuracy | 0.456 | 0.497 |

As in development, there is no forecast skill.

## Strategy performance (hold-out dates)

| Strategy | India Sharpe | India max DD | India trades | US Sharpe | US max DD | US trades |
|---|---|---|---|---|---|---|
| A0 z-score | −0.77 | 2.2% | 112 | +0.34 | 2.4% | 96 |
| A1 ML point | −1.46 | 3.1% | 76 | +0.79 | 1.8% | 62 |
| A2 CP split | +0.02 | 0.1% | 2 | – | 0 | 0 |
| **A3 CP ACI** | **−0.27** | 0.1% | **3** | **–** | 0 | **0** |
| A4 sized | −0.29 | 0.05% | 3 | – | 0 | 0 |
| A5 RAC-SPT | +0.02 | 0.06% | 2 | −0.53 | 0.1% | 1 |

## Selection (RQ0: accepted vs rejected counterfactual return, A3)

| | India | US | Pooled |
|---|---|---|---|
| Gate-ruled events | 130 | 113 | 243 |
| Accepted | 3 | **0** | 3 |
| Mean accepted − rejected | −0.03% | undefined | −0.19% (see note) |
| Trade-level 95% CI | [−0.48, +0.38]% | undefined | [−0.61, +0.20]% |
| Window-cluster CI | [−0.03, +0.06]% (2 clusters) | undefined | [−0.29, +0.02]% (4) |
| Drop top 3 / top 5 | undefined (only 3 accepted) | undefined | – |
| A3 placebo percentile (hold-out dates, 200 seeds) | 44.7 (below median) | undefined | – |

**Hold-out verdict under the M5 rule: NO-GO.** India's difference is negative and A3 is
below its placebo median; in the US the gate accepted nothing.

Note on the pooled difference: all 3 accepted events are Indian, while the rejected
events mix both markets. The pooled −0.19% therefore partly reflects the difference
between the markets' average returns, not only the gate's selection. The per-market
figures are the meaningful ones.

## By filtered regime (Sharpe of daily returns; n days in brackets)

| Strategy | India bear (34) | India bull (90) | India sideways (128) | US bear (67) | US bull (78) | US sideways (107) |
|---|---|---|---|---|---|---|
| A0 | −1.37 | +0.09 | −1.37 | +2.40 | −1.15 | +0.76 |
| A1 | −1.55 | −1.37 | −1.54 | +3.09 | −1.13 | +1.19 |
| A3 | – | – | −0.38 | – | – | – |

Per-regime samples are 34–128 days, so these Sharpe ratios are very noisy. The US A1
bear Sharpe (+3.09 on 67 days) exceeds the CLAUDE.md "too good" threshold, but on 67
days it is noise, not an edge.

Coverage by regime:
- C2 over-covers in bear regimes (India 0.933, US 0.907) and under-covers in bull regimes
  (0.875, 0.883).
- C3 does not fix the bull under-coverage, and in the US it lowers bear coverage
  (0.878 vs C2 0.907).

## Reading

- **The calibration finding (RQ1) replicates out of sample.** ACI (C2) is the
  best-calibrated variant in both markets and within ~1 point of nominal. The US
  hold-out is the clearest case of ACI correcting split conformal under drift
  (+1.8 points).
- **The regime finding (RQ3, negative) replicates.** C3 is worse than C2 in both
  markets.
- **The selection claim (RQ0) is not supported.** The development result was positive
  but not significant (WEAK). The hold-out gives 3 accepted trades in India with a
  negative difference, and none in the US. This was the limitation stated in
  `paper/FREEZE.md` before the run. With the intervals as wide as they are relative to
  costs, the gate almost never trades, so a 2-window hold-out cannot test selection
  with any power.
- The forecast has no skill (R² < 0). This is the binding constraint already
  identified in development.
