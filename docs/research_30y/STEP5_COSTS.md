# Step 5 — Realistic transaction-cost correction (exploratory, research/30y branch)

Code: `src/racspt/execution.py` (model), `src/racspt/cost_sensitivity.py` (report + audit),
`scripts/cost_sensitivity.py`. Tests: `tests/test_execution.py`, `tests/test_cost_sensitivity.py`.
Outputs (versioned, new folder): `results/research_30y/step5_costs_v1/`
(`assumptions.csv`, `cost_sensitivity.csv`, `cost_audit.csv`, `report.txt`, one run folder per
universe × scenario). The frozen runs `results/us_30y/` and `results/us_30y_pit/` were only
read. The frozen code path is unchanged: `execution.enabled` defaults to false.

## 1. What was wrong

The frozen backtest charges `c_leg` = 5 bp per side and **never deducts `c_slip`**, neither
from trades nor from counterfactuals. `c_slip` appears only in the gate's cost buffer.
The fig6 subtitle "net of costs (c_leg 5 bp, slippage 2 bp)" is therefore inaccurate:
slippage is not in those curves. The figure was left unchanged (frozen output); this note
corrects it.

## 2. Cost model (all in bp of traded notional; hedge weights |w_a| + |w_b| = 1)

| | Definition |
|---|---|
| per leg, per side | (commission + half-spread + slippage) × that leg's share of gross notional |
| per side (both legs) | commission + half-spread + slippage |
| round trip | 2 × per side + borrow |
| borrow | annual fee / 252 × short leg's notional, for every trading day held |
| delay d | decision at close t → fill at close t+d. Exits are filled the same way. A fill that would fall outside the window is flattened at the window's last close. |

`trade.c_leg` and `trade.c_slip` are ignored when the model is on, so nothing is counted twice.

| scenario | delay | commission | half-spread | slippage | per side | round trip | borrow / yr |
|---|---|---|---|---|---|---|---|
| frozen | 0 | (c_leg 5.0, lumped) | | not charged | 5.0 | 10.0 | 0 |
| xslip (slippage fix only) | 0 | 5.0 (= c_leg) | 0 | 1.0 | 6.0 | 12.0 | 0 |
| xlo | 1 | 0.5 | 1.0 | 1.0 | 2.5 | 5.0 | 0.25% |
| xbase | 1 | 0.5 | 2.0 | 1.0 | 3.5 | 7.0 | 0.50% |
| xhi | 1 | 0.5 | 3.0 | 1.0 | 4.5 | 9.0 | 1.00% |
| xbase_d0 (diagnostic) | 0 | 0.5 | 2.0 | 1.0 | 3.5 | 7.0 | 0.50% |

Half-spread, borrow and delay are the values specified for this step. Commission 0.5 bp
and slippage 1 bp per side are my provisional assumptions; slippage equals the frozen
`c_slip` of 2 bp per round trip. None of these are measured fills. **All three requested
scenarios are cheaper per side than the frozen 5 bp.**

## 3. Audit: no double counting (54/54 checks pass, `cost_audit.csv`)

- Conservation, all runs including frozen: sum(daily portfolio) × K = sum(trade net),
  largest gap about 1e-13. A cost charged twice, or charged to the day but not to the
  trade, would break this. A test plants a double charge and the check catches it.
- Every trade: `cost_trading` = 2 × per side × weight (0 mismatches in ≈ 37k trades).
- Every trade: 0 ≤ `cost_borrow` ≤ weight × daily fee × days held, and it is 0 when the
  fee is 0.
- Every counterfactual: trading cost = 2 × per side (w = 1).
- Every entry fill is exactly d trading days after its decision.
- Equivalence test: with delay 0, no borrow and per side = c_leg, the explicit model
  reproduces the frozen backtest exactly (daily returns, trades, counterfactuals).

## 4. Results (1998–2026, 56 windows)

A5_racspt (RAC-SPT):

| | frozen | xslip | xbase_d0 | xlo | xbase | xhi |
|---|---|---|---|---|---|---|
| us_30y Sharpe | −0.242 | −0.254 | −0.260 | +0.022 | +0.002 | +0.032 |
| us_30y trades | 73 | 73 | 89 | 95 | 87 | 81 |
| us_30y trade-mean p (> 0) | 0.88 | 0.89 | 0.91 | 0.45 | 0.49 | 0.43 |
| us_30y placebo percentile | 6.5 | 7.0 | 5.0 | 39.5 | 40.5 | 48.0 |
| us_30y_pit Sharpe | −0.061 | −0.076 | −0.098 | +0.063 | +0.041 | +0.035 |
| us_30y_pit trade-mean p | 0.62 | 0.64 | 0.69 | 0.36 | 0.40 | 0.42 |
| us_30y_pit placebo percentile | 35.0 | 36.0 | 21.5 | 47.5 | 47.5 | 50.0 |

A3_cp_aci, Sharpe: us_30y −0.164 / −0.181 / −0.112 / +0.045 / +0.026 / −0.045;
us_30y_pit −0.233 / −0.252 / −0.181 / +0.094 / +0.107 / +0.071 (same column order).
A0_zscore, Sharpe: us_30y −0.098 / −0.173 / −0.003 / +0.107 / +0.029 / −0.059;
us_30y_pit −0.338 / −0.409 / −0.248 / −0.103 / −0.178 / −0.261.
Annual returns are at most ±0.4% for A3/A5 (small exposure), and maximum drawdowns are
under 3%. The full table, with win rate, profit factor and the gate's accepted-vs-rejected
selection value with CIs, is in `cost_sensitivity.csv`.

## 5. Interpretation

1. **Slippage fix (frozen → xslip):** every strategy gets slightly worse, as expected
   (2 bp per trade). No verdict changes.
2. **Cheaper costs with no delay (frozen → xbase_d0):** helps A0 (it trades the most),
   barely changes A3, and does not help A5.
3. **The 1-day delay (xbase_d0 → xbase) is what turns the gated strategies' Sharpe from
   negative to about zero.** Matching the same signals across the two runs:
   - All signals: delay effect +0.1 bp (t = 0.02) on us_30y and +1.4 bp (t = 0.42) on
     us_30y_pit, which is nothing.
   - Signals the A5 gate accepts: +33 bp (t = 1.98, n = 89) and +17 bp (t = 0.99, n = 75).

   So the signals the gate accepts tend to move further against the trade on the next
   day, and waiting a day avoids that. This was found **after looking**, is borderline on
   one universe only, and is not pre-registered. It is a hypothesis for a future
   pre-registered test, not a result, and it is not used to change anything.
4. **Nothing is significant in any scenario.** Trade-mean p-values are 0.27–0.50 in the
   delayed scenarios. A3/A5 sit at the 40th–65th placebo percentile, which is
   indistinguishable from a random gate with the same rejection rate. Every selection-value
   CI includes zero. The order across xlo / xbase / xhi is not monotone because the cost
   buffer changes which signals the gate accepts, which is noise at n ≈ 80.

**Verdict: unchanged — NO_TRADE.** With realistic, explicit costs, RAC-SPT is about
break-even, and it is not distinguishable from zero or from the placebo. No profitability
claim is supported.

## 6. Caveats

- Costs are provisional, not measured. Real large-cap fills could be better or worse.
- Survivorship bias (today's S&P 100 run back to 1996) still inflates every number.
- `commit.txt` in the run folders reads `<hash>-dirty`. The working-tree changes at that
  time were report/doc/config files only (`history_audit.yaml`, the report module, the
  plan doc), not the walk-forward code path. Commits: 5a3076e (the 8 scenario runs),
  70eeb40 (the d0 runs).
- Counterfactual-based results from earlier phases (H3/H4, B1/B2) were not re-run with
  the explicit model. They are about 2 bp per trade optimistic (Section 1); none of them
  passed on profitability, so no verdict depends on this.
