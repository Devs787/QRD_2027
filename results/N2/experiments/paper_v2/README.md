# Paper equations with the supplied v2 settings

The attachment matches results/RAC-SPT/main/run.py byte for byte. The stock and forward-filled NIFTY series in this package were checked against the previous v2 cache for exact equality. The source file contains download instructions rather than the historical prices themselves. This is the shared Drive snapshot.

Run from the extracted root using the project Python environment.

```bash
python scripts/import_v2_settings.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=src python scripts/run_n2_paper.py --config configs/n2_paper_v2.yaml
python scripts/verify_n2_equations.py --config configs/n2_paper_v2.yaml
```

The importer reads literal CLI defaults and stocks from the supplied script. Non-CLI settings carried over from the previous YAML were cross-checked against the source. The verification command reads paper results after the backtest and checks the daily ledger. Previous bridge in comparison.csv refers to the earlier normalized-target implementation.

| Setting | Supplied run.py lines | Treatment |
|---|---|---|
| Price cleaning and benchmark | 125–142 | Same data, stock ordering and forward fill |
| Market regime | 168–175 | Same trend, return and drawdown thresholds |
| Screening and shadow trades | 207–277 | AIC max lag 5, disjoint ranking and gross shadow profit |
| Volatility and correlation | 296–298 | 20-session spread change volatility divided by 1 + beta and 60-session correlation |
| Training sample | 312–354 | Pool initial and final pairs. Fit with 75% split and five-day embargo. RF 200 trees, boosting 150 |
| Calibration | 367–395 | Single alpha per pair across regimes. 1,500 scores, step 0.01 and bounds 0.02–0.90. Eq. 13 projects on update. V2 clips at quantile lookup |
| Execution and bootstrap | 419–500, 538–545 | Median reference width, minimum size 0.25, 2 bp safety margin, ten-session blocks and 1,000 resamples |

Paper priorities include the intercept, Eq. 7 predictor categories, raw Eq. 8 change and strict Eq. 15 entry. Divide the spread bound by gross exposure for the cost comparison. Use the Eq. 16 additive epsilon with the v2 numerical floor value. Regime enters through market features and exposure. The supplied v2 script has no separate regime calibration targets. The precise mapping of market inputs and units in the original paper experiment is unverified. No signal or trade is manually removed.
