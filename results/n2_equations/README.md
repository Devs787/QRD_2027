# N2 equation reproduction

The old runner supports two additional YAML configurations. The previous bridge summaries were regression checked. The main run was repeated with identical summary output. All runs use the Drive stock panel and forward-filled benchmark.

From the unpacked project root in the project Python environment, run

```bash
for name in n2_equations n2_equations_initial
do
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=src python scripts/run_n2_paper.py --config configs/$name.yaml
  python scripts/verify_n2_equations.py --config configs/$name.yaml
done
```

The first command uses no paper result files. Only the verification script reads the reported numbers after independently checking calculations. all_runs.csv compares the results. Thresholds and training settings absent from the paper come from the user-supplied v2 implementation or the earlier reconstruction. Neither run is an exact replication.

## Design

The primary run fits and scores the final selected pairs. The diagnostic run includes initial pairs for training and coverage, matching the supplied script's sample scope. Both trade only the final selection. The historical comparison column uses the earlier normalized target and feature set. Both equation runs use the fitted intercept, the Eq. 7 feature categories and unscaled Eq. 8 target. Per-window calibration MAE therefore uses raw spread units multiplied by 10,000. The conservative bound is converted to gross exposure units before comparing it to cost plus margin. Trade net bp already include sizing.

Unspecified choices include rolling windows, raw spread-change volatility, market features, pooled training and model settings, a regime-specific adaptive alpha with common calibration scores, empirical quantile interpolation, reference width, epsilon and stop/exit priority. Both runs retain the supplied NIFTY trend, return and drawdown classifier. Market volatility is a predictor. The classifier itself has no explicit volatility cutoff. Regime shares cover the entire input history as in v2. Forecast metrics are unweighted means across calibration windows. Coverage is the fraction of all scored pair-days with the observed change inside the interval.

## Interpretation

coverage_check.csv checks whether an integer number of hits can round to each reported rate. The final-pair denominators cannot produce the published regime percentages by direct pooling. The broader sample permits the displayed percentages mathematically but the computed model does not achieve them. Other sample definitions or weighting could explain this. The paper's 10 percentage point monitoring threshold is not compared as an observed maximum.

The decisive missing evidence is the original dated forecast and calibration ledger with pair identifiers, regimes, raw targets and units, quantiles, correction and alpha. That would identify the scoring population, transformations and first divergent forecast without tuning to reported outcomes.
