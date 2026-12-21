# Sensitivity tests of the original recovered N2 runner

The reference is configs/n2_recovered.yaml. The earlier v2 integration is a separate implementation. No recovered paper trades, alpha paths or published targets enter fitting, gating or sizing. The original results directory is preserved. These are retrospective diagnostics on the same observations, not estimates of the authors' original parameters.

## Reproduce

From the project root with the project environment active, run

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=src
python scripts/n2_sensitivity.py
python scripts/report_n2_sensitivity.py
```

To run one case directly through the old script, pass its config.yaml to scripts/run_n2_paper.py with --config. The batch script reuses fitted predictions for calibration and sizing tests, recomputes the reference width from the formation calibration set and reruns the complete chronological decision process. It refits models when changing the target or quantile levels. Only the reporting and checking scripts read the paper comparison values.

## Test definitions

- Baseline uses 126 scores per regime, fallback to a pooled set below 30 observations, gamma 0.01, median corrected calibration width, raw spread change, and the 0.20 and 0.80 quantiles.
- Window tests change the maximum stored scores. Gamma zero disables alpha adaptation while allowing new scores to enter. Other gamma tests halve and double the step.
- Minimum group tests change the fallback threshold. Shared scores replaces the regime pools and finite-sample rank with a pooled interpolated quantile. Shared alpha and scores additionally shares alpha across regimes. Treat these as calibration method comparisons. Both preserve the original alpha bounds.
- Width tests change the reference quantile to the first or third quartile. They affect position sizing only.
- Normalized divides the forecast target by 1 + absolute beta and uses the corresponding cost units without a second division. Its MAE and interval width are in gross exposure return units. Other rows use raw spread units. Portfolio returns always use the same gross exposure accounting.
- Quantile tests change only the two base regressors' levels. The conformal coverage target stays at 60%. All experimental alternatives are sensitivity probes, not documented original settings.

## Reading the outputs

summary.csv displays selected metrics. results.csv lists all metrics and the changed settings. metrics.csv compares each scenario with paper rounding and treats the maximum coverage shortfall as a limit. trades.csv contains the full simulated trade ledger for each scenario. The configuration and intermediate outputs are saved under each scenario name. Day counts and matching hit counts do not identify the original trade dates.

An empty conformal set can arise from a negative signed correction. Cases with such sets retain their raw numbers for diagnosis, while summary width is blank. An empty set at an eligible trade decision fails verification. No trade is silently removed.
