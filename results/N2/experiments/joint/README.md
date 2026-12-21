# Combined tests starting from configs/n2_recovered.yaml

Use the Python environment in requirements.txt. Run from the extracted project root.

    export PYTHONPATH=src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
    python scripts/n2_joint.py
    python scripts/n2_joint_report.py

To reproduce either detailed run with the original entry point, use the following commands with old or v2 as the directory name.

    python scripts/run_n2_paper.py --config results/N2/experiments/joint/old/config.yaml
    python scripts/verify_n2_equations.py --config results/N2/experiments/joint/old/config.yaml

Inputs are the Drive stock panel and benchmark. Paper values and inferred trade dates are used only in the reporting and verification stage. The old baseline and the previous v2 implementation remain available separately. This is a retrospective sensitivity study on the same historical data. It cannot identify unique original parameters or establish future performance.

## Design

All configurations forecast five-day spread change divided by 1 + absolute beta. The old predictor set includes the spread, changes, volatility, asset returns, correlation, hedge ratio and market variables. The v2 set uses the supplied script's standardized features and market variables. Models are retrained for each predictor set in each usable window. The remaining settings affect calibration and sizing only. They reuse those frozen forecasts and re-simulate entries, exits and costs across all windows.

Each predictor set uses 3 calibration methods, 3 window lengths (63, 126 and 1500), 3 adaptation rates (0.005, 0.01 and 0.02), and 3 reference width quantiles (25%, 50% and 75%). The first method uses regime pools with a 30-observation minimum and pooled fallback. The second shares scores but maintains separate regime alphas. The third shares both. The latter two use interpolated quantiles. All three keep the recovered script's alpha limits, 0.02 and 0.40. These are experimental combinations, not confirmed paper settings.

## Files

summary.csv shows the two planned combined cases (63 observations, gamma 0.02, median reference width, regime pools). runs.csv lists every run. trades.csv contains entries and exits. comparison.csv verifies published precision and separately flags inferred dates. A match on dates alone is not a match on size or return. Runs with nonpositive interval widths are flagged and excluded from the match counts. The old and v2 folders hold complete traces for the two planned cases. The confidence interval is computed for those cases only.

## Retrospective diagnostic

After viewing the comparison we selected v2_regime_pool_126_0.005_0.25 for a standalone replay through the old script. This combination was selected on the same evaluation period. Its proximity to the published numbers is descriptive, not independent evidence of the paper's original settings. The 25th percentile is an experimental alternative to the supplied median. The normalized target and v2 predictors differ from a literal reading of Equations 7 and 8. The inferred dates come from a separate historical audit using Table VII. Those dates never enter the trading decisions.

    PYTHONPATH=src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python scripts/run_n2_paper.py --config configs/n2_joint_diagnostic.yaml
    python scripts/verify_n2_equations.py --config configs/n2_joint_diagnostic.yaml

Check [the detailed run](../../main/) for the detailed ledger, daily results and verification. Six combinations reproduced the inferred dates, candidate and trade counts. No combination reproduced every published trade and metric. The old runner's default config was preserved.
