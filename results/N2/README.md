# N2 research backtest

[Main results](main/) · [Trade ledger](main/n2_trades.csv) · [Verification](main/checks.txt) · [Configuration](../../configs/n2_joint_diagnostic.yaml)

The main run uses regime-specific calibration, a 126-observation window, an adaptation rate of 0.005 and the 25th percentile of interval widths for sizing. These settings were selected retrospectively.

## Supporting experiments

- [Baseline and trade audit](experiments/recovered/) includes dates inferred using published trades.
- [Sensitivity study](experiments/sensitivity/results.csv) varies individual parameters.
- [Joint study](experiments/joint/) compares 162 configurations and documents selection of the main run.
- [Integrated checks](experiments/integrated/) compare the research runner with the supplied RAC-SPT implementation.

## Run from the repository root

```bash
export PYTHONPATH=src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python scripts/run_n2_paper.py --config configs/n2_joint_diagnostic.yaml
python scripts/verify_n2_equations.py --config configs/n2_joint_diagnostic.yaml
```

The verifier also reads the stored bridge experiment and paper targets to produce comparison tables.
