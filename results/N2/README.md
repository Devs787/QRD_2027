# N2

[Results](main/) · [Trade ledger](main/n2_trades.csv) · [Daily returns](main/daily.csv) · [Verification](main/checks.txt)

## Configuration

N2 calibrates prediction intervals separately by market regime. The [configuration](../../configs/n2_joint_diagnostic.yaml) uses 126 observations, an adaptation rate of 0.005 and the 25th percentile of interval widths for position sizing.

The configuration was selected after comparing runs on this evaluation period with published results. The reported performance is exploratory. The [experiment record](experiments/joint/) documents the selection process.

## Run from the repository root

```bash
export PYTHONPATH=src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python scripts/run_n2_paper.py --config configs/n2_joint_diagnostic.yaml
python scripts/verify_n2_equations.py --config configs/n2_joint_diagnostic.yaml
```

The first command generates trading decisions and portfolio returns. The second checks the calculations and writes comparison tables.
