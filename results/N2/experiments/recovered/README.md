# N2 portfolio reconciliation

## Independent backtest

From the extracted root, use the project Python environment. The old runner reads market files and the configuration only. This experimental configuration uses the earlier India project calibration rule, with 126 scores per regime, a pooled fallback below 30 scores, step 0.01 and alpha in [0.02, 0.40]. It uses signed CQR scores and a 60% coverage target from the paper. It is not confirmed as the original configuration. All four trades remain in n2_trades.csv. daily.csv and n2_verification.json are independent outputs.

    PYTHONPATH=src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python scripts/run_n2_paper.py --config configs/n2_recovered.yaml
    python scripts/verify_n2_equations.py --config configs/n2_recovered.yaml

## Conditional historical replay

    python scripts/n2_trade_audit.py

The audit enumerates all eligible entry dates before the interval gate, ignoring position overlap at this stage. For each it computes the price path, exit, and net basis points at unit size. It then uses Table VII windows, regimes, exit reasons, printed sizes and returns as constraints. Each row has a unique matching event under these assumptions. The size range is the intersection of the reported size rounding interval, allowable exposure and reported net bp rounding interval divided by unit net bp. Midpoints approximate unobserved exact sizes. The selected paths do not overlap.

The replay rebuilds daily returns from market prices and these inferred exposures, including ten capital slots and 10 bp per side. It computes the portfolio metrics before comparing to Table VIII. This explains the reported portfolio but uses published outcomes. It cannot be used as an independent forecast or proof that the original signal rule has been recovered. Other unobserved settings could change the inferred trades. Original dated quantile predictions and calibration scores were not found.
