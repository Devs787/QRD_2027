# RAC-SPT v2 — Implementation & Results

This is the single results directory for [manuscript/Updated_N2_IEEE/main.tex](../../manuscript/Updated_N2_IEEE/main.tex), implemented in [run.py](run.py).

## Contents

| Item | Description |
|---|---|
| [run.py](run.py) | Canonical RAC-SPT v2 backtest script (`T0`, `R1`, `N0`, `N1`, `N2`, `P`) |
| [prepare.py](prepare.py) | Builds local `data_cache/*.pkl` from [n2_dataset.csv](../../data/drive_n2/n2_dataset.csv) |
| [verify.py](verify.py) | Recomputes dated trades ([N2_trades_dated.csv](N2_trades_dated.csv)) and daily equity ([daily.csv](daily.csv)) from prices and verifies summary metrics ([verification.txt](verification.txt)) |
| [results_rac_spt_v2/](results_rac_spt_v2/) | Step 1–9 CSV tables and plots produced by `run.py` (`0.059%` net return, `0.078` Sharpe, `0.119%` MaxDD, `75` signals, `4` trades, `56.9% -> 59.0%` PICP, `279 -> 295 bp` MPIW) |
| [model_records/](model_records/) | Exported internal calibration scores, forecasts, adaptive `alpha_t`, reference widths, and gate trace from `run.py` |

## Run (from repository root)

```bash
# 1. Run backtest & verification (0.059% / 0.078 Sharpe)
(cd results/RAC-SPT && ../../.venv/bin/python prepare.py && OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 ../../.venv/bin/python run.py > run.log && ../../.venv/bin/python verify.py > verification.txt)

# 2. Export and verify internal model records
.venv/bin/python scripts/recover_v2_inputs.py > results/RAC-SPT/model_records/run.log
.venv/bin/python scripts/check_v2_inputs.py > results/RAC-SPT/model_records/checks.txt
```
