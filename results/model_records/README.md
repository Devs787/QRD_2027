# `results/model_records/` — Exported Model Arrays

Intermediate arrays captured while running [scripts/run.py](../../scripts/run.py) on [data/n2_dataset.csv](../../data/n2_dataset.csv).

## Files

- [calibration.csv](calibration.csv) — 20th/80th quantile predictions, observed targets `Y_t = (S_{t+h} - S_t)/(1 + beta)`, and CQR scores (`3,720` rows).
- [forecast_history.csv](forecast_history.csv) — per-pair-date point forecasts and adaptive `alpha_t` path (`3,699` rows; `3,694` scored, 5 final rows lack matured labels; `maxlen = 1500`, `gamma = 0.01`, quantile clip `[0.02, 0.90]`, pair-level adaptive state).
- [reference_widths.csv](reference_widths.csv) — median corrected calibration reference width `W_ref` across the 18 fitted windows.
- [decision_trace.csv](decision_trace.csv) — all `75` candidate signals (`raw_size` before Bear multiplier; `n2_size` after sizing and gate).
- [settings.json](settings.json) — runtime hyperparameters and `run.py` SHA-256.
- [run.log](run.log) & [checks.txt](checks.txt) — export log and parity check output against [../step_outputs/](../step_outputs/).

## Run (from repository root)

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python scripts/recover_v2_inputs.py > results/model_records/run.log
.venv/bin/python scripts/check_v2_inputs.py > results/model_records/checks.txt
```
