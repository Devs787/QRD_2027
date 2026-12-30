# `results/RAC-SPT/model_records/` — Exported Model Arrays

Intermediate arrays captured while running [run.py](../run.py) on [n2_dataset.csv](../../../data/drive_n2/n2_dataset.csv).

## Files

- [calibration.csv](calibration.csv) — 20th/80th percentile predictions, observed targets `Y_t = (S_{t+h} - S_t)/(1 + beta)`, and CQR scores (`3,720` rows).
- [forecast_history.csv](forecast_history.csv) — per-pair-date point forecasts and adaptive `alpha_t` path (`3,699` rows; `3,694` scored, 5 final rows lack matured labels; `maxlen = 1500`, `gamma = 0.01`, quantile clip `[0.02, 0.90]`, pair-level shared `alpha_t`).
- [reference_widths.csv](reference_widths.csv) — median corrected calibration reference width `W_ref` across the 18 fitted windows.
- [decision_trace.csv](decision_trace.csv) — all `75` candidate signals (`raw_size` before Bear multiplier; `n2_size` after sizing and gate).
- [settings.json](settings.json) — runtime hyperparameters and `run.py` SHA-256 (`780a71b1...`).
- [step6_candidates_v2.csv](step6_candidates_v2.csv), [step7_trades_N2.csv](step7_trades_N2.csv), [step9_performance.csv](step9_performance.csv) — summary tables matching [../results_rac_spt_v2/](../results_rac_spt_v2/).
- [run.log](run.log) & [checks.txt](checks.txt) — export log and numerical parity check output.

## Run

From the repository root:

```bash
.venv/bin/python scripts/recover_v2_inputs.py > results/RAC-SPT/model_records/run.log
.venv/bin/python scripts/check_v2_inputs.py > results/RAC-SPT/model_records/checks.txt
```
